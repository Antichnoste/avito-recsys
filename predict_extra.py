import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import duckdb

from recsys.candidates import collect_known_contacts
from recsys.validation import check_short_lists, validate_answer

PARTS = 9
HEADER = ["request_id", "item_ids"]


def partition(data, part, path):
    """Разбиение фиксируется вместе с версией DuckDB и числом частей."""
    # Исключаем запросы, для которых уже есть основной ответ. Хеш покупателя гарантирует,
    # что при независимом запуске частей его оставшиеся запросы попадут в одну часть.
    with duckdb.connect(config={"threads": 3}) as db:
        db.execute(
            """
            COPY (SELECT e.* FROM read_parquet(?) e ANTI JOIN read_parquet(?) r USING(request_id)
                  WHERE hash(e.user_id)%?=?) TO ? (FORMAT PARQUET)
        """,
            [
                str(data / "requests_extra.parquet"),
                str(data / "requests.parquet"),
                PARTS,
                part,
                str(path),
            ],
        )


def generate(args):
    # Проверка и сборка готовых CSV обходятся без загрузки PyTorch и LightGBM.
    from predict import load_assets, predict_part

    assets = load_assets(args.data_dir, args.models)
    # При полном запуске сначала получаем основной ответ. С ключом --part считаем
    # только указанную часть, чтобы несколько процессов могли работать независимо.
    if args.part is None:
        predict_part(args.data_dir, args.data_dir / "requests.parquet", args.main, assets, args.scratch)
    for number in range(PARTS) if args.part is None else [args.part]:
        dest = args.parts / f"part_{number}" / "answer.csv"
        with tempfile.TemporaryDirectory(dir=args.scratch) as scratch:
            source = Path(scratch) / "queries.parquet"
            partition(args.data_dir, number, source)
            report = predict_part(args.data_dir, source, dest, assets, args.scratch, main=False)
            # Сохраняем контрольные суммы ранкера и выдачи. При сборке они помогут заметить
            # подмену файла или случайное смешивание результатов разных ранкеров.
            report["model_sha256"] = hashlib.sha256(
                (args.models / "ranker.txt").read_bytes()
            ).hexdigest()
            report["answer_sha256"] = report.pop("sha256")
            dest.with_name("predict_report.json").write_text(json.dumps(report, indent=2))


def validate_extra(data, path, main):
    """Проверяем список запросов, допустимость позиций и точное совпадение с основной выдачей."""
    with path.open(encoding="utf-8", newline="") as stream:
        if next(csv.reader(stream)) != HEADER:
            raise ValueError("Invalid CSV header")
    with duckdb.connect(
        config={"threads": 3, "memory_limit": "2GB", "preserve_insertion_order": False}
    ) as db:
        db.execute("SET enable_progress_bar=false")
        for name in ("history", "catalog", "requests_extra"):
            db.from_parquet(str(data / f"{name}.parquet")).create_view(name)
        # Восстанавливаем ограничения для каждого запроса по опорному объявлению в каталоге.
        db.execute("""
            CREATE TEMP TABLE requests AS
            SELECT e.request_id, e.request_id AS submission_id,e.user_id,e.anchor_item_id,
                   c.microcat_id,c.region_id
            FROM requests_extra e JOIN catalog c ON e.anchor_item_id=c.item_id
        """)
        collect_known_contacts(db, 0)
        # Сверяем число запросов с исходным Parquet. Если при соединении пропала опора,
        # проверка только по таблице requests могла бы этого не заметить.
        result = validate_answer(db, path, max_bytes=None)
        if result["requests"] != db.execute("SELECT count(*) FROM requests_extra").fetchone()[0]:
            raise ValueError("Not all anchors available")
        if check_short_lists(db):
            raise ValueError("Short recommendation lists with unused eligible items")

        # На общих запросах должны совпадать и состав, и порядок рекомендаций.
        # Сравнение списков также обнаружит пропущенную строку в расширенной выдаче.
        overlap, bad = db.execute(
            """
            SELECT count(*), countif(s.items IS DISTINCT FROM string_split(m.item_ids,' ')::INTEGER[])
            FROM read_csv(?,header=true,columns={'request_id':'VARCHAR','item_ids':'VARCHAR'}) m
            LEFT JOIN submitted s USING(request_id)
        """,
            [str(main)],
        ).fetchall()[0]
        if (
            bad
            or overlap
            != db.execute(
                "SELECT count(*) FROM read_parquet(?)", [str(data / "requests.parquet")]
            ).fetchone()[0]
        ):
            raise ValueError("Main and extra results do not match")
        result.update(overlap=overlap, mismatches=bad)
    result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def assemble(args):
    # Основная выдача входит в итоговый CSV целиком. К ней добавляем только те части,
    # для которых сходятся обе контрольные суммы.
    model_hash = hashlib.sha256((args.models / "ranker.txt").read_bytes()).hexdigest()
    paths = [args.main]
    for n in range(PARTS):
        part = args.parts / f"part_{n}"
        report = json.loads((part / "predict_report.json").read_text())
        path = part / "answer.csv"
        if (
            report["model_sha256"] != model_hash
            or report["answer_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(f"Invalid model or checksum for {path}")
        paths.append(path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # На диск назначения попадает только полностью проверенный CSV.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        target = Path(tmp) / "extra.csv"
        # Сортируем строки по ID запроса независимо от того, в каком порядке считались части.
        with duckdb.connect(config={"threads": 2, "preserve_insertion_order": True}) as db:
            db.execute(
                """
                COPY (SELECT request_id,item_ids FROM read_csv(?,header=true,
                      columns={'request_id':'VARCHAR','item_ids':'VARCHAR'}) ORDER BY request_id)
                TO ? (FORMAT CSV,HEADER TRUE)
            """,
                [[str(p) for p in paths], str(target)],
            )
        report = validate_extra(args.data_dir, target, args.main)
        target.replace(args.output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent / "models")
    parser.add_argument("--output", type=Path, default=Path("outputs/answer_extra.csv"))
    parser.add_argument("--main", type=Path, default=Path("answer.csv"))
    parser.add_argument("--parts", type=Path, default=Path("work/parts"))
    parser.add_argument("--scratch", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--part", type=int, choices=range(PARTS))
    mode.add_argument("--merge", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()

    # --check читает готовую выдачу, --merge собирает её из готовых частей.
    # Без отдельного режима выполняем весь путь от предсказания до проверки.
    if args.check:
        result = validate_extra(args.data_dir, args.output, args.main)
    else:
        if not args.merge:
            generate(args)
        if args.part is not None:
            return
        result = assemble(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

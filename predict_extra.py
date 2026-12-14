import argparse
import tempfile
from pathlib import Path

import duckdb

PARTS = 9


def partition(data, part, path):
    """Выбираем одну из девяти частей, чтобы ограничить расход памяти при расчёте признаков."""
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
    # При сборке уже готовых частей не загружаем PyTorch и LightGBM.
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
            predict_part(args.data_dir, source, dest, assets, args.scratch)


def assemble(args):
    # Запросы основного набора уже исключены в partition, поэтому дописываем части без дублей.
    paths = [args.main] + [args.parts / f"part_{n}" / "answer.csv" for n in range(PARTS)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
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
        target.replace(args.output)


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
    args = parser.parse_args()

    if not args.merge:
        generate(args)
    if args.part is None:
        assemble(args)


if __name__ == "__main__":
    main()

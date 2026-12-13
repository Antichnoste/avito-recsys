import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import lightgbm as lgb
import torch

from recsys.config import RANKER_COLUMNS
from recsys.pipeline import connect, embed, make_features, real_requests
from recsys.ranker import predict
from recsys.validation import check_short_lists, validate_answer
from recsys.weights import load_tower

ROOT = Path(__file__).resolve().parent
# Контрольная сумма файла, который отправили на Stepik. Сравниваем её только при --verify.
REFERENCE = "987929d4d1ed2bb3fd4dd8a419acc3d3223fda6d6734821a3a5208eba91e92b6"


def predict_part(data, requests, output, assets, scratch=None, main=True):
    config, ranker, tower = assets
    output.parent.mkdir(parents=True, exist_ok=True)

    # Временные таблицы, кандидаты и признаки нужны только на время расчёта этой части запросов.
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        work = Path(folder)
        # DuckDB строит кандидатов и табличные признаки. После закрытия соединения
        # на диске остаются входные данные для пяти векторных признаков.
        with connect(data, work) as db:
            size = real_requests(db, data, requests)
            make_features(db, work, config, tower)
        stats = embed(work, tower)
        info = {"features": RANKER_COLUMNS, "requests": size, "rows": stats["rows"]}

        # Заново создаём соответствие между внутренними номерами запросов и исходными ID.
        # Так можно освободить большие таблицы первого этапа до запуска LightGBM.
        with connect(data, work) as db:
            real_requests(db, data, requests)
            keys = db.execute(
                "SELECT request_id,submission_id FROM requests ORDER BY request_id"
            ).fetchall()
            ranked = dict(predict(db, work, info, ranker))

            # Записываем все запросы в исходных идентификаторах, включая запросы без кандидатов.
            # Временный файл заменит предыдущий результат только после проверки.
            with tempfile.TemporaryDirectory(dir=output.parent) as staging:
                csv_path = Path(staging) / "result.csv"
                with csv_path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f, lineterminator="\n")
                    writer.writerow(["request_id", "item_ids"])
                    writer.writerows((s, " ".join(map(str, ranked.get(k, [])))) for k, s in keys)
                report = validate_answer(db, csv_path, 5_000_000 if main else None)
                if report["lists_shorter_than_10"] and check_short_lists(db):
                    raise ValueError("More candidates available for a short list")
                csv_path.replace(output)
    report["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps(report), flush=True)
    return report


def load_assets(data, models):
    torch.set_num_threads(4)
    ranker = lgb.Booster(model_file=str(models / "ranker.txt"))
    # В LightGBM передаём матрицу без имён колонок, поэтому их порядок проверяем при загрузке.
    if ranker.feature_name() != RANKER_COLUMNS or ranker.num_trees() != 179:
        raise ValueError("Unexpected ranker or feature order")
    config = json.loads((models / "candidates.json").read_text(encoding="utf-8"))
    return config, ranker, load_tower(data / "history.parquet", models / "tower.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--scratch", type=Path, help="Directory for DuckDB and transient features")
    parser.add_argument(
        "--verify", action="store_true", help="Require exact SHA-256 of the Stepik submission"
    )
    args = parser.parse_args()

    # Один и тот же расчёт обслуживает основной файл и части расширенной выдачи.
    assets = load_assets(args.data_dir, args.models)
    result = predict_part(
        args.data_dir, args.data_dir / "requests.parquet", args.output, assets, args.scratch
    )
    if args.verify and result["sha256"] != REFERENCE:
        raise SystemExit("SHA-256 mismatch, check input data and environment")


if __name__ == "__main__":
    main()

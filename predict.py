import argparse
import csv
import json
import tempfile
from pathlib import Path

import lightgbm as lgb
import torch

from recsys.pipeline import connect, embed, make_features, real_requests
from recsys.ranker import predict
from recsys.weights import load_tower

ROOT = Path(__file__).resolve().parent


def predict_part(data, requests, output, assets, scratch=None):
    config, ranker, tower = assets
    output.parent.mkdir(parents=True, exist_ok=True)

    # Временные таблицы, кандидаты и признаки нужны только на время расчёта этой части запросов.
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        work = Path(folder)
        # DuckDB строит кандидатов и табличные признаки. После закрытия соединения
        # на диске остаются входные данные для пяти векторных признаков.
        with connect(data, work) as db:
            keys = real_requests(db, data, requests)
            make_features(db, work, config, tower)
        embed(work, tower)

        # К этому моменту большие таблицы генератора уже освобождены.
        with connect(data, work) as db:
            ranked = dict(predict(db, work, len(keys), ranker))

    # Сохраняем исходные ID и оставляем пустой список для запросов без кандидатов.
    # Заменяем предыдущий CSV только после завершения записи.
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        csv_path = Path(staging) / "result.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            writer.writerows((s, " ".join(map(str, ranked.get(k, [])))) for k, s in keys)
        csv_path.replace(output)


def load_assets(data, models):
    torch.set_num_threads(4)
    ranker = lgb.Booster(model_file=str(models / "ranker.txt"))
    config = json.loads((models / "candidates.json").read_text(encoding="utf-8"))
    return config, ranker, load_tower(data / "history.parquet", models / "tower.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--scratch", type=Path, help="Directory for DuckDB and transient features")
    args = parser.parse_args()

    # Один и тот же расчёт обслуживает основной файл и части расширенной выдачи.
    assets = load_assets(args.data_dir, args.models)
    predict_part(args.data_dir, args.data_dir / "requests.parquet", args.output, assets, args.scratch)


if __name__ == "__main__":
    main()

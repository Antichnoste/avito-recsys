import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np

from recsys.config import DAY_US, GROUPS, RANKER_COLUMNS
from recsys.fit_tower import snapshots
from recsys.pipeline import connect, embed, make_features
from recsys.splits import training_requests
from recsys.weights import save_tower

# Числа задают, сколько суток отделяет срез от конца истории. Идём от старых срезов к новым.
TRAIN_DAYS = (10, 8, 6, 4)
PARAMS = dict(
    objective="lambdarank",
    metric="None",
    eval_at=[10],
    # Индекс в списке — класс действия, значение — его вклад в обучение LambdaRank.
    # Классы идут от отсутствия действия до просмотра, избранного и первого сообщения.
    label_gain=[0, 1, 3, 5],
    lambdarank_truncation_level=13,
    num_leaves=31,
    learning_rate=0.05,
    num_threads=4,
    seed=42,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
)


def read_split(folder):
    """Порядок строк в Parquet совпадает с порядком пяти косинусных признаков."""
    path = str(folder / "features.parquet")

    vectors = np.load(folder / "v0.npy", mmap_mode="r")
    matrix = np.empty((len(vectors), len(RANKER_COLUMNS)), dtype="float32", order="F")
    with duckdb.connect(config={"threads": 4, "preserve_insertion_order": True}) as db:
        rows = db.execute(
            "SELECT request_id,rrf_rank,grade,target_count FROM read_parquet(?)", [path]
        ).fetchnumpy()

        # Начало каждой группы отмечено первым местом в RRF. Сверяем границы со сменой
        # request_id, чтобы LambdaRank сравнивал объявления только внутри одного запроса.
        ids = rows["request_id"]
        starts = np.flatnonzero(rows["rrf_rank"] == 1)
        if len(ids) != len(matrix) or not len(starts) or np.any(ids[1:] < ids[:-1]):
            raise ValueError("Unordered feature matrix")
        np.testing.assert_array_equal(starts, np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1])

        # Читаем по восемь столбцов, чтобы не держать вторую копию всей матрицы в памяти.
        # Пропуски из DuckDB передаём в LightGBM как NaN.
        columns = [f for f in RANKER_COLUMNS if f not in GROUPS["vectors"]]
        for i in range(0, len(columns), 8):
            names = columns[i : i + 8]
            block = db.execute(
                "SELECT " + ",".join(names) + " FROM read_parquet(?)", [path]
            ).fetchnumpy()
            for name in names:
                matrix[:, RANKER_COLUMNS.index(name)] = np.ma.asarray(
                    block[name], dtype="float32"
                ).filled(np.nan)
    # Вставляем пять сходств в те же позиции, которые использует ранкер при предсказании.
    for j, name in enumerate(GROUPS["vectors"]):
        matrix[:, RANKER_COLUMNS.index(name)] = vectors[:, j]
    # Размер группы нужен ранкеру, а число всех целей запроса — для расчёта метрик.
    sizes = np.diff(np.r_[starts, len(ids)]).astype("int32")
    return matrix, rows["grade"], sizes, rows["target_count"][starts]


def fit(folders):
    # Объединяем срезы в одном порядке для признаков, меток и размеров групп.
    # Границы групп сохраняются, даже если номера запросов повторяются в разные дни.
    parts = [read_split(work) for work in folders]
    x, y, groups = (np.concatenate(column) for column in list(zip(*parts))[:3])
    del parts
    print(f"Train: {len(groups)} queries, {len(y)} candidates", flush=True)
    dataset = lgb.Dataset(x, label=y, group=groups, feature_name=RANKER_COLUMNS, params=PARAMS)
    return lgb.train(PARAMS, dataset, num_boost_round=179)


def evaluate(model, folder, total_queries):
    x, y, groups, counts = read_split(folder)
    scores = model.predict(x, num_threads=4)

    # Для каждой возможной длины идеального топ-10 заранее суммируем веса позиций.
    # На проверочных срезах релевантны только первые сообщения.
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = np.r_[0.0, np.cumsum(discount)]
    sums = np.zeros(4)
    first = 0
    # Для одного запроса size — число кандидатов, n — число всех релевантных объявлений.
    # В hits попадут только те из них, которые нашёл генератор.
    for size, n in zip(groups, counts, strict=True):
        last = first + int(size)
        labels = y[first:last]
        hits = int(labels.sum())
        # Исходные строки упорядочены по RRF. Стабильная сортировка сохраняет
        # этот порядок для кандидатов с одинаковым прогнозом LightGBM.
        order = np.argsort(-scores[first:last], kind="stable")[:10]
        denom = ideal[min(int(n), 10)]
        # Recall считаем до ранжирования. Для Oracle ставим все найденные цели в начало,
        # для фактического NDCG берём их позиции после сортировки по прогнозу.
        sums += [
            labels[:100].sum() / n,
            hits / n,
            ideal[min(hits, 10)] / denom,
            labels[order] @ discount[: len(order)] / denom,
        ]
        first = last
    # Запрос с непустой целью и пустым пулом даёт ноль, оставаясь в знаменателе.
    return dict(
        zip(("recall100", "recall500", "oracle10", "ndcg10"), sums / total_queries, strict=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/retrained"))
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()

    # Вместе с новыми весами сохраняем настройки генератора, на котором обучался ранкер.
    config = (Path(__file__).resolve().parent / "models/candidates.json").read_text()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "candidates.json").write_text(config)
    history = args.data_dir / "history.parquet"
    results = {}
    with TemporaryDirectory(dir=args.scratch) as tmp:
        root = Path(tmp)
        # Каждый снимок Two Tower использует только доступные на этот день события.
        for day, tower in snapshots(history, root):
            if day == 0:
                # В конце истории нет следующих суток для разметки. Сохраняем башни для инференса.
                save_tower(history, args.output / "tower.npz", *tower)
                continue
            folder = root / str(day)
            folder.mkdir()

            # Сначала фиксируем запросы и цели, затем строим по кандидатам таблицу
            # и дополняем её сходствами из того же снимка Two Tower.
            with connect(args.data_dir, folder) as db:
                total = training_requests(db, day)
                make_features(db, folder, json.loads(config), tower, -day * DAY_US, day in TRAIN_DAYS)
            embed(folder, tower, day)

            # Один раз обучаем ранкер.
            # На оставшихся трёх срезах оцениваем его без дообучения.
            if day == TRAIN_DAYS[-1]:
                model = fit([root / str(d) for d in TRAIN_DAYS])
                model.save_model(str(args.output / "ranker.txt"))
            if day not in TRAIN_DAYS:
                results[day] = evaluate(model, folder, total)
                print(day, results[day], flush=True)
                (args.output / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

"""Пять косинусных сходств в том же порядке, что и таблица признаков."""

from time import perf_counter

import duckdb
import numpy as np
import torch
from torch.nn.functional import normalize

from .config import GROUPS
from .tower import known


def array(db, path, query):
    # Читаем нужные столбцы Parquet сразу в массивы NumPy через DuckDB.
    return db.execute(query, [str(path)]).fetchnumpy()


@torch.no_grad()
def vectors(folder, day, path, model, seen, seen_users):
    started = perf_counter()
    model.eval()
    db = duckdb.connect(config={"threads": 4, "memory_limit": "4GB", "preserve_insertion_order": True})
    # Для расчёта сходств берём все нужные ранкеру объявления, в том числе кандидатов
    # из других источников, которые не попали в первые 200 результатов Two Tower.
    catalog = array(db, folder / "items.parquet", "SELECT * FROM read_parquet(?) ORDER BY item_id")
    ids = catalog["item_id"]
    active = known(ids, seen)
    enc = np.column_stack([catalog[x][active] for x in ("item_id", "microcat_id", "region_id")])
    # Кодируем только известные модели ID. Сохраняем сортировку для двоичного поиска.
    ids = ids[active]

    def positions(values):
        # Незнакомые объявления отправляем в последнюю строку матрицы с нулевым вектором.
        idx = np.searchsorted(ids, values)
        idx[~known(values, ids)] = len(ids)
        return idx

    # Объявление может встречаться во многих запросах. Вычисляем его вектор один раз.
    items = np.zeros((len(ids) + 1, 64), np.float32)
    for i in range(0, len(ids), 32768):
        items[i : i + min(32768, len(ids) - i)] = model.encode_candidates(
            torch.as_tensor(enc[i : i + 32768], dtype=torch.long)
        ).numpy()

    # Кодируем запросы в порядке их ID. Используем те же маски известных покупателей
    # и опор, что и при поиске соседей в Two Tower.
    q = array(db, folder / "queries.parquet", "SELECT * FROM read_parquet(?) ORDER BY request_id")
    req = q["request_id"]
    qinputs = np.column_stack([q[x] for x in ("user_id", "anchor_item_id", "microcat_id", "region_id")])
    anchor = positions(q["anchor_item_id"])
    buyer = known(q["user_id"], seen_users)
    qv = model.encode_queries(
        torch.as_tensor(qinputs, dtype=torch.long),
        torch.from_numpy(anchor != len(ids)),
        torch.from_numpy(buyer),
    ).numpy()
    # Если неизвестны оба ID, далее пометим сходство с запросом как пропущенное.
    qv[(anchor == len(ids)) & ~buyer] = 0.0

    # Оставляем историю из той же микрокатегории и региона, исключая опору.
    # У одного покупателя может быть несколько запросов с разными опорами.
    history = db.execute(
        """
      SELECT q.request_id,p.seed_id,p.importance,p.fav,p.recent
      FROM read_parquet(?) q JOIN read_parquet(?) p USING(user_id,microcat_id,region_id)
      WHERE p.seed_id<>q.anchor_item_id ORDER BY q.request_id,p.recent
    """,
        [str(folder / "queries.parquet"), str(folder / "profiles.parquet")],
    ).fetchnumpy()
    # Переводим ID объявления и запроса в индексы строк соответствующих матриц.
    prof_idx = positions(history["seed_id"])
    hq = np.searchsorted(req, history["request_id"])
    assert np.array_equal(req[hq], history["request_id"])

    def profile(weight):
        # Суммируем векторы с заданными весами по каждому запросу. np.add.at учитывает
        # все вхождения одного индекса даже внутри одной порции. Затем нормируем сумму.
        x = np.zeros((len(req), 64), np.float32)
        for start in range(0, len(hq), 32768):
            s = slice(start, start + 32768)
            np.add.at(x, hq[s], items[prof_idx[s]] * weight[s, None])
        return normalize(torch.from_numpy(x), dim=1).numpy()

    # Порядок соответствует GROUPS['vectors']. Последние три профиля учитывают
    # недавние объявления, избранное и всю отобранную историю с весами по давности и типу действия.
    query_profiles = [
        qv,
        items[anchor],
        profile(history["recent"] <= 5),
        profile(history["fav"]),
        profile(history["importance"].astype("float32")),
    ]
    valid = [np.linalg.norm(x, axis=1) > 0 for x in query_profiles]

    # Проверяем границы групп и сопоставляем каждой строке таблицы кандидатов
    # индексы запроса и объявления. Этот порядок сохраняем при записи на диск.
    a = array(
        db, folder / "features.parquet", "SELECT request_id,item_id,rrf_rank FROM read_parquet(?)"
    )
    assert (np.diff(a["request_id"]) >= 0).all()
    assert np.array_equal(req, a["request_id"][a["rrf_rank"] == 1])
    rij = np.searchsorted(req, a["request_id"])
    ind = positions(a["item_id"])
    # Пишем результат порциями в файл, чтобы не держать всю матрицу в памяти.
    x = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(len(ind), len(query_profiles))
    )

    def calculate(s, j):
        sel = rij[s]
        c = ind[s]
        # Скалярное произведение нормированных векторов даёт косинусную близость.
        # Неизвестный кандидат или пустой профиль означают пропуск, а не нулевое сходство.
        dots = np.einsum("ij,ij->i", items[c], query_profiles[j][sel])
        dots[(c == len(ids)) | ~valid[j][sel]] = np.nan
        x[s, j] = dots

    for start in range(0, len(ind), 32768):
        s = slice(start, start + 32768)
        for j in range(len(query_profiles)):
            calculate(s, j)
    x.flush()

    # Для кандидатов из Two Tower сходство с запросом уже вычислялось при поиске.
    # Сравниваем его с первым столбцом и измеряем долю заполненных значений по каждому признаку.
    reference = array(db, folder / "features.parquet", "SELECT tower_similarity FROM read_parquet(?)")[
        "tower_similarity"
    ]
    ref = np.ma.asarray(reference).filled(np.nan)
    good = np.isfinite(ref) & np.isfinite(x[:, 0])
    stats = {
        "days_ago": day,
        "rows": len(ind),
        "matched_cosines": int(good.sum()),
        "mae_vs_exp13_top200": float(np.mean(np.abs(ref[good] - x[good, 0]))) if good.any() else None,
        "coverage": {
            name: float(np.isfinite(x[:, j]).mean()) for j, name in enumerate(GROUPS["vectors"])
        },
        "seconds": round(perf_counter() - started, 2),
    }
    assert all(c > 0 for c in stats["coverage"].values())
    db.close()
    print("VECTORS", stats, flush=True)
    return stats

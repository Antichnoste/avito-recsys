import duckdb
import numpy as np
import torch
from torch.nn.functional import normalize

from .tower import known

def array(db, path, query):
    return db.execute(query, [str(path)]).fetchnumpy()


@torch.no_grad()
def vectors(folder, path, model, seen, seen_users):
    model.eval()
    db = duckdb.connect(config={"threads": 4, "memory_limit": "4GB", "preserve_insertion_order": True})
    # Для расчёта сходств берём все нужные ранкеру объявления, в том числе кандидатов
    # из других источников, которые не попали в первые 200 результатов Two Tower.
    catalog = array(db, folder / "items.parquet", "SELECT * FROM read_parquet(?) ORDER BY item_id")
    ids = catalog["item_id"]
    active = known(ids, seen)
    enc = np.column_stack([catalog[x][active] for x in ("item_id", "microcat_id", "region_id")])
    ids = ids[active]

    def positions(values):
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
    # Если неизвестны оба ID, пометим сходство с запросом как пропущенное.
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
    prof_idx = positions(history["seed_id"])
    hq = np.searchsorted(req, history["request_id"])

    def profile(weight):
        # Суммируем векторы с заданными весами по каждому запросу, нормируем сумму.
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

    a = array(db, folder / "features.parquet", "SELECT request_id,item_id FROM read_parquet(?)")
    rij = np.searchsorted(req, a["request_id"])
    ind = positions(a["item_id"])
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
    db.close()

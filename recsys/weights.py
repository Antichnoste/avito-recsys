"""Веса Two Tower и битовые маски встречавшихся в обучении объектов.

Маски индексируются отсортированными ID из исходной истории. Поэтому в файле
модели нет списка покупателей, объявлений или их персональных рекомендаций.
"""

import duckdb
import numpy as np
import torch

from .tower import TwoTower


def vocabulary(history, column):
    # Получаем одинаковый порядок ID при сохранении и загрузке независимо от порядка строк Parquet.
    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db:
        data = db.execute(
            f"""
            SELECT DISTINCT {column} AS id FROM read_parquet(?)
            WHERE {column} IS NOT NULL AND event_time_offset_us < 0
            ORDER BY id
        """,
            [str(history)],
        ).fetchnumpy()["id"]
    return np.asarray(data, dtype=np.int32)


def save_tower(history, path, model, seen_items, seen_users):
    arrays = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    # Каждому ID из истории соответствует один бит. Он равен единице, если объект
    # встречался в обучающих парах.
    for key, seen in [("item_id", seen_items), ("user_id", seen_users)]:
        ids = vocabulary(history, key)
        mask = np.isin(ids, seen, assume_unique=True, kind="sort")
        arrays[key + "_mask"] = np.packbits(mask)
    np.savez_compressed(path, **arrays)


def load_tower(history, path):
    model = TwoTower()
    seen = []
    with np.load(path, allow_pickle=False) as arrays:
        model.load_state_dict({k: torch.from_numpy(arrays[k]) for k in model.state_dict()})
        for key in ("item_id", "user_id"):
            ids = vocabulary(history, key)
            mask = np.unpackbits(arrays[key + "_mask"], count=len(ids)).astype(bool)
            seen.append(ids[mask])
    return model.eval(), *seen

"""Веса Two Tower и битовые маски встречавшихся в обучении объектов.

Маски индексируются отсортированными ID из исходной истории. Поэтому в файле
модели нет списка покупателей, объявлений или их персональных рекомендаций.
"""

import hashlib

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
    # Фиксируем размер числа и порядок байтов, чтобы одна и та же последовательность ID
    # давала одинаковую контрольную сумму на разных машинах.
    ids = np.asarray(data, dtype="<i4")
    return ids, hashlib.sha256(ids.tobytes()).hexdigest()


def save_tower(history, path, model, seen_items, seen_users):
    arrays = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    # Каждому ID из истории соответствует один бит. Он равен единице, если объект
    # встречался в обучающих парах. Проверяем, что маска восстанавливает исходный список.
    for key, seen in [("item_id", seen_items), ("user_id", seen_users)]:
        ids, signature = vocabulary(history, key)
        mask = np.isin(ids, seen, assume_unique=True, kind="sort")
        np.testing.assert_array_equal(ids[mask], seen)
        arrays[key + "_mask"] = np.packbits(mask)
        arrays[key + "_hash"] = np.array(signature)
    np.savez_compressed(path, **arrays)


def load_tower(history, path):
    model = TwoTower()
    seen = []
    # Восстанавливаем параметры обеих башен из числовых массивов архива.
    with np.load(path, allow_pickle=False) as arrays:
        model.load_state_dict({k: torch.from_numpy(arrays[k]) for k in model.state_dict()})
        # Сначала сверяем контрольную сумму словаря. При изменении набора ID позиции
        # битов могут указывать уже на других покупателей или объявления.
        for key in ("item_id", "user_id"):
            ids, signature = vocabulary(history, key)
            if str(arrays[key + "_hash"]) != signature:
                raise ValueError(f"History vocabulary differs from the model for {key}")
            # Последний байт может содержать лишние биты, поэтому читаем ровно по числу ID.
            mask = np.unpackbits(arrays[key + "_mask"], count=len(ids)).astype(bool)
            seen.append(ids[mask])
    return model.eval(), *seen

"""Энкодеры пары (покупатель, опора) и объявления. Поиск внутри региона и микрокатегории."""

from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .config import SOURCE_LIMIT


class TwoTower(nn.Module):
    def __init__(self):
        super().__init__()
        # Таблицы объявлений, микрокатегорий и регионов общие для обеих башен.
        # Вектор покупателя нужен только на стороне запроса.
        self.item_a = nn.Embedding(1 << 18, 32, sparse=True)
        self.item_b = nn.Embedding(1 << 18, 32, sparse=True)
        self.user = nn.Embedding(1 << 18, 24, sparse=True)
        self.microcat = nn.Embedding(1 << 14, 16, sparse=True)
        self.region = nn.Embedding(1 << 12, 12, sparse=True)

        # Объявление даёт 64 числа, микрокатегория — 16, регион — 12. Всего 92 входа.
        # У башни запроса добавляются 24 числа для покупателя. Обе сети выдают вектор длины 64.
        self.query_net = nn.Sequential(
            nn.Linear(116, 160), nn.LayerNorm(160), nn.SiLU(), nn.Linear(160, 64)
        )
        self.item_net = nn.Sequential(
            nn.Linear(92, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 64)
        )
        for module in (self.item_a, self.item_b, self.user, self.microcat, self.region):
            nn.init.normal_(module.weight, std=0.07)

    @staticmethod
    def token(values, multiplier, bits):
        # Старшие биты 32-битного хеша задают индекс строки в таблице фиксированной длины.
        return ((values * multiplier) & 0xFFFFFFFF) >> (32 - bits)

    def item_id_embedding(self, items):
        # Два разных хеша уменьшают риск того, что разные ID получат один и тот же вектор.
        # Для опоры и кандидата используем один способ кодирования.
        first = self.item_a(self.token(items, 2654435761, 18))
        second = self.item_b(self.token(items ^ (items >> 13), 2246822519, 18))
        return torch.cat((first, second), dim=1)

    def market_embedding(self, microcats, regions):
        # Объединяем контекст микрокатегории и региона, сохраняя их как отдельные признаки.
        return torch.cat(
            (
                self.microcat(self.token(microcats, 2654435761, 14)),
                self.region(self.token(regions, 2654435761, 12)),
            ),
            dim=1,
        )

    def encode_queries(self, rows, known_anchor=None, known_user=None):
        buyers, anchors, microcats, regions = rows.unbind(1)
        anchor = self.item_id_embedding(anchors)
        user = self.user(self.token(buyers, 2654435761, 18))
        # При обучении иногда скрываем опору или покупателя, имитируя новые объекты.
        # На инференсе маски задаются по ID, которые встречались в обучающей выборке.
        if self.training:
            known_anchor = torch.rand(len(rows), device=rows.device) >= 0.10
            known_user = torch.rand(len(rows), device=rows.device) >= 0.25
        if known_anchor is not None:
            anchor = anchor * known_anchor[:, None]
        if known_user is not None:
            user = user * known_user[:, None]
        # Нормируем оба выхода по длине. Тогда скалярное произведение даёт косинусную близость.
        features = torch.cat((anchor, user, self.market_embedding(microcats, regions)), dim=1)
        return F.normalize(self.query_net(features), dim=1)

    def encode_candidates(self, rows):
        # Представление объявления не зависит от покупателя. Его можно использовать
        # для всех запросов в той же микрокатегории и регионе.
        items, microcats, regions = rows.unbind(1)
        features = torch.cat(
            (self.item_id_embedding(items), self.market_embedding(microcats, regions)), dim=1
        )
        return F.normalize(self.item_net(features), dim=1)


def known(values, sorted_ids):
    # Двоичный поиск даёт позицию для вставки. Сравнение по этой позиции проверяет,
    # действительно ли ID встречался при обучении.
    indices = np.minimum(np.searchsorted(sorted_ids, values), len(sorted_ids) - 1)
    return sorted_ids[indices] == values


def retrieve(db, model, seen_items, seen_users, path, device):
    import time

    started = time.perf_counter()
    # Ищем соседей среди знакомых башням объявлений из каталога текущего среза.
    # Пропускаем микрокатегории и регионы, для которых нет запросов.
    db.register("tower_seen_items", pd.DataFrame({"item_id": seen_items}))
    catalog = db.execute("""
        SELECT c.item_id,c.microcat_id,c.region_id FROM catalog c SEMI JOIN tower_seen_items i USING(item_id)
        SEMI JOIN (SELECT DISTINCT microcat_id,region_id FROM requests) r USING(microcat_id,region_id)
        ORDER BY c.microcat_id,c.region_id,c.item_id
    """).fetchnumpy()
    items = np.column_stack([catalog[name] for name in ("item_id", "microcat_id", "region_id")]).astype(
        np.int64, copy=False
    )

    # В отсортированном каталоге каждая пара «микрокатегория, регион» занимает
    # непрерывный диапазон строк. Сохраняем эти диапазоны для быстрого поиска.
    available = len(items)
    catalog_by_market = {}
    if available:
        bounds = np.r_[
            0, np.flatnonzero(np.any(items[1:, 1:] != items[:-1, 1:], axis=1)) + 1, available
        ]
        catalog_by_market = {
            tuple(items[start, 1:]): items[start:end]
            for start, end in zip(bounds[:-1], bounds[1:], strict=True)
        }

    # Группируем запросы по тем же ключам и добавляем персональные исключения.
    queries = defaultdict(list)
    database_requests = db.execute("""
        SELECT r.user_id,r.anchor_item_id,r.microcat_id,r.region_id,coalesce(b.items,[]::INTEGER[])
        FROM requests r LEFT JOIN blocked b USING(user_id,microcat_id,region_id)
        ORDER BY r.microcat_id,r.region_id,r.user_id,r.anchor_item_id
    """).fetchall()
    for user, anchor, cat, region, blocked in database_requests:
        queries[(cat, region)].append((user, anchor, blocked))
    result = {"user_id": [], "anchor_item_id": [], "items": [], "scores": []}
    model.eval()
    with torch.inference_mode():
        for market, records in queries.items():
            candidates = catalog_by_market.get(market)
            if candidates is None:
                continue
            # Если неизвестны и покупатель, и опора, персонального сигнала у башни нет.
            # Для такого запроса список кандидатов соберут остальные источники.
            values = np.array([(user, anchor, *market) for user, anchor, _ in records], dtype=np.int64)
            anchor_known = known(values[:, 1], seen_items)
            user_known = known(values[:, 0], seen_users)
            active = np.flatnonzero(anchor_known | user_known)
            if not len(active):
                continue

            # Кодируем объявления один раз на группу. Чтобы ограничить память, сравниваем
            # с ними не более 128 запросов за один раз.
            candidate_input = torch.as_tensor(candidates, device=device, dtype=torch.long)
            vectors = torch.cat(
                [model.encode_candidates(chunk) for chunk in candidate_input.split(16384)]
            )
            candidate_ids = candidates[:, 0]
            for offset in range(0, len(active), 128):
                index = active[offset : offset + 128]
                batch = torch.as_tensor(values[index], device=device, dtype=torch.long)
                q = model.encode_queries(
                    batch,
                    torch.as_tensor(anchor_known[index], device=device),
                    torch.as_tensor(user_known[index], device=device),
                )

                # К уже состоявшимся контактам добавляем опору. Запрашиваем у topk запас,
                # чтобы после исключений получить до SOURCE_LIMIT допустимых объявлений.
                blocks = [set(records[i][2]) | {records[i][1]} for i in index]
                shortlist = min(len(candidates), SOURCE_LIMIT + max(map(len, blocks)))
                scores, positions = torch.topk(q @ vectors.T, k=shortlist, dim=1, sorted=False)
                ids = candidate_ids[positions.cpu().numpy()]
                scores = scores.cpu().numpy()
                for i, blocked, ids_for_request, scores_for_request in zip(
                    index, blocks, ids, scores, strict=True
                ):
                    # Сортируем по убыванию сходства, а при равенстве — по ID.
                    # Одни и те же индексы задают порядок объявлений и их оценок.
                    sorted_idx = np.lexsort((ids_for_request, -scores_for_request))
                    kept = [k for k in sorted_idx if ids_for_request[k] not in blocked][:SOURCE_LIMIT]
                    if kept:
                        result["user_id"].append(records[i][0])
                        result["anchor_item_id"].append(records[i][1])
                        result["items"].append(ids_for_request[kept].tolist())
                        result["scores"].append(scores_for_request[kept].tolist())

    # Сохраняем параллельные списки в Parquet. Их позиции понадобятся для RRF,
    # а численные значения сходства станут признаками ранкера.
    db.register("tower_output", pd.DataFrame(result))
    db.sql("""SELECT user_id::INTEGER AS user_id,anchor_item_id::INTEGER AS anchor_item_id,
               items::INTEGER[] AS items,scores::FLOAT[] AS scores FROM tower_output""").write_parquet(
        str(path), compression="zstd"
    )
    return {
        "requests": len(database_requests),
        "requests_with_tower": len(result["items"]),
        "eligible_catalog_items": available,
        "candidate_rows": sum(map(len, result["items"])),
        "seconds": round(time.perf_counter() - started, 2),
    }

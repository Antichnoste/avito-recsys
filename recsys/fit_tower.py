"""Обучение двух башен в порядке времени. Все границы задаются в микросекундах."""

import json
from time import perf_counter

import duckdb
import numpy as np
import torch
import torch.nn.functional as F

from .config import DAY_US
from .tower import TwoTower

# Числа показывают, сколько суток осталось до конца истории. После последнего
# проверочного среза отдельно доучиваем башни на данных до момента 0.
DAYS = (10, 8, 6, 4, 3, 2, 1)
LOOKBACK_DAYS = 18
BATCH = 768
MAX_EPOCH_ROWS = 1_500_000
FIRST_EPOCHS = 4
UPDATE_EPOCHS = 2
SEED = 731
THREADS = 4


def prepare_pairs(scratch, history_file):
    print("PAIRS extracting views before favorites and first contacts", flush=True)
    with duckdb.connect(
        config={
            "threads": THREADS,
            "memory_limit": "13GB",
            "temp_directory": str(scratch / "spill"),
            "preserve_insertion_order": False,
        }
    ) as db:
        db.from_parquet(str(history_file)).create_view("history")
        # Для всех срезов один раз собираем возможные цели и время каждого действия.
        # Берём все первые сообщения с весом 5 и по хешу отбираем около четверти
        # добавлений в избранное с весом 3. Окно конкретного среза применяем позже.
        db.execute(
            """
            CREATE TEMP TABLE outcomes AS
            SELECT user_id, item_id, microcat_id, region_id, event_time_offset_us AS action_at,
                (event_time_offset_us + 30 * ?) // ? AS day_bin,
                CASE WHEN event_type = 'first_text_message' THEN 5 ELSE 3 END::UTINYINT AS gain
            FROM history
            WHERE event_time_offset_us < ? AND (
                event_type = 'first_text_message' OR
                (event_type = 'favorite' AND hash(user_id, item_id, event_time_offset_us) % 4 = 0)
            )
        """,
            [DAY_US, DAY_US, 0],
        )

        # Просмотр за предшествующие 24 часа мог попасть в день действия или в предыдущий.
        # Оставляем только эти дни для нужных покупателей, микрокатегорий и регионов.
        print("PAIRS indexing outcome days and markets", flush=True)
        db.execute("""
            CREATE TEMP TABLE outcome_keys AS
            SELECT DISTINCT user_id, microcat_id, region_id, day_bin - shift AS view_day
            FROM outcomes CROSS JOIN (VALUES (0), (1)) d(shift)
        """)
        db.execute(
            """
            CREATE TEMP TABLE eligible_views AS
            SELECT h.user_id, h.item_id AS anchor_item_id, h.microcat_id, h.region_id,
                   (h.event_time_offset_us + 30 * ?) // ? AS day_bin, h.event_time_offset_us AS viewed_at
            FROM history h
            SEMI JOIN outcome_keys k ON h.user_id = k.user_id AND h.microcat_id = k.microcat_id
                AND h.region_id = k.region_id AND (h.event_time_offset_us + 30 * ?) // ? = k.view_day
            WHERE h.event_type = 'view' AND h.event_time_offset_us < ?
        """,
            [DAY_US, DAY_US, DAY_US, DAY_US, 0],
        )

        # Теперь проверяем точное время просмотра относительно целевого действия.
        # Исключаем само целевое объявление. Для каждого из двух последних разных объявлений
        # создаём отдельную обучающую пару с одной и той же целью.
        print("PAIRS linking outcomes to the two last distinct anchors", flush=True)
        db.execute(
            """
            CREATE TEMP TABLE pairs AS
            WITH possible AS (
                SELECT o.user_id, v.anchor_item_id, o.item_id, o.microcat_id, o.region_id,
                    o.action_at, o.gain, max(v.viewed_at) AS last_view
                FROM outcomes o CROSS JOIN (VALUES (0), (1)) d(shift)
                JOIN eligible_views v ON v.user_id = o.user_id AND v.microcat_id = o.microcat_id
                    AND v.region_id = o.region_id AND v.day_bin = o.day_bin - d.shift
                WHERE v.anchor_item_id <> o.item_id AND v.viewed_at < o.action_at
                    AND v.viewed_at >= o.action_at - ?
                GROUP BY o.user_id, v.anchor_item_id, o.item_id, o.microcat_id, o.region_id, o.action_at, o.gain
            )
            SELECT user_id, anchor_item_id, item_id, microcat_id, region_id, action_at, gain
            FROM possible QUALIFY row_number() OVER (
                PARTITION BY user_id, item_id, action_at, gain ORDER BY last_view DESC, anchor_item_id
            ) <= 2
        """,
            [DAY_US],
        )
        # Сортировка по времени цели позволяет выбирать окно среза двоичным поиском.
        arrays = db.execute("""
            SELECT user_id, anchor_item_id, item_id, microcat_id, region_id, action_at, gain FROM pairs
            ORDER BY action_at, user_id, item_id, anchor_item_id, microcat_id, region_id, gain
        """).fetchnumpy()
    # Храним идентификаторы в одной матрице. Время задаёт границы выборки,
    # а вес действия используется при расчёте потерь.
    data = np.column_stack(
        [arrays[name] for name in ("user_id", "anchor_item_id", "item_id", "microcat_id", "region_id")]
    ).astype(np.int32, copy=False)
    assert np.all(arrays["action_at"] < 0)
    print(f"PAIRS total={len(data)}", flush=True)
    return data, arrays["action_at"], arrays["gain"]


def choose_examples(gains, first, last, rng):
    # Если все примеры за окно помещаются в одну эпоху, используем их целиком.
    ids = np.arange(first, last)
    if len(ids) <= MAX_EPOCH_ROWS:
        return ids

    # При превышении лимита отводим под сообщения около 72% выборки.
    # Если примеров одного типа мало, заполняем свободные места вторым типом.
    contacts = ids[gains[ids] == 5]
    favorites = ids[gains[ids] == 3]
    n_contacts = min(len(contacts), int(MAX_EPOCH_ROWS * 0.72))
    n_favorites = min(len(favorites), MAX_EPOCH_ROWS - n_contacts)
    n_contacts = MAX_EPOCH_ROWS - n_favorites
    return np.r_[
        rng.choice(contacts, n_contacts, replace=False),
        rng.choice(favorites, n_favorites, replace=False),
    ]


def train_snapshot(model, optimizers, data, action_at, gains, days, epochs, device, rng):
    # Берём только пары с целевым действием в интервале [срез − 18 суток, срез).
    # Правая граница исключает события, которые попадут в будущие метки ранкера.
    cutoff = -days * DAY_US
    first, last = np.searchsorted(action_at, [cutoff - LOOKBACK_DAYS * DAY_US, cutoff])
    assert first < last and action_at[last - 1] < cutoff
    seen_items = []
    seen_users = []
    history = []
    model.train()
    for epoch in range(epochs):
        start = perf_counter()
        chosen = choose_examples(gains, first, last, rng)
        # Группируем пары по микрокатегории и региону, перемешивая их внутри группы.
        # Так в батче чаще встречаются объявления, подходящие на роль альтернатив.
        chosen = chosen[np.lexsort((rng.random(len(chosen)), data[chosen, 4], data[chosen, 3]))]
        # Запоминаем ID из выборки, чтобы на инференсе распознавать незнакомые объекты.
        seen_items.append(np.unique(data[chosen, 1:3]))
        seen_users.append(np.unique(data[chosen, 0]))
        totals = torch.zeros(2, device=device)
        labels = torch.arange(BATCH, device=device)

        # Перемешиваем целые батчи. Для единственной пары нет отрицательного примера.
        for start_batch in rng.permutation((len(chosen) + BATCH - 1) // BATCH) * BATCH:
            batch = chosen[start_batch : start_batch + BATCH]
            if len(batch) < 2:
                continue
            values = torch.as_tensor(data[batch], device=device, dtype=torch.long)
            weights = torch.as_tensor(gains[batch], device=device, dtype=torch.float32)

            # Строка матрицы сходств соответствует запросу, столбец — объявлению.
            # На диагонали лежат целевые пары. Температура 0,08 усиливает различия оценок.
            queries = model.encode_queries(values[:, (0, 1, 3, 4)])
            candidates = model.encode_candidates(values[:, (2, 3, 4)])
            scores = queries @ candidates.T / 0.08
            # В качестве альтернатив оставляем только другие объявления той же микрокатегории
            # и региона. Повтор целевого ID в соседнем столбце был бы ложным отрицательным примером.
            same_market = (values[:, 3, None] == values[None, :, 3]) & (
                values[:, 4, None] == values[None, :, 4]
            )
            repeat_item = values[:, 2, None] == values[None, :, 2]
            diagonal = torch.eye(len(batch), dtype=torch.bool, device=device)
            eligible = (same_market & ~repeat_item) | diagonal

            # Маскируем недопустимые сравнения перед расчётом кросс-энтропии.
            # Усредняем потери с учётом веса действия каждой пары.
            loss_terms = F.cross_entropy(
                scores.masked_fill(~eligible, -1e4), labels[: len(batch)], reduction="none"
            )
            loss = (loss_terms * weights).sum() / weights.sum()
            # Один обратный проход даёт градиенты и для эмбеддингов, и для обеих сетей.
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for optimizer in optimizers:
                optimizer.step()
            totals[0] += loss.detach() * len(batch)
            totals[1] += len(batch)

        # При расчёте средней потери за эпоху учитываем фактический размер последнего батча.
        loss_sum, examples = totals.tolist()
        assert examples > 0 and np.isfinite(loss_sum)
        stat = {
            "epoch": epoch + 1,
            "examples": int(examples),
            "loss": loss_sum / examples,
            "seconds": round(perf_counter() - start, 2),
        }
        history.append(stat)
        print(f"EPOCH days={days} " + json.dumps(stat), flush=True)
    return (
        np.unique(np.concatenate(seen_items)),
        np.unique(np.concatenate(seen_users)),
        history,
        int(last - first),
    )


def snapshots(history_path, work):
    # Состояние оптимизаторов и генератора случайных чисел сохраняется между днями.
    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    data, times, gains = prepare_pairs(work, history_path)
    model = TwoTower()

    # Для таблиц эмбеддингов обновляем только затронутые строки через SparseAdam.
    # Полносвязные слои и нормализацию обеих башен обучаем через AdamW.
    tables = [
        layer.weight for layer in (model.item_a, model.item_b, model.user, model.microcat, model.region)
    ]
    networks = [*model.query_net.parameters(), *model.item_net.parameters()]
    optimizers = (
        torch.optim.SparseAdam(tables, lr=0.006),
        torch.optim.AdamW(networks, lr=0.0015, weight_decay=0.001),
    )
    seen_items = np.empty(0, dtype=np.int32)
    seen_users = np.empty(0, dtype=np.int32)

    # Продолжаем обучение с предыдущих весов, накапливая известные ID всех прошлых окон.
    for day in (*DAYS, 0):
        epochs = FIRST_EPOCHS if day == DAYS[0] else UPDATE_EPOCHS
        items, users, _, _ = train_snapshot(
            model, optimizers, data, times, gains, day, epochs, torch.device("cpu"), rng
        )
        seen_items = np.union1d(seen_items, items)
        seen_users = np.union1d(seen_users, users)
        # Возвращаем ту же модель в режиме оценки. Расчёт признаков текущего среза
        # нужно закончить до следующей итерации, которая обновит её веса.
        yield day, (model.eval(), seen_items, seen_users)

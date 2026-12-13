"""Кандидаты из популярности, истории, совместных просмотров и Two Tower."""

from .config import DAY_US, HOUR_US, POOL_LIMIT, SOURCE_LIMIT


def collect_known_contacts(db, cutoff):
    # По каждому покупателю из текущих запросов запоминаем все объявления, по которым
    # он уже писал до среза. Давность контакта здесь не ограничиваем.
    db.execute(
        """
        CREATE TEMP TABLE known_contacts AS
        SELECT DISTINCT h.user_id, h.item_id
        FROM history h SEMI JOIN (SELECT DISTINCT user_id FROM requests) u USING (user_id)
        WHERE h.event_type = 'first_text_message' AND h.event_time_offset_us < ?
    """,
        [cutoff],
    )


def prepare_blocked_items(db):
    # Группируем исключения по покупателю, микрокатегории и региону. Тогда при фильтрации
    # можно проверить кандидата по короткому списку для конкретного запроса.
    db.execute("""
        CREATE OR REPLACE TEMP TABLE blocked AS
        WITH request_buckets AS (
            SELECT DISTINCT user_id, microcat_id, region_id FROM requests
        )
        SELECT k.user_id, c.microcat_id, c.region_id, list(k.item_id) AS items
        FROM known_contacts k
        JOIN catalog c USING (item_id)
        SEMI JOIN request_buckets r USING (user_id, microcat_id, region_id)
        GROUP BY k.user_id, c.microcat_id, c.region_id
    """)


def recommend_popularity(db, cutoff, limit, *, lookback_days=7):
    prepare_blocked_items(db)
    # Считаем события за выбранное окно. В финальной конфигурации это сутки до среза.
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE popularity AS
        SELECT item_id,
            count(*) FILTER (WHERE event_type = 'first_text_message') AS messages,
            count(*) FILTER (WHERE event_type = 'favorite') AS favorites,
            count(*) FILTER (WHERE event_type = 'view') AS views
        FROM history
        WHERE event_time_offset_us >= ? AND event_time_offset_us < ?
        GROUP BY item_id
    """,
        [cutoff - lookback_days * DAY_US, cutoff],
    )

    # Строим общий рейтинг для каждой микрокатегории и региона. Сначала сравниваем
    # число сообщений, при равенстве — избранное, просмотры и ID объявления.
    # Берём запас на одну опору и самый длинный список исключений в группе.
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE ranked_buckets AS
        WITH sizes AS (
            SELECT r.microcat_id, r.region_id, ? + 1 + max(coalesce(len(b.items), 0)) AS pool_size
            FROM requests r LEFT JOIN blocked b USING (user_id, microcat_id, region_id)
            GROUP BY r.microcat_id, r.region_id
        ), ranked AS (
            SELECT c.microcat_id, c.region_id, c.item_id,
                row_number() OVER (
                    PARTITION BY c.microcat_id, c.region_id
                    ORDER BY coalesce(p.messages, 0) DESC, coalesce(p.favorites, 0) DESC,
                        coalesce(p.views, 0) DESC, c.item_id
                ) AS position
            FROM catalog c
            JOIN sizes s USING (microcat_id, region_id)
            LEFT JOIN popularity p USING (item_id)
            QUALIFY position <= s.pool_size
        )
        SELECT microcat_id, region_id, list(item_id ORDER BY position) AS items
        FROM ranked GROUP BY microcat_id, region_id
    """,
        [limit],
    )

    # Персонализируем общий рейтинг. Убираем опору и прошлые контакты покупателя,
    # после чего обрезаем оставшийся список до лимита источника.
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE source_popularity AS
        SELECT r.request_id, coalesce(list_slice(list_filter(
                list_slice(p.items, 1, ? + 1 + coalesce(len(b.items), 0)),
                lambda item: item <> r.anchor_item_id AND NOT coalesce(list_contains(b.items, item), false)
            ), 1, ?), []::INTEGER[]) AS items
        FROM requests r
        LEFT JOIN ranked_buckets p USING (microcat_id, region_id)
        LEFT JOIN blocked b USING (user_id, microcat_id, region_id)
    """,
        [limit, limit],
    )


# В числителе PMI — общая аудитория пары, умноженная на аудиторию всей группы.
# В знаменателе — произведение аудиторий опоры и кандидата по отдельности.
PMI_SCORE = "ln(v.common_users::DOUBLE * m.users / (a.users::DOUBLE * n.users))"


def user_history_candidates(
    db, cutoff, *, limit=SOURCE_LIMIT, lookback_us=14 * DAY_US, favorites_first=True
):
    # В финальной модели в начале списка стоят самые свежие действия. При одинаковом
    # времени выше ставим объявление, которое покупатель добавлял в избранное.
    order = "favorited DESC, last_touch DESC" if favorites_first else "last_touch DESC, favorited DESC"
    # В touches сворачиваем повторные действия в одну запись на объявление.
    # В ranked исключаем опору и выбираем лучшие варианты для каждого запроса.
    db.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE history_candidates AS
        WITH user_buckets AS (
            SELECT DISTINCT user_id, microcat_id, region_id FROM requests
        ), touches AS (
            SELECT h.user_id, h.item_id, c.microcat_id, c.region_id,
                bool_or(h.event_type = 'favorite') AS favorited,
                max(h.event_time_offset_us) AS last_touch
            FROM history h JOIN catalog c USING (item_id)
            SEMI JOIN user_buckets b ON b.user_id = h.user_id
                AND b.microcat_id = c.microcat_id AND b.region_id = c.region_id
            ANTI JOIN known_contacts k ON k.user_id = h.user_id AND k.item_id = h.item_id
            WHERE h.event_time_offset_us >= ? AND h.event_time_offset_us < ?
                AND h.event_type IN ('view', 'favorite')
            GROUP BY h.user_id, h.item_id, c.microcat_id, c.region_id
        ), ranked AS (
            SELECT r.request_id, t.item_id, row_number() OVER (
                PARTITION BY r.request_id
                ORDER BY {order}, t.item_id
            ) AS position
            FROM requests r JOIN touches t USING (user_id, microcat_id, region_id)
            WHERE t.item_id <> r.anchor_item_id
            QUALIFY position <= ?
        )
        SELECT request_id, list(item_id ORDER BY position) AS items
        FROM ranked GROUP BY request_id
    """,
        [cutoff - lookback_us, cutoff, limit],
    )


def prepare_i2i_counts(db, cutoff, weights=(1, 0, 0), *, lookback_us=14 * DAY_US, coview_us=HOUR_US):
    # Делим историю на интервалы длиной coview_us. Для каждого объявления достаточно
    # знать первое и последнее действие покупателя в интервале. Нулевой вес исключает
    # тип события из расчёта, поэтому с весами (1, 0, 0) остаются только просмотры.
    start = cutoff - lookback_us
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE action_bins AS
        WITH scoped_catalog AS (
            SELECT c.item_id, c.microcat_id, c.region_id
            FROM catalog c
            SEMI JOIN (SELECT DISTINCT microcat_id, region_id FROM requests) r USING (microcat_id, region_id)
        )
        SELECT h.user_id, h.item_id, c.microcat_id, c.region_id, w.weight,
            (h.event_time_offset_us - ?) // ? AS time_bin,
            min(h.event_time_offset_us) AS first_action,
            max(h.event_time_offset_us) AS last_action
        FROM history h JOIN scoped_catalog c USING (item_id)
        JOIN (VALUES ('view', ?), ('favorite', ?), ('first_text_message', ?)) w(event_type, weight)
            ON h.event_type = w.event_type AND w.weight > 0
        WHERE h.event_time_offset_us >= ? AND h.event_time_offset_us < ?
        GROUP BY h.user_id, h.item_id, c.microcat_id, c.region_id, w.weight, time_bin
    """,
        [start, coview_us, *weights, start, cutoff],
    )
    print("i2i: counting the users and strength of each pair", flush=True)
    # Ищем второе объявление в том же или соседнем интервале. Проверка времени
    # отсекает пары, для которых разница превышает окно совместного просмотра.
    # В common_users каждый покупатель учитывается один раз независимо от числа просмотров.
    db.execute(
        """
        CREATE OR REPLACE TEMP TABLE action_pairs AS
        WITH anchor_actions AS (
            SELECT a.*, a.time_bin + d.delta AS neighbor_bin
            FROM action_bins a
            SEMI JOIN all_anchors r ON a.item_id=r.anchor_item_id
            CROSS JOIN range(-1, 2) d(delta)
        ), user_pairs AS (
            SELECT a.item_id AS anchor_item_id, n.item_id, a.user_id,
                max(a.weight * n.weight) AS strength
            FROM anchor_actions a JOIN action_bins n ON a.user_id = n.user_id
                AND a.microcat_id = n.microcat_id AND a.region_id = n.region_id
                AND a.neighbor_bin = n.time_bin
            WHERE a.item_id <> n.item_id
                AND a.first_action <= n.last_action + ? AND n.first_action <= a.last_action + ?
            GROUP BY a.item_id, n.item_id, a.user_id
        )
        SELECT anchor_item_id, item_id, count(*) AS common_users, sum(strength) AS strength
        FROM user_pairs GROUP BY anchor_item_id, item_id
    """,
        [coview_us, coview_us],
    )

    # Для объявлений из найденных пар считаем полную аудиторию за окно, включая людей,
    # которые видели только одно из двух объявлений. Сумма квадратов нужна для косинуса.
    db.execute("""
        CREATE OR REPLACE TEMP TABLE i2i_audience AS
        WITH linked_items AS (
            SELECT anchor_item_id AS item_id FROM action_pairs
            UNION SELECT item_id FROM action_pairs
        ), per_user AS (
            SELECT v.item_id, v.microcat_id, v.region_id, v.user_id, max(v.weight) AS weight
            FROM action_bins v SEMI JOIN linked_items l USING (item_id)
            GROUP BY v.item_id, v.microcat_id, v.region_id, v.user_id
        )
        SELECT item_id, microcat_id, region_id, count(*) AS users, sum(weight * weight) AS squared_norm
        FROM per_user GROUP BY item_id, microcat_id, region_id
    """)


def rank_i2i_candidates(db, similarity, *, limit=SOURCE_LIMIT, min_common_users=1):
    # Все три меры близости используют одну таблицу пар. В финальной конфигурации выбран PMI.
    scores = {
        "cosine": "v.strength / sqrt(a.squared_norm::DOUBLE * n.squared_norm)",
        "jaccard": "v.common_users::DOUBLE / (a.users + n.users - v.common_users)",
        "pmi": PMI_SCORE,
    }
    score = scores[similarity]
    market_join = ""
    if similarity == "pmi":
        # Для PMI нужна ещё общая аудитория микрокатегории и региона.
        # Каждого покупателя учитываем один раз независимо от числа просмотренных объявлений.
        db.execute("""
            CREATE OR REPLACE TEMP TABLE market_audience AS
            SELECT microcat_id, region_id, count(DISTINCT user_id) AS users
            FROM action_bins GROUP BY microcat_id, region_id
        """)
        market_join = (
            "JOIN market_audience m ON m.microcat_id = a.microcat_id AND m.region_id = a.region_id"
        )

    # Порог по числу общих покупателей применяем до сортировки соседей.
    # Рейтинг один на опору, а список исключённых контактов у каждого покупателя свой.
    # Оставляем запас соседей, чтобы после фильтрации можно было заполнить список.
    db.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE i2i_candidates AS
        WITH sizes AS (
            SELECT r.anchor_item_id, ? + max(coalesce(len(b.items), 0)) AS pool_size
            FROM requests r LEFT JOIN blocked b USING (user_id, microcat_id, region_id)
            GROUP BY r.anchor_item_id
        ), ranked AS (
            SELECT v.anchor_item_id, v.item_id, row_number() OVER (
                PARTITION BY v.anchor_item_id
                ORDER BY {score} DESC, v.common_users DESC, v.item_id
            ) AS position
            FROM action_pairs v JOIN sizes s USING (anchor_item_id)
            JOIN i2i_audience a ON a.item_id = v.anchor_item_id
            JOIN i2i_audience n ON n.item_id = v.item_id
            {market_join}
            WHERE v.common_users >= ?
            QUALIFY position <= s.pool_size
        ), neighbor_lists AS (
            SELECT anchor_item_id, list(item_id ORDER BY position) AS items
            FROM ranked GROUP BY anchor_item_id
        )
        SELECT r.request_id, list_slice(list_filter(
            list_slice(n.items, 1, ? + coalesce(len(b.items), 0)),
            lambda item: NOT coalesce(list_contains(b.items, item), false)
        ), 1, ?) AS items
        FROM requests r JOIN neighbor_lists n USING (anchor_item_id)
        LEFT JOIN blocked b USING (user_id, microcat_id, region_id)
    """,
        [limit, min_common_users, limit, limit],
    )


def mix_ranked_sources(db, sources, *, offset=120, output_limit=POOL_LIMIT):
    # Из каждого активного источника берём ID объявления и его позицию начиная с единицы.
    # UNION ALL сохраняет все попадания одного кандидата в разные списки.
    active = [(table, weight, limit) for table, weight, limit in sources if weight > 0]
    max_weight = max(weight for _, weight, _ in active)
    source_ranks = "\nUNION ALL\n".join(
        f"""SELECT request_id, unnest(items) AS item_id, generate_subscripts(items, 1) AS source_rank,
                ?::DOUBLE AS source_weight
            FROM (SELECT request_id, list_slice(items, 1, ?) AS items FROM {table})"""
        for table, _, _ in active
    )
    # Деление весов на общий максимум меняет масштаб баллов, сохраняя порядок кандидатов.
    parameters = [value for _, weight, limit in active for value in (weight / max_weight, limit)]

    # В RRF каждый источник добавляет кандидату вес / (смещение + позиция).
    # Суммируем вклады по паре «запрос, объявление», при равенстве выбираем меньший ID.
    # LEFT JOIN оставляет в результате и запросы с пустым списком.
    db.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE recommendations AS
        WITH source_ranks AS (
            {source_ranks}
        ), scores AS (
            SELECT request_id, item_id, sum(source_weight / (? + source_rank)) AS rrf
            FROM source_ranks GROUP BY request_id, item_id
        ), ranked AS (
            SELECT request_id, item_id, row_number() OVER (
                PARTITION BY request_id ORDER BY rrf DESC, item_id
            ) AS position
            FROM scores QUALIFY position <= ?
        ), lists AS (
            SELECT request_id, list(item_id ORDER BY position) AS items
            FROM ranked GROUP BY request_id
        )
        SELECT r.request_id, coalesce(l.items, []::INTEGER[]) AS items
        FROM requests r LEFT JOIN lists l USING (request_id)
    """,
        [*parameters, offset, output_limit],
    )


def source_weights(config):
    # Сначала выделяем долю истории. Параметр i2i задаёт долю от остатка,
    # а всё, что осталось после этого, получает популярность.
    history = config["history_share"]
    remainder = 1 - history
    i2i = remainder * config["i2i_share_of_remainder"]
    return dict(
        zip(
            ("popularity", "history", "i2i"),
            map(lambda x: round(x, 12), (remainder - i2i, history, i2i)),
        )
    )


def generate(db, cutoff, config, tower_path):
    # У всех источников общие ограничения. Исключаем опору и прошлые контакты,
    # но разрешаем повторные рекомендации просмотренных объявлений.
    recommend_popularity(db, cutoff, SOURCE_LIMIT, lookback_days=config["popularity_days"])
    user_history_candidates(
        db, cutoff, lookback_us=config["history_days"] * DAY_US, favorites_first=False
    )

    # Строим пары совместных просмотров и по ним выбираем соседей каждой опоры.
    prepare_i2i_counts(
        db,
        cutoff,
        lookback_us=config["i2i_days"] * DAY_US,
        coview_us=config["coview_minutes"] * (HOUR_US // 60),
    )
    rank_i2i_candidates(db, config["similarity"], min_common_users=config["min_common_users"])
    db.execute("ALTER TABLE history_candidates RENAME TO source_history")
    db.execute("ALTER TABLE i2i_candidates RENAME TO source_i2i")

    # Two Tower возвращает списки по покупателю и опоре. Привязываем их к номерам запросов,
    # чтобы объединить с другими источниками и сохранить сходства для ранкера.
    db.execute(
        """
        CREATE TEMP TABLE source_tower AS
        SELECT r.request_id,t.items,t.scores FROM requests r
        JOIN read_parquet(?) t USING (user_id,anchor_item_id)
    """,
        [str(tower_path)],
    )

    # Выделяем вес Two Tower, пропорционально уменьшая веса остальных трёх источников.
    # Веса влияют на итоговый балл, число мест за источниками не закрепляем.
    tower = config["two_tower"]
    sources = [
        ("source_" + name, weight * (1 - tower["weight"]), config[name + "_limit"])
        for name, weight in source_weights(config).items()
    ]
    sources.append(("source_tower", tower["weight"], tower["limit"]))
    mix_ranked_sources(db, sources, offset=config["rrf_offset"])

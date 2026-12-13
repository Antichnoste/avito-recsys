"""Выбираем опору до разметки. Временной каталог содержит только известные на T объявления."""

from .candidates import collect_known_contacts
from .config import DAY_US, HOUR_US


def historical_requests(db, cutoff):
    # Восстанавливаем каталог на момент среза из доступной истории.
    # Максимум структуры берёт микрокатегорию и регион из одной последней записи.
    db.execute(
        """
        CREATE TEMP TABLE catalog AS
        WITH latest AS (
            SELECT item_id, max(struct_pack(
                event_time := event_time_offset_us,
                microcat_id := microcat_id,
                region_id := region_id
            )) AS metadata
            FROM history
            WHERE event_time_offset_us < ?
            GROUP BY item_id
        )
        SELECT item_id, metadata.microcat_id AS microcat_id, metadata.region_id AS region_id
        FROM latest
    """,
        [cutoff],
    )

    # За шесть часов до среза находим последний просмотр каждого объявления.
    # Затем выбираем одну опору на покупателя, микрокатегорию и регион. При равном
    # времени берём меньший ID, чтобы выбор не зависел от порядка чтения истории.
    db.execute(
        """
        CREATE TEMP TABLE requests AS
        WITH anchors AS (
            SELECT user_id, item_id AS anchor_item_id, max(event_time_offset_us) AS anchor_view_offset_us
            FROM history
            WHERE event_type = 'view' AND event_time_offset_us >= ? AND event_time_offset_us < ?
            GROUP BY user_id, item_id
        )
        SELECT row_number() OVER (ORDER BY a.user_id,a.anchor_item_id) AS request_id, a.*, c.microcat_id, c.region_id
        FROM anchors a JOIN catalog c ON c.item_id = a.anchor_item_id
        WHERE c.microcat_id IS NOT NULL AND c.region_id IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY a.user_id,c.microcat_id,c.region_id
            ORDER BY a.anchor_view_offset_us DESC,a.anchor_item_id)=1
    """,
        [cutoff - 6 * HOUR_US, cutoff],
    )


def prepare_targets(db, cutoff):
    # Цели ищем за сутки после среза. Убираем прошлые контакты и саму опору,
    # оставляем объявления из того же региона и микрокатегории в каталоге на момент среза.
    # Список целей строим до поиска кандидатов, чтобы учесть и пропуски генератора.
    db.execute(
        """
        CREATE TEMP TABLE targets AS
        WITH future_contacts AS (
            SELECT DISTINCT h.user_id, h.item_id
            FROM history h
            SEMI JOIN (SELECT DISTINCT user_id FROM requests) u USING (user_id)
            ANTI JOIN known_contacts k USING (user_id, item_id)
            WHERE h.event_type = 'first_text_message'
                AND h.event_time_offset_us >= ? AND h.event_time_offset_us < ?
        )
        SELECT q.request_id, list(f.item_id) AS items
        FROM future_contacts f JOIN catalog c USING (item_id)
        JOIN requests q USING (user_id, microcat_id, region_id)
        WHERE f.item_id <> q.anchor_item_id
        GROUP BY q.request_id
    """,
        [cutoff, cutoff + DAY_US],
    )


def training_requests(db, day):
    # Для day=1 оцениваем последние сутки истории. При day=0 окно разметки ушло бы в будущее.
    if day < 1:
        raise ValueError("A complete 24 hour label window is required")
    t = -day * DAY_US
    # Выбор опоры и список прошлых контактов зависят исключительно от событий до t.
    historical_requests(db, t)
    collect_known_contacts(db, t)
    prepare_targets(db, t)
    # Для запроса без целей IDCG равен нулю. Остальные запросы учитываем в знаменателе
    # метрик даже тогда, когда в их выдаче нет попаданий.
    db.execute("DELETE FROM requests WHERE request_id NOT IN (SELECT request_id FROM targets)")
    return db.execute("SELECT count(*) FROM requests").fetchall()[0][0]

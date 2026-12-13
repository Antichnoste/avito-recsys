"""Статистики до отсечения, сессии, конверсия и связи между объявлениями."""

from .candidates import PMI_SCORE
from .config import ALPHA, DAY_US, GROUPS, HALF_LIVES, HOUR_US, RATES, WINDOWS

DAY = DAY_US
HR = HOUR_US


def prepare_future_action_grades(db, cutoff):
    # Только для обучения смотрим на следующие 24 часа. Из просмотра (1) и избранного (2)
    # берём более сильное действие. Первые сообщения уже размечены в таблице targets.
    db.execute(
        """
        CREATE TEMP TABLE ranker_future_action_grades AS
        SELECT h.user_id, h.item_id,
               max(CASE WHEN h.event_type = 'favorite' THEN 2 ELSE 1 END)::UTINYINT AS grade
        FROM history h
        SEMI JOIN (SELECT DISTINCT user_id FROM ranker_rows) u USING (user_id)
        WHERE h.event_time_offset_us >= ? AND h.event_time_offset_us < ?
          AND h.event_type IN ('view', 'favorite')
        GROUP BY h.user_id, h.item_id
    """,
        [cutoff, cutoff + DAY_US],
    )


def build_ranker_features(db, cutoff, *, training):
    # Для обучения оставляем запросы, где хотя бы один кандидат привёл к сообщению
    # и хотя бы один остался без сообщения. На валидации сохраняем и полные промахи.
    group_filter = (
        """WHERE list_has_any(p.items, t.items)
        AND len(list_intersect(p.items, t.items)) < len(p.items)"""
        if training
        else ""
    )

    # Разворачиваем список в строки «запрос, кандидат» с исходным местом в RRF.
    # label показывает попадание кандидата в цели. target_count включает все цели запроса.
    db.execute(f"""
        CREATE TEMP TABLE ranker_rows AS
        WITH candidates AS (
            SELECT p.request_id, unnest(p.items) AS item_id, generate_subscripts(p.items, 1) AS rrf_rank,
                t.items AS relevant_items
            FROM recommendations p JOIN targets t USING (request_id)
            {group_filter}
        )
        SELECT c.request_id, r.user_id, r.anchor_item_id, c.item_id, c.rrf_rank,
            r.anchor_view_offset_us, len(c.relevant_items) AS target_count,
            list_contains(c.relevant_items, c.item_id)::UTINYINT AS label
        FROM candidates c JOIN requests r USING (request_id)
    """)

    # Собираем статистику объявлений до среза за сутки и неделю. Последняя известная
    # локация нужна и для кандидата, и для опоры, чтобы проверить их совпадение.
    db.execute(
        """
        CREATE TEMP TABLE ranker_item_stats AS
        WITH item_ids AS (
            SELECT item_id FROM ranker_rows
            UNION SELECT anchor_item_id FROM ranker_rows
        ), events AS (
            SELECT h.item_id, h.event_type, h.event_time_offset_us, h.microcat_id, h.region_id, h.location_id,
                h.event_time_offset_us >= ? AS last_day, h.event_time_offset_us >= ? AS last_week
            FROM history h SEMI JOIN item_ids USING (item_id)
            WHERE h.event_time_offset_us < ?
        )
        SELECT item_id,
            (max(struct_pack(time := event_time_offset_us, microcat := microcat_id,
                region := region_id, location := location_id))).location AS location_id,
            count(*) FILTER (WHERE last_day AND event_type = 'view') AS views_1d,
            count(*) FILTER (WHERE last_day AND event_type = 'favorite') AS favorites_1d,
            count(*) FILTER (WHERE last_day AND event_type = 'first_text_message') AS messages_1d,
            count(*) FILTER (WHERE last_week AND event_type = 'view') AS views_7d,
            count(*) FILTER (WHERE last_week AND event_type = 'favorite') AS favorites_7d,
            count(*) FILTER (WHERE last_week AND event_type = 'first_text_message') AS messages_7d
        FROM events GROUP BY item_id
    """,
        [cutoff - DAY_US, cutoff - 7 * DAY_US, cutoff],
    )

    # Для каждой пары «покупатель, кандидат» считаем просмотры и добавления в избранное
    # за всю доступную историю, а также время последнего из этих действий.
    db.execute(
        """
        CREATE TEMP TABLE ranker_user_stats AS
        SELECT h.user_id, h.item_id,
            count(*) FILTER (WHERE h.event_type = 'view') AS user_views,
            count(*) FILTER (WHERE h.event_type = 'favorite') AS user_favorites,
            max(h.event_time_offset_us) AS last_action
        FROM history h SEMI JOIN (SELECT DISTINCT user_id, item_id FROM ranker_rows) r USING (user_id, item_id)
        WHERE h.event_time_offset_us < ? AND h.event_type IN ('view', 'favorite')
        GROUP BY h.user_id, h.item_id
    """,
        [cutoff],
    )

    # При обучении первое сообщение имеет приоритет над остальными действиями.
    # Отсутствие действий обозначаем классом 0. На валидации достаточно бинарной метки.
    grade_column = ""
    grade_join = ""
    if training:
        prepare_future_action_grades(db, cutoff)
        grade_column = "(CASE WHEN c.label = 1 THEN 3 ELSE coalesce(future.grade, 0) END)::UTINYINT AS graded_label,"
        grade_join = "LEFT JOIN ranker_future_action_grades future ON future.user_id = c.user_id AND future.item_id = c.item_id"

    # Собираем базовые признаки. Кандидат может прийти из одного источника, поэтому
    # для остальных сохраняем пропуск позиции. Сходство Two Tower берём из списка
    # оценок по тому же индексу, по которому нашли объявление в списке кандидатов.
    db.execute(
        f"""
        CREATE TEMP TABLE ranker_features AS
        SELECT ?::BIGINT AS cutoff_us, c.request_id, c.user_id, c.item_id, c.label, c.target_count, c.rrf_rank,
            {grade_column}
            list_position(p.items, c.item_id) AS pop_rank,
            list_position(h.items, c.item_id) AS history_rank,
            list_position(i.items, c.item_id) AS i2i_rank,
            {PMI_SCORE} AS pmi, coalesce(v.common_users, 0) AS common_users,
            (s.location_id = anchor.location_id)::UTINYINT AS same_location,
            coalesce(s.views_1d, 0) AS views_1d, coalesce(s.favorites_1d, 0) AS favorites_1d,
            coalesce(s.messages_1d, 0) AS messages_1d, coalesce(s.views_7d, 0) AS views_7d,
            coalesce(s.favorites_7d, 0) AS favorites_7d, coalesce(s.messages_7d, 0) AS messages_7d,
            coalesce(u.user_views, 0) AS user_views, coalesce(u.user_favorites, 0) AS user_favorites,
            (? - u.last_action) / ? AS hours_since_user_action,
            (? - c.anchor_view_offset_us) / ? AS hours_since_anchor_view,
            list_position(tw.items, c.item_id) AS tower_rank,
            list_extract(tw.scores, list_position(tw.items, c.item_id)) AS tower_similarity
        FROM ranker_rows c
        LEFT JOIN source_tower tw ON tw.request_id = c.request_id
        LEFT JOIN source_popularity p ON p.request_id = c.request_id
        LEFT JOIN source_history h ON h.request_id = c.request_id
        LEFT JOIN source_i2i i ON i.request_id = c.request_id
        LEFT JOIN ranker_item_stats s ON s.item_id = c.item_id
        LEFT JOIN ranker_item_stats anchor ON anchor.item_id = c.anchor_item_id
        LEFT JOIN ranker_user_stats u ON u.user_id = c.user_id AND u.item_id = c.item_id
        {grade_join}
        LEFT JOIN action_pairs v ON v.anchor_item_id = c.anchor_item_id AND v.item_id = c.item_id
        LEFT JOIN i2i_audience a ON a.item_id = v.anchor_item_id
        LEFT JOIN i2i_audience n ON n.item_id = v.item_id
        LEFT JOIN market_audience m ON m.microcat_id = a.microcat_id AND m.region_id = a.region_id
    """,
        [cutoff, cutoff, HOUR_US, cutoff, HOUR_US],
    )


def prepare_context(db, t):
    # Строим сессии по всей активности покупателя до среза, включая другие категории.
    # Пауза больше 30 минут начинает новую сессию. События с одинаковым временем
    # получают один номер шага, чтобы расстояние между ними было нулевым.
    db.execute(f"""
        CREATE TEMP TABLE ev AS
        WITH e AS (
          SELECT user_id, item_id, event_type, event_time_offset_us AS ts
          FROM history SEMI JOIN (SELECT DISTINCT user_id FROM requests) r USING(user_id)
          WHERE event_time_offset_us < {t}
        ), seq AS (
          SELECT *, dense_rank() OVER w AS step,
                 (ts - lag(ts) OVER w > {HR // 2})::INTEGER AS gap
          FROM e WINDOW w AS (PARTITION BY user_id ORDER BY ts)
        ), sessions AS (
          SELECT *, sum(coalesce(gap,0)) OVER (PARTITION BY user_id ORDER BY ts)::INTEGER AS session_id
          FROM seq
        )
        SELECT *, max(session_id) OVER (PARTITION BY user_id) AS latest_id,
               count(*) OVER (PARTITION BY user_id, session_id) AS session_len
        FROM sessions
    """)
    assert db.execute("SELECT max(ts) FROM ev").fetchone()[0] < t

    # В каждой микрокатегории и регионе оставляем до 30 недавних объявлений за 14 суток.
    # Избранное даёт тройной вес. За каждые сутки с последнего действия вес падает вдвое.
    db.execute(f"""
        CREATE TEMP TABLE profiles AS
        WITH u AS (
          SELECT user_id, item_id AS seed_id, max(ts) AS touched, bool_or(event_type='favorite') AS fav
          FROM ev WHERE ts >= {t - 14 * DAY} AND event_type IN ('view','favorite')
          GROUP BY user_id, item_id
        )
        SELECT u.*,c.microcat_id,c.region_id,
               (CASE WHEN fav THEN 3 ELSE 1 END)*pow(2., (touched - ({t}))/{DAY}) AS importance,
               row_number() OVER (PARTITION BY user_id,c.microcat_id,c.region_id
                                  ORDER BY touched DESC,seed_id) AS recent
        FROM u JOIN catalog c ON c.item_id=u.seed_id
        SEMI JOIN (SELECT DISTINCT user_id,microcat_id,region_id FROM requests) r
          ON u.user_id=r.user_id AND c.microcat_id=r.microcat_id AND c.region_id=r.region_id
        QUALIFY recent <= 30
    """)

    # Для сравнения с кандидатом нужны пять недавних объявлений помимо самой опоры.
    # Считаем PMI с запасом на одно объявление на случай, если опора входит в эту пятёрку.
    db.execute("""
        CREATE TEMP TABLE all_anchors AS
        SELECT anchor_item_id FROM requests UNION SELECT seed_id FROM profiles WHERE recent <= 6
    """)


def personal_and_sessions(db, t):
    # Для каждого периода полураспада строим отдельный счётчик интереса.
    # Просмотр добавляет единицу, избранное — три, а давность уменьшает вклад события.
    decays = ", ".join(
        f"sum(if(event_type='favorite',3.,1.)*pow(2.,(ts - ({t}))/{HR * h})) AS decay_{h}h"
        for h in HALF_LIVES
    )

    # В таблице personal каждая строка относится к паре «покупатель, объявление».
    # Помимо частоты просмотров учитываем интервалы и возвраты после добавления в избранное.
    db.execute(f"""
        CREATE TEMP TABLE personal AS
        WITH s AS (
          SELECT user_id,item_id,
            count(*) FILTER (WHERE event_type='view' AND ts>={t - HR}) AS views_user_1h,
            count(*) FILTER (WHERE event_type='view' AND ts>={t - 6 * HR}) AS views_user_6h,
            count(*) FILTER (WHERE event_type='view' AND ts>={t - DAY}) AS views_user_24h,
            count(*) FILTER (WHERE event_type='view' AND ts>={t - 7 * DAY}) AS views_user_7d,
            count(*) FILTER (WHERE event_type='view') AS n,
            min(ts) FILTER (WHERE event_type='view') AS v0,
            max(ts) FILTER (WHERE event_type='view') AS v1,
            max(ts) FILTER (WHERE event_type='favorite') AS f1,
            count(DISTINCT (({t}-1-ts)//{DAY})) FILTER (WHERE event_type='view') AS view_days,
            count(DISTINCT session_id) AS sessions_with_item,
            bool_or(session_id=latest_id)::INTEGER AS in_latest_session,
            {decays}
          FROM ev WHERE event_type IN ('view','favorite') GROUP BY user_id,item_id
        )
        SELECT *, ({t}-v0)/{HR} AS age_first_view, ({t}-f1)/{HR} AS age_last_favorite,
              (v1-v0)/{HR}/nullif(n-1,0) AS mean_view_gap_h,
              coalesce(v1>f1,false)::INTEGER AS returned_after_favorite,
              (f1 IS NOT NULL AND (v1 IS NULL OR f1>=v1))::INTEGER AS last_was_favorite
        FROM s
    """)

    # Находим сессию конкретного просмотра опоры по его времени. Она может отличаться
    # от последней сессии покупателя. Внутри неё измеряем расстояние от кандидата до опоры
    # в шагах и минутах, отдельно учитывая действия до и после просмотра опоры.
    db.execute(f"""
        CREATE TEMP TABLE within_session AS
        WITH anchors AS (
          SELECT DISTINCT r.request_id, r.user_id, e.session_id, e.step, e.ts, e.session_len
          FROM requests r JOIN ev e ON e.user_id=r.user_id AND e.item_id=r.anchor_item_id
          AND e.ts=r.anchor_view_offset_us AND e.event_type='view'
        )
        SELECT a.request_id,e.item_id,1 AS in_anchor_session,
             count(*) FILTER (WHERE e.event_type='view') AS anchor_session_views,
             count(*) FILTER (WHERE e.event_type='favorite') AS anchor_session_favorites,
             min(abs(a.step-e.step)) AS touches_apart,
             min(abs(a.ts-e.ts))/{HR // 60} AS nearest_minutes,
             min(a.ts-e.ts) FILTER (WHERE e.ts<a.ts)/{HR // 60} AS before_anchor_min,
             min(e.ts-a.ts) FILTER (WHERE e.ts>a.ts)/{HR // 60} AS after_anchor_min,
             count(*)/max(a.session_len) AS anchor_session_share,
             (count(*) FILTER (WHERE e.event_type='view')>1)::INTEGER AS repeat_in_session
        FROM anchors a JOIN ev e USING(user_id,session_id)
        WHERE e.event_type IN ('view','favorite') GROUP BY a.request_id,e.item_id
    """)


def profile_pmi(db):
    # Сравниваем кандидата с пятью последними объявлениями профиля, исключая опору.
    # Для каждой пары с двумя и более общими покупателями считаем PMI, затем сводим
    # сходства в признаки одного кандидата. Отдельно выделяем избранное и самый свежий товар.
    db.execute("""
        CREATE TEMP TABLE profile_pmi AS
        WITH context AS (
           SELECT r.request_id,p.seed_id,p.importance,p.fav,
             row_number() OVER (PARTITION BY r.request_id ORDER BY p.recent) AS seq
           FROM requests r JOIN profiles p USING(user_id,microcat_id,region_id)
           WHERE p.recent<=6 AND p.seed_id<>r.anchor_item_id
           QUALIFY seq<=5
        ), edges AS (
           SELECT v.anchor_item_id AS seed_id,v.item_id,v.common_users,
                  ln(v.common_users::DOUBLE*m.users/(a.users::DOUBLE*b.users)) AS pmi
           FROM action_pairs v JOIN i2i_audience a ON v.anchor_item_id=a.item_id
           JOIN i2i_audience b ON b.item_id=v.item_id
           JOIN market_audience m ON a.microcat_id=m.microcat_id AND a.region_id=m.region_id
           WHERE v.common_users>=2
        )
        SELECT q.request_id, e.item_id, max(pmi) AS profile_max_pmi,avg(pmi) AS profile_mean_pmi,
             sum(importance*pmi)/sum(importance) AS profile_weighted_pmi,count(*) AS profile_neighbors,
             max(pmi) FILTER (WHERE fav) AS profile_favorite_pmi,
             max(pmi) FILTER (WHERE seq=1) AS profile_recent_pmi,max(common_users) AS profile_max_common
        FROM context q JOIN edges e USING(seed_id)
        SEMI JOIN ranker_features f ON q.request_id=f.request_id AND e.item_id=f.item_id
        GROUP BY q.request_id,e.item_id
    """)


def conversion(db, t):
    # Для каждого окна собираем SQL в три этапа. Сначала находим время действий
    # покупателя, затем считаем переходы по объявлению и в конце сглаживаем доли.
    times, counts, values = [], [], []
    for n in WINDOWS:
        # Для начала перехода берём первое действие, для завершения — последнее.
        # Избранное может быть и началом, и концом перехода, поэтому нужны обе отметки времени.
        for name, kind, agg in [
            ("v", "view", "min"),
            ("f", "favorite", "min"),
            ("lf", "favorite", "max"),
            ("m", "first_text_message", "max"),
        ]:
            times.append(
                f"{agg}(ts) FILTER(WHERE ts>={t - n * DAY} AND event_type='{kind}') AS {name}{n}"
            )

        # В знаменателе считаем покупателей с исходным действием. В числителе остаются
        # те, у кого целевое действие было строго позже него в том же окне.
        counts.extend([f"count(v{n}) AS nv{n}", f"count(f{n}) AS nf{n}"])
        for rate, key, condition in zip(
            RATES, ("nv", "nv", "nf"), (f"m{n}>v{n}", f"lf{n}>v{n}", f"m{n}>f{n}"), strict=True
        ):
            k = f"{rate}_{n}d"
            counts.append(f"count(*) FILTER(WHERE {condition}) AS x_{k}")
            a, b = f"coalesce(x_{k},0)", f"coalesce({key}{n},0)"
            # Базовую долю берём по микрокатегории и региону. Если наблюдений нет,
            # используем общую долю, затем ноль. ALPHA задаёт вес этой оценки при сглаживании.
            prior = f"coalesce(sum({a}) OVER w/nullif(sum({b}) OVER w,0),sum({a}) OVER ()/nullif(sum({b}) OVER (),0),0.)"
            values.extend(
                [f"{a}/nullif({b},0) AS {k}", f"({a}+{ALPHA}*{prior})/({b}+{ALPHA}) AS smoothed_{k}"]
            )

    # Сначала группируем события по объявлению и покупателю. Повторные просмотры
    # одного человека не должны увеличивать число покупателей в знаменателе.
    db.execute(f"""
        CREATE TEMP TABLE rates AS
        WITH past AS (
           SELECT user_id,item_id,event_type,event_time_offset_us AS ts FROM history
           WHERE event_time_offset_us>={t - 7 * DAY} AND event_time_offset_us<{t}
        ), pairs AS (
           SELECT item_id,user_id,{",".join(times)} FROM past GROUP BY item_id,user_id
        ), totals AS (
           SELECT item_id,{",".join(counts)} FROM pairs GROUP BY item_id
        )
        SELECT c.item_id,{",".join(values)}
        FROM catalog c LEFT JOIN totals USING(item_id)
        SEMI JOIN (SELECT DISTINCT microcat_id,region_id FROM requests) r USING(microcat_id,region_id)
        WINDOW w AS (PARTITION BY c.microcat_id,c.region_id)
    """)
    # Проверяем границы обычных и сглаженных конверсий. При пустом знаменателе
    # исходная доля может оставаться неопределённой.
    checks = " OR ".join(
        f"({name} NOT BETWEEN 0.0 AND 1.0)" for name in GROUPS["cr_raw"] + GROUPS["cr_smooth"]
    )
    assert db.execute("SELECT count(*) FROM rates WHERE " + checks).fetchone()[0] == 0


def trends(db, t):
    # Для каждого типа действия измеряем активность за шесть часов и изменение за сутки.
    # В логарифме отношения прибавляем единицу к обоим счётчикам на случай нулей.
    cols = []
    for action, name in [
        ("view", "views"),
        ("favorite", "favorites"),
        ("first_text_message", "messages"),
    ]:
        current = f"count(*) FILTER (WHERE ts>={t - DAY} AND event_type='{action}')"
        prev = f"count(*) FILTER (WHERE ts>={t - 2 * DAY} AND ts<{t - DAY} AND event_type='{action}')"
        cols.extend(
            [
                f"count(*) FILTER (WHERE ts>={t - 6 * HR} AND event_type='{action}') AS {name}_6h",
                f"ln((1+{current})/(1+{prev})) AS {name}_log_growth",
            ]
        )

    # Время отсчитываем с первого наблюдаемого события. Даты публикации в истории нет.
    # Для последнего просмотра и сообщения отдельно считаем давность в часах.
    db.execute(f"""
        CREATE TEMP TABLE item_trend AS
        SELECT item_id, ({t}-min(ts))/{HR} AS hours_seen,
           ({t}-max(ts) FILTER (WHERE event_type='view'))/{HR} AS age_last_view,
           ({t}-max(ts) FILTER (WHERE event_type='first_text_message'))/{HR} AS age_last_message,
           {",".join(cols)}
        FROM (SELECT item_id,event_type,event_time_offset_us AS ts FROM history
              SEMI JOIN (SELECT DISTINCT item_id FROM ranker_features) f USING(item_id)
              WHERE event_time_offset_us<{t}) h
        GROUP BY item_id
    """)


def export_features(db, path, base):
    # Отсутствие события даёт ноль для счётчиков и флагов. У давности, позиции и сходства
    # ноль имеет самостоятельный смысл, поэтому для них сохраняем пропуски.
    zeros = {
        "in_anchor_session",
        "in_latest_session",
        "sessions_with_item",
        "anchor_session_views",
        "anchor_session_favorites",
        "repeat_in_session",
        "anchor_session_share",
        "profile_neighbors",
        "views_user_1h",
        "views_user_6h",
        "views_user_24h",
        "views_user_7d",
        "view_days",
        "last_was_favorite",
        "returned_after_favorite",
    }
    # В Parquet выводим табличные признаки. Пять векторных сходств считаем отдельно.
    names = list(base) + [f for k, v in GROUPS.items() if k != "vectors" for f in v]
    assert len(names) == len(set(names))
    cols = []
    for name in names:
        v = f"coalesce({name},0)" if name in zeros or name.startswith("decay_") else name
        cols.append(f"{v}::FLOAT AS {name}")
    # На обучении grade содержит классы от 0 до 3, на валидации — метку первого сообщения.
    # Метки и число целей храним отдельно от признаков, чтобы модель не видела будущих действий.
    grade = "f.graded_label" if "graded_label" in db.table("ranker_features").columns else "f.label"
    db.execute("SET preserve_insertion_order=true")
    # Единый порядок по запросу и рангу RRF позволяет совместить строки Parquet
    # со строками векторных признаков по номеру без повторного соединения таблиц.
    db.execute(
        f"""
        COPY (
          SELECT f.request_id,f.user_id,f.item_id,f.label,{grade} AS grade,
                 f.target_count::INTEGER AS target_count,{",".join(cols)}
          FROM ranker_features f
          LEFT JOIN personal u USING(user_id,item_id)
          LEFT JOIN within_session sess USING(request_id,item_id)
          LEFT JOIN profile_pmi prof USING(request_id,item_id)
          LEFT JOIN rates cr USING(item_id)
          LEFT JOIN item_trend tr USING(item_id)
          ORDER BY f.request_id,f.rrf_rank
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 65536)
    """,
        [str(path)],
    )


def export_vector_inputs(db, folder):
    # После закрытия DuckDB модулю vectors нужны профили и только те запросы,
    # для которых в таблице признаков есть кандидаты.
    db.table("profiles").write_parquet(str(folder / "profiles.parquet"), compression="zstd")
    db.sql("""
       SELECT r.request_id, r.user_id, r.anchor_item_id, r.microcat_id, r.region_id
       FROM requests r SEMI JOIN ranker_features USING(request_id)
       ORDER BY request_id
    """).write_parquet(str(folder / "queries.parquet"), compression="zstd")

    # По одному разу сохраняем объявления, которые предстоит закодировать.
    # Это могут быть кандидаты, опоры или элементы истории покупателя.
    db.sql("""
       SELECT item_id, microcat_id,region_id FROM catalog
       SEMI JOIN (
         SELECT DISTINCT item_id FROM ranker_features
         UNION SELECT anchor_item_id FROM requests
         UNION SELECT seed_id FROM profiles
       ) b USING(item_id) ORDER BY item_id
    """).write_parquet(str(folder / "items.parquet"), compression="zstd")

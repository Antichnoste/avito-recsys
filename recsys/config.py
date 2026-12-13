"""Параметры зафиксированного решения и порядок признаков ранкера."""

# Время в истории задано в микросекундах относительно конца наблюдений.
HOUR_US = 3_600_000_000
DAY_US = 24 * HOUR_US

# Сначала ограничиваем выдачу каждого источника, затем общий список после объединения.
SOURCE_LIMIT = 200
POOL_LIMIT = 500

# Строим пять счётчиков. В каждом вес действия уменьшается вдвое за указанное число часов.
HALF_LIVES = (1, 6, 24, 72, 168)

# Для каждой конверсии строим два окна в сутках. ALPHA задаёт вес базовой конверсии.
ALPHA = 50
WINDOWS = (1, 7)
RATES = ("view_to_message", "view_to_favorite", "favorite_to_message")

# Имена признаков по группам используются при сборке SQL и матрицы LightGBM.
GROUPS = {
    "personal": [
        "views_user_1h",
        "views_user_6h",
        "views_user_24h",
        "views_user_7d",
        "age_first_view",
        "age_last_favorite",
        "mean_view_gap_h",
        "view_days",
        "returned_after_favorite",
        "last_was_favorite",
        *[f"decay_{h}h" for h in HALF_LIVES],
    ],
    "session": [
        "in_anchor_session",
        "in_latest_session",
        "anchor_session_views",
        "anchor_session_favorites",
        "touches_apart",
        "nearest_minutes",
        "before_anchor_min",
        "after_anchor_min",
        "sessions_with_item",
        "anchor_session_share",
        "repeat_in_session",
    ],
    "history_pmi": [
        "profile_max_pmi",
        "profile_mean_pmi",
        "profile_weighted_pmi",
        "profile_neighbors",
        "profile_favorite_pmi",
        "profile_recent_pmi",
        "profile_max_common",
    ],
    "cr_raw": [f"{rate}_{n}d" for n in WINDOWS for rate in RATES],
    "cr_smooth": [f"smoothed_{rate}_{n}d" for n in WINDOWS for rate in RATES],
    "trend": [
        "hours_seen",
        "age_last_view",
        "age_last_message",
        "views_6h",
        "favorites_6h",
        "messages_6h",
        "views_log_growth",
        "favorites_log_growth",
        "messages_log_growth",
    ],
    "vectors": ["query_cosine", "anchor_cosine", "recent5_cosine", "favorite_cosine", "profile_cosine"],
}

# Базовые признаки описывают источники кандидата, объявление и действия покупателя.
FEATURES = (
    "rrf_rank",
    "pop_rank",
    "history_rank",
    "i2i_rank",
    "pmi",
    "common_users",
    "same_location",
    "views_1d",
    "favorites_1d",
    "messages_1d",
    "views_7d",
    "favorites_7d",
    "messages_7d",
    "user_views",
    "user_favorites",
    "hours_since_user_action",
    "hours_since_anchor_view",
    "tower_rank",
    "tower_similarity",
)


# Порядок столбцов един для обучения и предсказания.
RANKER_COLUMNS = list(FEATURES) + [
    name
    for key in ("history_pmi", "personal", "trend", "vectors", "session", "cr_smooth")
    for name in GROUPS[key]
]

import duckdb
import torch

from . import candidates, features
from .config import FEATURES
from .tower import retrieve
from .vectors import vectors


def connect(data, work):
    db = duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "14GB",
            "preserve_insertion_order": False,
            "temp_directory": str(work / "spill"),
        }
    )
    db.from_parquet(str(data / "history.parquet")).create_view("history")
    return db


def real_requests(db, data, requests):
    db.from_parquet(str(data / "catalog.parquet")).create_view("catalog")
    db.from_parquet(str(requests)).create_view("input_requests")
    # Присваиваем запросам последовательные номера для чтения порциями в ранкере
    db.execute("""
        CREATE TEMP TABLE requests AS
        SELECT row_number() OVER (ORDER BY r.request_id) AS request_id,
            r.request_id AS submission_id, r.user_id, r.anchor_item_id, r.anchor_view_offset_us,
            c.microcat_id, c.region_id
        FROM input_requests r JOIN catalog c ON c.item_id=r.anchor_item_id
    """)
    # Для реальных запросов ноль соответствует концу доступной истории
    candidates.collect_known_contacts(db, 0)
    return db.execute("SELECT request_id, submission_id FROM requests ORDER BY request_id").fetchall()


def make_features(db, work, config, tower, cutoff=0, training=False):
    """Все пути используют один и тот же каталог и одно отсечение для четырёх источников."""
    # Сначала исключаем прошлые контакты из поиска Two Tower
    candidates.prepare_blocked_items(db)
    path = work / "tower.parquet"
    print("Two Tower", retrieve(db, *tower, path, torch.device("cpu")), flush=True)
    # Для PMI нужны как опорные объявления, так и недавние объявления из истории покупателя.
    features.prepare_context(db, cutoff)
    candidates.generate(db, cutoff, config, path)
    if cutoff == 0:
        # На настоящих запросах не читаем будущие действия и не фильтруем по целям
        db.execute(
            "CREATE TEMP VIEW targets AS SELECT request_id,NULL::INTEGER[] AS items FROM requests"
        )

    features.build_ranker_features(db, cutoff, training=training)
    db.execute(
        "DROP TABLE ranker_rows; DROP TABLE ranker_item_stats; DROP TABLE ranker_user_stats; DROP TABLE action_bins"
    )
    features.profile_pmi(db)
    db.execute("DROP TABLE action_pairs; DROP TABLE i2i_audience; DROP TABLE market_audience")
    features.personal_and_sessions(db, cutoff)
    features.conversion(db, cutoff)
    features.trends(db, cutoff)

    features.export_vector_inputs(db, work)
    features.export_features(db, work / "features.parquet", FEATURES)


def embed(work, tower):
    vectors(work, work / "v0.npy", *tower)

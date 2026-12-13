"""Общий путь от одного набора запросов до признаков для LightGBM."""

import duckdb
import torch

from . import candidates, features
from .config import FEATURES
from .tower import retrieve
from .vectors import vectors


def connect(data, work):
    # Для каждого среза открываем отдельное соединение. Крупные промежуточные таблицы
    # DuckDB может временно выгружать в каталог этого среза.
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
    # Присваиваем запросам последовательные номера для чтения порциями в ранкере.
    # Исходный идентификатор сохраняем в submission_id для итогового CSV.
    db.execute("""
        CREATE TEMP TABLE requests AS
        SELECT row_number() OVER (ORDER BY r.request_id) AS request_id,
            r.request_id AS submission_id, r.user_id, r.anchor_item_id, r.anchor_view_offset_us,
            c.microcat_id, c.region_id
        FROM input_requests r JOIN catalog c ON c.item_id=r.anchor_item_id
    """)
    # После соединения с каталогом каждому входному запросу должна соответствовать одна строка.
    expected, rows, unique = db.execute("""
        SELECT (SELECT count(*) FROM input_requests),count(*),count(DISTINCT submission_id)
        FROM requests
    """).fetchall()[0]
    if not expected or rows != expected or unique != rows:
        raise ValueError("Duplicated request or missing anchor")
    # Для реальных запросов ноль соответствует концу доступной истории.
    candidates.collect_known_contacts(db, 0)
    return rows


def make_features(db, work, config, tower, cutoff=0, training=False):
    """Все пути используют один и тот же каталог и одно отсечение для четырёх источников."""
    # Сначала исключаем прошлые контакты из поиска Two Tower. Список по каждому запросу
    # передаём через Parquet в DuckDB для объединения с тремя другими источниками.
    candidates.prepare_blocked_items(db)
    path = work / "tower.parquet"
    print("Two Tower", retrieve(db, *tower, path, torch.device("cpu")), flush=True)
    # Для PMI нужны как опорные объявления, так и недавние объявления из истории покупателя.
    features.prepare_context(db, cutoff)
    candidates.generate(db, cutoff, config, path)
    if cutoff == 0:
        # На настоящих запросах не читаем будущие действия и не фильтруем по целям.
        db.execute(
            "CREATE TEMP VIEW targets AS SELECT request_id,NULL::INTEGER[] AS items FROM requests"
        )

    # Разворачиваем списки кандидатов в строки. Освобождаем промежуточные таблицы
    # по мере использования, но сохраняем пары объявлений до расчёта PMI по истории.
    features.build_ranker_features(db, cutoff, training=training)
    db.execute(
        "DROP TABLE ranker_rows; DROP TABLE ranker_item_stats; DROP TABLE ranker_user_stats; DROP TABLE action_bins"
    )
    features.profile_pmi(db)
    db.execute("DROP TABLE action_pairs; DROP TABLE i2i_audience; DROP TABLE market_audience")
    features.personal_and_sessions(db, cutoff)
    features.conversion(db, cutoff)
    features.trends(db, cutoff)

    # Сохраняем отдельно данные для кодирования башнями и таблицу кандидатов в порядке RRF.
    features.export_vector_inputs(db, work)
    features.export_features(db, work / "features.parquet", FEATURES)


def embed(work, tower, day=0):
    # Каждая строка v0.npy относится к той же паре «запрос, кандидат», что и строка Parquet.
    return vectors(work, day, work / "v0.npy", *tower)

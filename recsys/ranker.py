"""Поочередная загрузка целых запросов и стабильное ранжирование."""

import numpy as np

from .config import GROUPS

THREADS = 4


def predict(db, cache, request_count, model, batch_size=2048):
    # Пять векторных сходств хранятся отдельно от табличных признаков
    names = model.feature_name()
    vectors = np.load(cache / "v0.npy", mmap_mode="r")
    vector_names = GROUPS["vectors"]
    cols = ",".join(n for n in names if n not in vector_names)
    db.execute("SET preserve_insertion_order=true")

    # Размер порции задаём в запросах, чтобы все кандидаты одного запроса попали
    # в один вызов модели и участвовали в общем отборе топ-10
    for first in range(1, request_count + 1, batch_size):
        batch = db.execute(
            f"""
            SELECT file_row_number,request_id,item_id,{cols}
            FROM read_parquet(?,file_row_number=true)
            WHERE request_id >= ? AND request_id < ?
            ORDER BY request_id,rrf_rank
        """,
            [str(cache / "features.parquet"), first, first + batch_size],
        ).fetchnumpy()
        ids = batch["request_id"]
        if not len(ids):
            continue
        # Номер строки в Parquet указывает на те же признаки в массиве сходств
        rows = batch["file_row_number"]
        # Собираем столбцы в порядке обучения. Для пропусков сохраняем отдельное значение NaN
        matrix = np.empty((len(ids), len(names)), dtype=np.float32, order="F")
        for j, name in enumerate(names):
            if name in vector_names:
                matrix[:, j] = vectors[rows, vector_names.index(name)]
            else:
                matrix[:, j] = np.ma.asarray(batch.pop(name), dtype=np.float32).filled(np.nan)
        predictions = model.predict(matrix, num_threads=THREADS)

        # По смене ID делим прогнозы порции на группы и выдаём отдельный список для каждой
        bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        for left, right in zip(bounds[:-1], bounds[1:], strict=True):
            # При равных баллах стабильная сортировка сохраняет исходный порядок RRF
            order = np.argsort(-predictions[left:right], kind="stable")[:10]
            yield int(ids[left]), batch["item_id"][left:right][order].tolist()

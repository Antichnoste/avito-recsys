def validate_answer(db, answer, max_bytes=5_000_000):
    # Пустая строка рекомендаций означает пустой список. Сохраняем сам запрос,
    # чтобы отличить его от полностью пропущенной строки CSV.
    db.execute(
        """
        CREATE TEMP TABLE submitted AS
        SELECT request_id, coalesce(string_split(nullif(item_ids, ''), ' ')::INTEGER[], []::INTEGER[]) AS items
        FROM read_csv(?, header=true, columns={'request_id':'VARCHAR','item_ids':'VARCHAR'})
    """,
        [str(answer)],
    )
    # На каждый исходный запрос ждём ровно одну строку и до десяти разных объявлений.
    [rows, unique, matched, empty, short, bad_lists] = db.execute("""
        SELECT count(*), count(DISTINCT s.request_id), count(q.request_id),
            count(*) FILTER (WHERE len(s.items) = 0), count(*) FILTER (WHERE len(s.items) < 10),
            count(*) FILTER (WHERE len(s.items) > 10 OR len(list_distinct(s.items)) != len(s.items))
        FROM submitted s LEFT JOIN requests q ON q.submission_id = s.request_id
    """).fetchone()
    [expected] = db.execute("SELECT count(*) FROM requests").fetchone()
    if rows != expected or unique != expected or matched != expected or bad_lists:
        raise ValueError("Submission rows or candidate lists do not match the task format.")

    # Проверяем каждую позицию по каталогу и истории данного покупателя.
    # Запрещены сама опора, прошлые контакты и объявления вне микрокатегории или региона.
    [invalid] = db.execute("""
        WITH submitted_items AS (
            SELECT request_id, unnest(items) AS item_id FROM submitted
        )
        SELECT count(*) FROM submitted_items s
        JOIN requests q ON q.submission_id = s.request_id
        LEFT JOIN catalog c USING (item_id)
        LEFT JOIN known_contacts k ON k.user_id = q.user_id AND k.item_id = s.item_id
        WHERE c.item_id IS NULL OR s.item_id = q.anchor_item_id OR k.item_id IS NOT NULL
            OR c.microcat_id IS DISTINCT FROM q.microcat_id OR c.region_id IS DISTINCT FROM q.region_id
    """).fetchone()
    if invalid:
        raise ValueError(f"Submission contains {invalid} ineligible recommendations.")
    # Ограничение размера относится к основному CSV. Для расширенного передаём None.
    size = answer.stat().st_size
    if max_bytes and size > max_bytes:
        raise ValueError(f"answer.csv exceeds the Stepik limit of {max_bytes} bytes.")
    return {"requests": rows, "empty_lists": empty, "lists_shorter_than_10": short, "bytes": size}


def check_short_lists(db):
    # Для списков короче десяти ищем в каталоге допустимые объявления, которые можно
    # было добавить после исключения опоры, прошлых контактов и уже выданных позиций.
    return db.execute("""
        WITH short AS (
            SELECT r.*, s.items FROM submitted s JOIN requests r ON r.submission_id=s.request_id
            WHERE len(s.items)<10
        )
        SELECT count(*) FROM short q JOIN catalog c USING(microcat_id,region_id)
        ANTI JOIN known_contacts k ON k.user_id=q.user_id AND k.item_id=c.item_id
        WHERE c.item_id<>q.anchor_item_id AND NOT list_contains(q.items,c.item_id)
    """).fetchone()[0]

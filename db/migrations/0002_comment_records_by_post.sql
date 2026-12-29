CREATE INDEX comment_records_by_post
    ON comment_records (source, group_id, published_at, record_id);

CREATE TABLE comment_records (
    source TEXT NOT NULL CHECK (source <> ''),
    record_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    parent_id TEXT,
    text TEXT NOT NULL,
    published_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ,
    collected_at TIMESTAMPTZ,
    label TEXT,
    PRIMARY KEY (source, record_id)
);

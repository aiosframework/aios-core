CREATE TABLE IF NOT EXISTS aios_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id VARCHAR(128) NOT NULL
        REFERENCES aios_sessions(session_id)
        ON DELETE CASCADE,
    role VARCHAR(32) NOT NULL
        CHECK (
            role IN (
                'system',
                'user',
                'assistant',
                'tool'
            )
        ),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS
    idx_aios_messages_session_id_id
ON aios_messages (
    session_id,
    id DESC
);

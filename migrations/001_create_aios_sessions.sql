CREATE TABLE IF NOT EXISTS aios_sessions (
    session_id VARCHAR(128) PRIMARY KEY,
    profile VARCHAR(50) NOT NULL,
    message_count INTEGER NOT NULL DEFAULT 0
        CHECK (message_count >= 0),
    created_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL
        DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS
    idx_aios_sessions_updated_at
ON aios_sessions (updated_at DESC);

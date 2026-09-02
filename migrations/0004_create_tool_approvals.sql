-- Canonical server-side approval state.
--
-- Tool arguments are intentionally not stored.
-- Only their canonical SHA-256 fingerprint is persisted.

CREATE TABLE IF NOT EXISTS
    aios_tool_approvals (
        approval_id UUID PRIMARY KEY,

        requester_subject VARCHAR(255)
            NOT NULL
            CHECK (
                BTRIM(
                    requester_subject
                ) <> ''
            ),

        tool_name VARCHAR(128)
            NOT NULL
            CHECK (
                BTRIM(tool_name) <> ''
            ),

        arguments_sha256 VARCHAR(64)
            NOT NULL
            CHECK (
                arguments_sha256
                    ~ '^[0-9a-f]{64}$'
            ),

        session_id VARCHAR(128)
            NULL
            CHECK (
                session_id IS NULL
                OR BTRIM(
                    session_id
                ) <> ''
            ),

        status VARCHAR(16)
            NOT NULL
            DEFAULT 'pending'
            CHECK (
                status IN (
                    'pending',
                    'approved',
                    'rejected',
                    'consumed'
                )
            ),

        decided_by_subject VARCHAR(255)
            NULL
            CHECK (
                decided_by_subject
                    IS NULL
                OR BTRIM(
                    decided_by_subject
                ) <> ''
            ),

        created_at TIMESTAMPTZ
            NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        decided_at TIMESTAMPTZ NULL,
        consumed_at TIMESTAMPTZ NULL,

        CHECK (
            (
                status = 'pending'
                AND decided_by_subject
                    IS NULL
                AND decided_at IS NULL
                AND consumed_at IS NULL
            )
            OR
            (
                status IN (
                    'approved',
                    'rejected'
                )
                AND decided_by_subject
                    IS NOT NULL
                AND decided_at IS NOT NULL
                AND consumed_at IS NULL
            )
            OR
            (
                status = 'consumed'
                AND decided_by_subject
                    IS NOT NULL
                AND decided_at IS NOT NULL
                AND consumed_at IS NOT NULL
            )
        )
    );

CREATE INDEX IF NOT EXISTS
    idx_aios_tool_approvals_requester_status
    ON aios_tool_approvals (
        requester_subject,
        status,
        created_at DESC
    );

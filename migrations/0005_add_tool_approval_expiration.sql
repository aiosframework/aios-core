-- Bound persistent tool approvals to a finite
-- server-controlled lifetime.
--
-- Existing approval records fail closed:
-- expires_at is set to their original created_at.

ALTER TABLE aios_tool_approvals
    ADD COLUMN IF NOT EXISTS
        expires_at TIMESTAMPTZ;

UPDATE aios_tool_approvals
SET expires_at = created_at
WHERE expires_at IS NULL;

ALTER TABLE aios_tool_approvals
    ALTER COLUMN expires_at SET NOT NULL;

CREATE INDEX IF NOT EXISTS
    idx_aios_tool_approvals_status_expires_at
    ON aios_tool_approvals (
        status,
        expires_at
    );

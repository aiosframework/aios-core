-- Persist one server-owned execution
-- correlation identifier per approval.
--
-- Existing rows receive unique UUIDs.
-- Client input is never used as execution_id.

ALTER TABLE aios_tool_approvals
    ADD COLUMN IF NOT EXISTS
        execution_id UUID;

UPDATE aios_tool_approvals
SET execution_id = gen_random_uuid()
WHERE execution_id IS NULL;

ALTER TABLE aios_tool_approvals
    ALTER COLUMN execution_id
        SET DEFAULT gen_random_uuid();

ALTER TABLE aios_tool_approvals
    ALTER COLUMN execution_id
        SET NOT NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname =
            'chk_aios_tool_approvals_execution_identity'
    ) THEN
        ALTER TABLE aios_tool_approvals
            ADD CONSTRAINT
                chk_aios_tool_approvals_execution_identity
            CHECK (
                execution_id <> approval_id
            );
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS
    idx_aios_tool_approvals_execution_id
    ON aios_tool_approvals (
        execution_id
    );

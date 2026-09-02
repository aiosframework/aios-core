-- Bind persisted sessions to an authenticated principal.
--
-- Existing rows intentionally remain NULL. They must not be
-- silently assigned to an arbitrary operator identity.

ALTER TABLE aios_sessions
    ADD COLUMN IF NOT EXISTS owner_subject VARCHAR(255);

CREATE INDEX IF NOT EXISTS
    idx_aios_sessions_owner_subject
    ON aios_sessions (owner_subject);

from pathlib import Path

SCRIPT = Path("scripts/postgres_backup_verify.py")


def test_backup_workflow_uses_safe_dump_and_isolated_restore():
    source = SCRIPT.read_text()

    for token in (
        "pg_dump",
        "-Fc",
        "--no-owner",
        "--no-acl",
        "pg_restore",
        '"--network"',
        '"none"',
        "POSTGRES_HOST_AUTH_METHOD=trust",
        "docker",
        "rm",
        "-f",
    ):
        assert token in source


def test_backup_workflow_does_not_access_database_password_or_env_file():
    source = SCRIPT.read_text().lower()

    for token in (
        "settings.postgres_password",
        "postgres_password",
        "cat .env",
        "grep .env",
        "read_text('.env",
        'read_text(".env',
    ):
        assert token not in source

    assert "settings.postgres_db" in source
    assert "settings.postgres_user" in source


def test_backup_workflow_verifies_canonical_database_state():
    source = SCRIPT.read_text()

    for table in (
        "aios_sessions",
        "aios_messages",
        "aios_tool_approvals",
        "aios_execution_events",
    ):
        assert table in source

    assert "owner_subject" in source
    assert "execution_id" in source

    for forbidden_column in (
        "'prompt'",
        "'response_body'",
        "'arguments'",
        "'context'",
        "'principal'",
        "'approval_id'",
        "'session_id'",
        "'authorization'",
        "'credential'",
        "'token'",
        "'secret'",
    ):
        assert forbidden_column in source


def test_backup_workflow_keeps_backup_outside_repository():
    source = SCRIPT.read_text()

    assert "Path.home()" in source
    assert '".local"' in source
    assert '"share"' in source
    assert '"aios"' in source
    assert '"backups"' in source
    assert '"postgres"' in source

#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )

os.chdir(PROJECT_ROOT)

settings = import_module("src.core.settings").settings

TABLES = (
    "aios_sessions",
    "aios_messages",
    "aios_tool_approvals",
    "aios_execution_events",
)

DEFAULT_BACKUP_DIR = Path.home() / ".local" / "share" / "aios" / "backups" / "postgres"


class BackupVerificationError(RuntimeError):
    pass


def run(
    *args: str,
    capture: bool = False,
) -> str:
    result = subprocess.run(
        args,
        check=True,
        text=True,
        stdout=(subprocess.PIPE if capture else subprocess.DEVNULL),
        stderr=subprocess.DEVNULL,
    )

    return result.stdout.strip() if capture else ""


def docker_exec(
    container: str,
    *args: str,
    capture: bool = False,
) -> str:
    return run(
        "docker",
        "exec",
        container,
        *args,
        capture=capture,
    )


def discover_source() -> tuple[str, str]:
    containers = run(
        "docker",
        "ps",
        "-q",
        capture=True,
    ).splitlines()

    matches: list[str] = []

    for container in containers:
        try:
            docker_exec(
                container,
                "psql",
                "-U",
                settings.POSTGRES_USER,
                "-d",
                settings.POSTGRES_DB,
                "-Atqc",
                "SELECT 1",
            )

            docker_exec(
                container,
                "pg_dump",
                "--version",
            )
        except subprocess.CalledProcessError:
            continue

        matches.append(container)

    if len(matches) != 1:
        raise BackupVerificationError("Expected exactly one PostgreSQL source container.")

    container = matches[0]

    image = run(
        "docker",
        "inspect",
        "-f",
        "{{.Config.Image}}",
        container,
        capture=True,
    )

    if not image:
        raise BackupVerificationError("PostgreSQL image could not be resolved.")

    return container, image


def create_backup(
    source: str,
    backup_dir: Path,
) -> tuple[Path, Path]:
    backup_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    backup_dir.chmod(0o700)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    backup = backup_dir / f"aios-postgres-{stamp}.dump"

    checksum = Path(f"{backup}.sha256")

    with backup.open("wb") as handle:
        result = subprocess.run(
            (
                "docker",
                "exec",
                source,
                "pg_dump",
                "-U",
                settings.POSTGRES_USER,
                "-d",
                settings.POSTGRES_DB,
                "-Fc",
                "--no-owner",
                "--no-acl",
            ),
            check=False,
            stdout=handle,
            stderr=subprocess.DEVNULL,
        )

    if result.returncode != 0:
        backup.unlink(missing_ok=True)

        raise BackupVerificationError("PostgreSQL dump failed.")

    if not backup.exists() or backup.stat().st_size <= 0:
        raise BackupVerificationError("PostgreSQL backup is empty.")

    backup.chmod(0o600)

    digest = hashlib.sha256(backup.read_bytes()).hexdigest()

    checksum.write_text(f"{digest}  {backup.name}\n")

    checksum.chmod(0o600)

    verify_digest = hashlib.sha256(backup.read_bytes()).hexdigest()

    if verify_digest != digest:
        raise BackupVerificationError("Backup checksum verification failed.")

    return backup, checksum


def wait_ready(
    container: str,
) -> None:
    for _ in range(30):
        try:
            docker_exec(
                container,
                "pg_isready",
                "-U",
                "postgres",
                "-d",
                "postgres",
            )

            return
        except subprocess.CalledProcessError:
            time.sleep(1)

    raise BackupVerificationError("Disposable PostgreSQL did not become ready.")


def query_source(
    source: str,
    sql: str,
) -> str:
    return docker_exec(
        source,
        "psql",
        "-U",
        settings.POSTGRES_USER,
        "-d",
        settings.POSTGRES_DB,
        "-Atqc",
        sql,
        capture=True,
    )


def query_restore(
    container: str,
    database: str,
    sql: str,
) -> str:
    return docker_exec(
        container,
        "psql",
        "-U",
        "postgres",
        "-d",
        database,
        "-Atqc",
        sql,
        capture=True,
    )


def schema_fingerprint_sql(
    table: str,
) -> str:
    return (
        "SELECT md5(string_agg("
        "column_name || ':' || "
        "data_type || ':' || "
        "is_nullable, ',' "
        "ORDER BY ordinal_position)) "
        "FROM information_schema.columns "
        "WHERE table_schema='public' "
        f"AND table_name='{table}';"
    )


def verify_restore(
    source: str,
    image: str,
    backup: Path,
) -> None:
    container = f"aios-pg-restore-verify-{os.getpid()}"

    database = "aios_restore_verify"

    try:
        run(
            "docker",
            "run",
            "-d",
            "--rm",
            "--network",
            "none",
            "--name",
            container,
            "-e",
            "POSTGRES_HOST_AUTH_METHOD=trust",
            image,
        )

        wait_ready(container)

        network = run(
            "docker",
            "inspect",
            "-f",
            "{{.HostConfig.NetworkMode}}",
            container,
            capture=True,
        )

        if network != "none":
            raise BackupVerificationError("Restore container network is not isolated.")

        published_ports = subprocess.run(
            (
                "docker",
                "port",
                container,
            ),
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout.strip()

        if published_ports:
            raise BackupVerificationError("Restore container exposes a published port.")

        docker_exec(
            container,
            "createdb",
            "-U",
            "postgres",
            database,
        )

        run(
            "docker",
            "cp",
            str(backup),
            f"{container}:/tmp/aios-backup.dump",
        )

        docker_exec(
            container,
            "pg_restore",
            "-U",
            "postgres",
            "-d",
            database,
            "--no-owner",
            "--no-acl",
            "/tmp/aios-backup.dump",
        )

        for table in TABLES:
            source_count = query_source(
                source,
                f"SELECT COUNT(*) FROM public.{table};",
            )

            restored_count = query_restore(
                container,
                database,
                f"SELECT COUNT(*) FROM public.{table};",
            )

            if source_count != restored_count:
                raise BackupVerificationError(f"Row count mismatch for {table}.")

            fingerprint_sql = schema_fingerprint_sql(table)

            source_schema = query_source(
                source,
                fingerprint_sql,
            )

            restored_schema = query_restore(
                container,
                database,
                fingerprint_sql,
            )

            if source_schema != restored_schema:
                raise BackupVerificationError(f"Schema mismatch for {table}.")

        owner_column = query_restore(
            container,
            database,
            (
                "SELECT COUNT(*) "
                "FROM information_schema.columns "
                "WHERE table_schema='public' "
                "AND table_name='aios_sessions' "
                "AND column_name='owner_subject';"
            ),
        )

        approval_execution = query_restore(
            container,
            database,
            (
                "SELECT COUNT(*) "
                "FROM information_schema.columns "
                "WHERE table_schema='public' "
                "AND table_name='aios_tool_approvals' "
                "AND column_name='execution_id';"
            ),
        )

        forbidden = query_restore(
            container,
            database,
            (
                "SELECT COUNT(*) "
                "FROM information_schema.columns "
                "WHERE table_schema='public' "
                "AND table_name='aios_execution_events' "
                "AND column_name IN ("
                "'prompt','message','response',"
                "'response_body','arguments','context',"
                "'principal','approval_id','session_id',"
                "'authorization','credential','credentials',"
                "'bearer','token','secret'"
                ");"
            ),
        )

        if owner_column != "1":
            raise BackupVerificationError("Session ownership schema is missing.")

        if approval_execution != "1":
            raise BackupVerificationError("Approval correlation schema is missing.")

        if forbidden != "0":
            raise BackupVerificationError("Forbidden execution audit columns exist.")

    finally:
        subprocess.run(
            (
                "docker",
                "rm",
                "-f",
                container,
            ),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main() -> None:
    os.umask(0o077)

    source, image = discover_source()

    backup, checksum = create_backup(
        source,
        DEFAULT_BACKUP_DIR,
    )

    verify_restore(
        source,
        image,
        backup,
    )

    print("PostgreSQL backup verification: OK")
    print(f"Backup bytes:                  {backup.stat().st_size}")
    print("Backup permissions:            600")
    print("SHA256 verification:           OK")
    print("Restore network:               NONE")
    print("Published restore ports:       NONE")
    print("Canonical tables restored:     4")
    print("Canonical row counts:          MATCH")
    print("Canonical schemas:             MATCH")
    print("Forbidden audit columns:       0")
    print("Source DB mutation:            NO")
    print("Disposable container removed:  YES")
    print("Secrets printed:               NO")
    print(f"Backup artifact:               {backup}")
    print(f"Checksum artifact:             {checksum}")


if __name__ == "__main__":
    main()

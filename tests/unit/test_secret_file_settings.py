from __future__ import annotations

import pytest

from coalai.config import Settings


def test_settings_load_database_and_redis_urls_from_secret_files(tmp_path) -> None:
    database_file = tmp_path / "database_url"
    redis_file = tmp_path / "redis_url"
    database_file.write_text("postgresql+asyncpg://svc:secret@db/coalai\n", encoding="utf-8")
    redis_file.write_text("rediss://svc:secret@redis:6379/0\n", encoding="utf-8")

    configured = Settings(
        _env_file=None,
        database_url_file=str(database_file),
        redis_url_file=str(redis_file),
    )

    assert configured.database_url == "postgresql+asyncpg://svc:secret@db/coalai"
    assert configured.redis_url == "rediss://svc:secret@redis:6379/0"


def test_settings_reject_empty_secret_file(tmp_path) -> None:
    empty = tmp_path / "empty"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="is empty"):
        Settings(_env_file=None, database_url_file=str(empty))

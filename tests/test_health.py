import json
import logging

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.core.config import Settings, get_settings
from app.core.logging import JsonFormatter
from app.main import create_app, get_db_health_checker


def test_health_returns_ok_when_db_reachable() -> None:
    app = create_app()
    app.dependency_overrides[get_db_health_checker] = lambda: (lambda: True)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_returns_503_when_db_unreachable() -> None:
    app = create_app()
    app.dependency_overrides[get_db_health_checker] = lambda: (lambda: False)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "database": "unreachable"}


def test_settings_load_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg2://u:p@localhost:5432/testdb")
    monkeypatch.setenv("SECRET_KEY", "test-only-secret-key")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = get_settings()

    assert settings.DATABASE_URL == "postgresql+psycopg2://u:p@localhost:5432/testdb"
    assert settings.SECRET_KEY == "test-only-secret-key"
    assert settings.ENVIRONMENT == "test"
    assert settings.LOG_LEVEL == "DEBUG"
    get_settings.cache_clear()


def test_settings_require_database_url_and_secret_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SECRET_KEY", raising=False)

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)

    missing_fields = {err["loc"][0] for err in exc_info.value.errors()}
    assert {"DATABASE_URL", "SECRET_KEY"}.issubset(missing_fields)


def test_json_formatter_outputs_structured_json() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Request finished",
        args=(),
        exc_info=None,
    )
    record.method = "GET"
    record.path = "/health"
    record.status_code = 200

    parsed = json.loads(formatter.format(record))

    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "app.test"
    assert parsed["message"] == "Request finished"
    assert parsed["method"] == "GET"
    assert parsed["path"] == "/health"
    assert parsed["status_code"] == 200
    assert "timestamp" in parsed

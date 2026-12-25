from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import create_access_token, hash_password
from app.ml.train import train_model
from app.models import Service, TimeSlot, User, UserRole
from app.services.events import event_bus, format_sse
from scripts.seed_data import seed_database


def _auth_header(user: User) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user.id, user.role.value)}"}


def test_realtime_events_published_without_pii(
    client: TestClient, db_session: Session
) -> None:
    owner = User(
        email="owner@rt.test",
        password_hash=hash_password("ownerpass123"),
        role=UserRole.owner,
    )
    customer = User(
        email="private-customer@rt.test",
        password_hash=hash_password("custpass123"),
        role=UserRole.customer,
    )
    service = Service(name="Trim", duration_minutes=30, price="30.00", active=True)
    db_session.add_all([owner, customer, service])
    db_session.flush()
    slot = TimeSlot(
        service_id=service.id,
        starts_at=datetime.now(timezone.utc) + timedelta(days=2),
        capacity=2,
    )
    db_session.add(slot)
    db_session.commit()

    booked = client.post(
        "/bookings", json={"slot_id": slot.id}, headers=_auth_header(customer)
    )
    assert booked.status_code == 201
    booking_id = booked.json()["id"]

    cancelled = client.post(
        f"/bookings/{booking_id}/cancel", headers=_auth_header(customer)
    )
    assert cancelled.status_code == 200

    recent = client.get("/events/recent")
    assert recent.status_code == 200
    body = recent.json()
    event_types = [e["type"] for e in body["events"]]
    assert "booking.created" in event_types
    assert "booking.cancelled" in event_types
    # Ensure customer email (PII) is never leaked on the public event stream.
    assert "private-customer@rt.test" not in recent.text


def test_format_sse_wire_format() -> None:
    evt = event_bus.publish_sync("slot.updated", {"slot_id": 7, "remaining_capacity": 1})
    formatted = format_sse(evt)
    assert formatted.startswith("event: slot.updated\ndata: ")
    assert formatted.endswith("\n\n")


def test_what_if_risk_simulator_endpoint(
    client: TestClient,
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "sim_model.joblib"
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    get_settings.cache_clear()

    seed_database(
        db_session,
        owner_email="simowner@rt.test",
        owner_password="sim-owner-password-123",
    )
    owner = db_session.query(User).filter_by(email="simowner@rt.test").one()
    customer = db_session.query(User).filter_by(role=UserRole.customer).first()
    assert customer is not None

    payload_low = {
        "service_type": "Coloring",
        "day_of_week": 2,
        "hour": 14,
        "lead_time_days": 1,
        "past_no_show_count": 0,
    }
    payload_high = {
        "service_type": "Consultation",
        "day_of_week": 4,
        "hour": 17,
        "lead_time_days": 20,
        "past_no_show_count": 4,
    }

    # Customer cannot access owner simulator; untrained returns 503.
    assert (
        client.post(
            "/owner/ml/simulate", json=payload_low, headers=_auth_header(customer)
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/owner/ml/simulate", json=payload_low, headers=_auth_header(owner)
        ).status_code
        == 503
    )

    train_model(db_session, model_path=model_path)

    low_resp = client.post(
        "/owner/ml/simulate", json=payload_low, headers=_auth_header(owner)
    )
    high_resp = client.post(
        "/owner/ml/simulate", json=payload_high, headers=_auth_header(owner)
    )
    assert low_resp.status_code == 200
    assert high_resp.status_code == 200
    assert (
        high_resp.json()["no_show_probability"]
        > low_resp.json()["no_show_probability"]
    )
    assert high_resp.json()["recommendation"]
    assert len(high_resp.json()["top_factors"]) > 0
    get_settings.cache_clear()

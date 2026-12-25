from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import create_access_token, hash_password
from app.models import Booking, BookingStatus, Service, TimeSlot, User, UserRole
from scripts.seed_data import seed_database


def _auth_header(user: User) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user.id, user.role.value)}"}


def _setup_owner_and_customer(db: Session) -> tuple[User, User, Service]:
    owner = User(
        email="owner@adv.test",
        password_hash=hash_password("ownerpass123"),
        role=UserRole.owner,
    )
    customer = User(
        email="cust@adv.test",
        password_hash=hash_password("custpass123"),
        role=UserRole.customer,
    )
    service = Service(
        name="Facial", duration_minutes=60, price="80.00", active=True
    )
    db.add_all([owner, customer, service])
    db.commit()
    return owner, customer, service


def test_security_headers_request_id_and_health_details(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    get_settings.cache_clear()

    resp = client.get("/health/details", headers={"X-Request-ID": "req-abc-123"})
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-abc-123"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    body = resp.json()
    assert body["database"] == "ok"
    assert body["ml_model"] == "not_trained"
    get_settings.cache_clear()


def test_owner_service_and_slot_management(
    client: TestClient, db_session: Session
) -> None:
    owner, customer, service = _setup_owner_and_customer(db_session)
    starts = datetime.now(timezone.utc) + timedelta(days=2)
    slot = TimeSlot(service_id=service.id, starts_at=starts, capacity=2)
    db_session.add(slot)
    db_session.flush()
    db_session.add(
        Booking(
            user_id=customer.id,
            service_id=service.id,
            slot_id=slot.id,
            status=BookingStatus.booked,
        )
    )
    db_session.commit()

    # Toggle service inactive and verify /owner/services still lists it.
    patched_svc = client.patch(
        f"/owner/services/{service.id}",
        json={"active": False, "price": "85.00"},
        headers=_auth_header(owner),
    )
    assert patched_svc.status_code == 200
    assert patched_svc.json()["active"] is False
    assert patched_svc.json()["price"] == "85.00"
    assert len(client.get("/owner/services", headers=_auth_header(owner)).json()) == 1
    assert client.get("/services").json() == []

    # Cannot lower capacity below active bookings (1).
    bad_cap = client.patch(
        f"/owner/slots/{slot.id}",
        json={"capacity": 0},
        headers=_auth_header(owner),
    )
    assert bad_cap.status_code == 422

    # Add a second booking so lowering to 1 returns 409.
    c2 = User(
        email="c2@adv.test", password_hash=hash_password("pass1234"), role=UserRole.customer
    )
    db_session.add(c2)
    db_session.flush()
    db_session.add(
        Booking(
            user_id=c2.id,
            service_id=service.id,
            slot_id=slot.id,
            status=BookingStatus.booked,
        )
    )
    db_session.commit()

    conflict_cap = client.patch(
        f"/owner/slots/{slot.id}",
        json={"capacity": 1},
        headers=_auth_header(owner),
    )
    assert conflict_cap.status_code == 409

    blocked = client.patch(
        f"/owner/slots/{slot.id}",
        json={"is_blocked": True, "capacity": 3},
        headers=_auth_header(owner),
    )
    assert blocked.status_code == 200
    assert blocked.json()["is_blocked"] is True
    assert blocked.json()["remaining_capacity"] == 0

    owner_slots = client.get("/owner/slots", headers=_auth_header(owner))
    assert owner_slots.status_code == 200
    assert owner_slots.json()[0]["booked_count"] == 2
    assert owner_slots.json()[0]["service_name"] == "Facial"


def test_enriched_bookings_and_csv_export_sanitization(
    client: TestClient, db_session: Session
) -> None:
    owner, _, service = _setup_owner_and_customer(db_session)
    # Create a user whose email starts with '=' to test CSV formula-injection guard.
    formula_user = User(
        email="=sum(1,1)@adv.test",
        password_hash=hash_password("pass1234"),
        role=UserRole.customer,
    )
    slot = TimeSlot(
        service_id=service.id,
        starts_at=datetime.now(timezone.utc) + timedelta(days=3),
        capacity=2,
    )
    db_session.add_all([formula_user, slot])
    db_session.flush()
    db_session.add(
        Booking(
            user_id=formula_user.id,
            service_id=service.id,
            slot_id=slot.id,
            status=BookingStatus.booked,
        )
    )
    db_session.commit()

    mine = client.get("/bookings/me", headers=_auth_header(formula_user))
    assert mine.status_code == 200
    assert mine.json()[0]["service_name"] == "Facial"
    assert mine.json()[0]["service_price"] == "80.00"
    assert mine.json()[0]["slot_starts_at"] is not None

    csv_resp = client.get("/owner/bookings/export.csv", headers=_auth_header(owner))
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "'=sum(1,1)@adv.test" in csv_resp.text


def test_analytics_ml_retrain_metrics_and_explainable_risk(
    client: TestClient,
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "adv_model.joblib"
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    get_settings.cache_clear()

    seed_database(
        db_session,
        owner_email="boss@adv.test",
        owner_password="boss-password-123",
    )
    owner = db_session.query(User).filter_by(email="boss@adv.test").one()
    customer = db_session.query(User).filter_by(role=UserRole.customer).first()
    future_slot = (
        db_session.query(TimeSlot)
        .filter(TimeSlot.starts_at > datetime.now(timezone.utc))
        .first()
    )
    assert customer is not None and future_slot is not None

    upcoming = Booking(
        user_id=customer.id,
        service_id=future_slot.service_id,
        slot_id=future_slot.id,
        status=BookingStatus.booked,
    )
    db_session.add(upcoming)
    db_session.commit()

    # Before retraining, metrics return 503.
    assert (
        client.get("/owner/ml/metrics", headers=_auth_header(owner)).status_code == 503
    )

    retrain = client.post("/owner/ml/retrain", headers=_auth_header(owner))
    assert retrain.status_code == 200
    r_body = retrain.json()
    assert r_body["sample_count"] == 300
    assert r_body["metrics"]["roc_auc"] > 0.60
    assert len(r_body["coefficients"]) > 0

    metrics = client.get("/owner/ml/metrics", headers=_auth_header(owner))
    assert metrics.status_code == 200
    assert metrics.json()["sample_count"] == 300

    risk = client.get(
        f"/owner/bookings/{upcoming.id}/risk", headers=_auth_header(owner)
    )
    assert risk.status_code == 200
    assert len(risk.json()["top_factors"]) > 0

    analytics = client.get("/owner/analytics", headers=_auth_header(owner))
    assert analytics.status_code == 200
    a_body = analytics.json()
    assert a_body["model_ready"] is True
    assert a_body["kpis"]["total_bookings"] == 301
    assert len(a_body["by_day"]) == 7
    assert len(a_body["by_service"]) >= 3
    assert len(a_body["at_risk_upcoming"]) == 1

    get_settings.cache_clear()

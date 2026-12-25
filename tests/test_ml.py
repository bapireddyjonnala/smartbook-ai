from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import create_access_token, hash_password
from app.ml.features import FEATURE_COLUMNS, build_training_dataset
from app.ml.train import train_model
from app.models import Booking, BookingStatus, Service, TimeSlot, User, UserRole


def _auth_header(user: User) -> dict[str, str]:
    token = create_access_token(subject=user.id, role=user.role.value)
    return {"Authorization": f"Bearer {token}"}


def _seed_ml_fixtures(db: Session) -> tuple[User, User, User, list[Booking]]:
    owner = User(
        email="owner@ml.test",
        password_hash=hash_password("ownerpass123"),
        role=UserRole.owner,
    )
    reliable = User(
        email="reliable@ml.test",
        password_hash=hash_password("custpass123"),
        role=UserRole.customer,
    )
    flaky = User(
        email="flaky@ml.test",
        password_hash=hash_password("custpass123"),
        role=UserRole.customer,
    )
    svc_short = Service(
        name="Quick Trim", duration_minutes=20, price="25.00", active=True
    )
    svc_long = Service(
        name="Full Treatment", duration_minutes=60, price="95.00", active=True
    )
    db.add_all([owner, reliable, flaky, svc_short, svc_long])
    db.flush()

    base_time = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    bookings: list[Booking] = []

    for i in range(15):
        # Reliable customer always completes with short lead time.
        slot_r = TimeSlot(
            service_id=svc_long.id,
            starts_at=base_time + timedelta(days=i * 2),
            capacity=2,
        )
        # Flaky customer frequently misses appointments with long lead time.
        slot_f = TimeSlot(
            service_id=svc_short.id,
            starts_at=base_time + timedelta(days=i * 2, hours=9),
            capacity=2,
        )
        db.add_all([slot_r, slot_f])
        db.flush()

        b_r = Booking(
            user_id=reliable.id,
            service_id=svc_long.id,
            slot_id=slot_r.id,
            status=BookingStatus.completed,
            created_at=slot_r.starts_at - timedelta(days=1),
        )
        b_f = Booking(
            user_id=flaky.id,
            service_id=svc_short.id,
            slot_id=slot_f.id,
            status=BookingStatus.no_show if i % 5 != 0 else BookingStatus.completed,
            created_at=slot_f.starts_at - timedelta(days=14),
        )
        db.add_all([b_r, b_f])
        bookings.extend([b_r, b_f])

    db.commit()
    return owner, reliable, flaky, bookings


def test_build_training_dataset_is_leakage_free(db_session: Session) -> None:
    _, _, flaky, _ = _seed_ml_fixtures(db_session)
    X, y = build_training_dataset(db_session)

    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == 30
    assert set(y.unique()) == {0, 1}

    # Flaky customer's rows appear chronologically; past_no_show_count must be monotonic
    # and start at 0 before any prior no-show has occurred.
    flaky_rows = X[X["service_type"] == "Quick Trim"]
    assert flaky_rows.iloc[0]["past_no_show_count"] == 0
    assert flaky_rows["past_no_show_count"].is_monotonic_increasing
    assert flaky_rows.iloc[-1]["past_no_show_count"] > 0
    assert flaky.id is not None


def test_train_model_validates_minimum_samples_and_classes(
    db_session: Session, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="at least"):
        train_model(db_session, model_path=tmp_path / "m.joblib")

    owner = User(
        email="o@x.test", password_hash=hash_password("pass1234"), role=UserRole.owner
    )
    svc = Service(name="S", duration_minutes=30, price="10.00")
    db_session.add_all([owner, svc])
    db_session.flush()
    for i in range(10):
        slot = TimeSlot(
            service_id=svc.id,
            starts_at=datetime(2026, 9, 1 + i, 10, 0, tzinfo=timezone.utc),
            capacity=1,
        )
        db_session.add(slot)
        db_session.flush()
        db_session.add(
            Booking(
                user_id=owner.id,
                service_id=svc.id,
                slot_id=slot.id,
                status=BookingStatus.completed,
            )
        )
    db_session.commit()

    with pytest.raises(ValueError, match="both"):
        train_model(db_session, model_path=tmp_path / "m.joblib")


def test_risk_endpoint_returns_503_when_untrained_and_enforces_rbac(
    client: TestClient,
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_model = tmp_path / "does_not_exist.joblib"
    monkeypatch.setenv("MODEL_PATH", str(missing_model))
    get_settings.cache_clear()

    owner, reliable, _, bookings = _seed_ml_fixtures(db_session)
    booking_id = bookings[0].id

    assert client.get(f"/owner/bookings/{booking_id}/risk").status_code == 401
    assert (
        client.get(
            f"/owner/bookings/{booking_id}/risk",
            headers=_auth_header(reliable),
        ).status_code
        == 403
    )

    resp = client.get(
        f"/owner/bookings/{booking_id}/risk", headers=_auth_header(owner)
    )
    assert resp.status_code == 503
    assert "not been trained" in resp.json()["detail"].lower()

    assert (
        client.get(
            "/owner/bookings/99999/risk", headers=_auth_header(owner)
        ).status_code
        == 404
    )
    get_settings.cache_clear()


def test_train_and_predict_risk_end_to_end(
    client: TestClient,
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "no_show_model.joblib"
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    get_settings.cache_clear()

    owner, reliable, flaky, _ = _seed_ml_fixtures(db_session)
    summary = train_model(db_session, model_path=model_path)
    assert model_path.is_file()
    assert summary["sample_count"] == 30

    svc_short = db_session.query(Service).filter_by(name="Quick Trim").one()
    svc_long = db_session.query(Service).filter_by(name="Full Treatment").one()
    future_r = TimeSlot(
        service_id=svc_long.id,
        starts_at=datetime(2027, 2, 1, 10, 0, tzinfo=timezone.utc),
        capacity=1,
    )
    future_f = TimeSlot(
        service_id=svc_short.id,
        starts_at=datetime(2027, 2, 1, 18, 0, tzinfo=timezone.utc),
        capacity=1,
    )
    db_session.add_all([future_r, future_f])
    db_session.flush()

    b_reliable = Booking(
        user_id=reliable.id,
        service_id=svc_long.id,
        slot_id=future_r.id,
        status=BookingStatus.booked,
        created_at=future_r.starts_at - timedelta(days=1),
    )
    b_flaky = Booking(
        user_id=flaky.id,
        service_id=svc_short.id,
        slot_id=future_f.id,
        status=BookingStatus.booked,
        created_at=future_f.starts_at - timedelta(days=14),
    )
    db_session.add_all([b_reliable, b_flaky])
    db_session.commit()

    r_resp = client.get(
        f"/owner/bookings/{b_reliable.id}/risk", headers=_auth_header(owner)
    )
    f_resp = client.get(
        f"/owner/bookings/{b_flaky.id}/risk", headers=_auth_header(owner)
    )

    assert r_resp.status_code == 200
    assert f_resp.status_code == 200
    r_body = r_resp.json()
    f_body = f_resp.json()

    assert 0.0 <= r_body["no_show_probability"] <= 1.0
    assert 0.0 <= f_body["no_show_probability"] <= 1.0
    assert r_body["risk_level"] in {"low", "medium", "high"}
    assert f_body["no_show_probability"] > r_body["no_show_probability"]
    assert f_body["features"]["past_no_show_count"] > 0
    assert r_body["features"]["past_no_show_count"] == 0
    get_settings.cache_clear()


def test_predict_handles_unseen_service_type(
    client: TestClient,
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "unseen_svc_model.joblib"
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    get_settings.cache_clear()

    owner, reliable, _, _ = _seed_ml_fixtures(db_session)
    train_model(db_session, model_path=model_path)

    brand_new_svc = Service(
        name="Acupuncture", duration_minutes=45, price="75.00", active=True
    )
    db_session.add(brand_new_svc)
    db_session.flush()

    slot = TimeSlot(
        service_id=brand_new_svc.id,
        starts_at=datetime(2027, 3, 1, 11, 0, tzinfo=timezone.utc),
        capacity=1,
    )
    db_session.add(slot)
    db_session.flush()

    booking = Booking(
        user_id=reliable.id,
        service_id=brand_new_svc.id,
        slot_id=slot.id,
        status=BookingStatus.booked,
        created_at=slot.starts_at - timedelta(days=3),
    )
    db_session.add(booking)
    db_session.commit()

    resp = client.get(
        f"/owner/bookings/{booking.id}/risk", headers=_auth_header(owner)
    )
    assert resp.status_code == 200
    assert 0.0 <= resp.json()["no_show_probability"] <= 1.0
    assert resp.json()["features"]["service_type"] == "Acupuncture"
    get_settings.cache_clear()


def test_predict_reloads_model_when_file_mtime_changes(
    db_session: Session, tmp_path: Path
) -> None:
    import os
    import time

    from app.ml.predict import predict_no_show_risk

    model_path = tmp_path / "reload_model.joblib"
    _, reliable, _, _ = _seed_ml_fixtures(db_session)
    booking = db_session.query(Booking).filter_by(user_id=reliable.id).first()
    assert booking is not None

    train_model(db_session, model_path=model_path)
    first = predict_no_show_risk(db_session, booking, model_path=model_path)

    time.sleep(0.05)
    train_model(db_session, model_path=model_path)
    # Force distinct mtime on fast filesystems with coarse timestamp resolution.
    bumped_mtime = model_path.stat().st_mtime + 2.0
    os.utime(model_path, (bumped_mtime, bumped_mtime))

    second = predict_no_show_risk(db_session, booking, model_path=model_path)
    assert first["model_trained_at"] != second["model_trained_at"]

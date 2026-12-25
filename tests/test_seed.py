from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ml.train import train_model
from app.models import Booking, BookingStatus, Service, TimeSlot, User, UserRole
from scripts.seed_data import seed_database


def test_seed_database_creates_realistic_data_and_is_idempotent(
    db_session: Session, tmp_path: Path
) -> None:
    first = seed_database(
        db_session,
        owner_email="owner@salon.test",
        owner_password="test-owner-password-123",
    )
    assert first["owner_created"] is True
    assert first["services_created"] == 22
    assert first["bookings_created"] == 300
    assert 0.10 <= first["no_show_rate"] <= 0.45

    owner_count = db_session.scalar(
        select(func.count(User.id)).where(User.role == UserRole.owner)
    )
    service_count = db_session.scalar(select(func.count(Service.id)))
    booking_count = db_session.scalar(select(func.count(Booking.id)))
    assert owner_count == 1
    assert service_count == 22
    assert booking_count == 300

    # Verify no slot exceeds its capacity.
    overbooked = db_session.execute(
        select(TimeSlot.id, TimeSlot.capacity, func.count(Booking.id))
        .join(Booking, Booking.slot_id == TimeSlot.id)
        .where(Booking.status != BookingStatus.cancelled)
        .group_by(TimeSlot.id, TimeSlot.capacity)
        .having(func.count(Booking.id) > TimeSlot.capacity)
    ).all()
    assert overbooked == []

    # Verify idempotency when re-run.
    second = seed_database(
        db_session,
        owner_email="owner@salon.test",
        owner_password="test-owner-password-123",
    )
    assert second["owner_created"] is False
    assert second["services_created"] == 0
    assert second["customers_created"] == 0
    assert second["slots_created"] == 0
    assert second["bookings_created"] == 0

    # Verify the ML pipeline trains cleanly on the seeded dataset.
    model_path = tmp_path / "seeded_model.joblib"
    metrics = train_model(db_session, model_path=model_path)
    assert model_path.is_file()
    assert metrics["sample_count"] == 300
    assert metrics["metrics"]["roc_auc"] is not None
    assert metrics["metrics"]["roc_auc"] > 0.60

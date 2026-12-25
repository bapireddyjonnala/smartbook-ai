from datetime import datetime, timedelta, timezone
from decimal import Decimal
import importlib.util
from pathlib import Path

from sqlalchemy import create_engine, event, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
import pytest

from app.db.base import Base
from app.models import Booking, BookingStatus, Service, TimeSlot, User, UserRole


def _make_sqlite_engine(url: str = "sqlite:///:memory:"):
    engine = create_engine(url)

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def test_metadata_registers_all_expected_tables() -> None:
    expected = {"users", "services", "time_slots", "bookings"}
    assert expected.issubset(Base.metadata.tables.keys())


def test_models_crud_and_relationships() -> None:
    engine = _make_sqlite_engine()
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        user = User(
            email="alice@example.com",
            password_hash="hashed-password",
            role=UserRole.customer,
        )
        service = Service(
            name="Haircut",
            duration_minutes=45,
            price=Decimal("35.00"),
            active=True,
        )
        session.add_all([user, service])
        session.flush()

        slot = TimeSlot(
            service_id=service.id,
            starts_at=datetime.now(timezone.utc) + timedelta(days=2),
            capacity=2,
            is_blocked=False,
        )
        session.add(slot)
        session.flush()

        booking = Booking(
            user_id=user.id,
            service_id=service.id,
            slot_id=slot.id,
            status=BookingStatus.booked,
        )
        session.add(booking)
        session.commit()

        session.refresh(booking)
        assert booking.user.email == "alice@example.com"
        assert booking.service.name == "Haircut"
        assert booking.slot.capacity == 2
        assert booking.cancelled_at is None
        assert booking.created_at is not None


def test_user_email_unique_constraint() -> None:
    engine = _make_sqlite_engine()
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        session.add(User(email="dup@example.com", password_hash="h1"))
        session.commit()

        session.add(User(email="dup@example.com", password_hash="h2"))
        with pytest.raises(IntegrityError):
            session.commit()


def test_service_and_slot_check_constraints() -> None:
    engine = _make_sqlite_engine()
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        bad_duration = Service(
            name="Invalid Duration",
            duration_minutes=0,
            price=Decimal("20.00"),
        )
        session.add(bad_duration)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        bad_price = Service(
            name="Invalid Price",
            duration_minutes=30,
            price=Decimal("-5.00"),
        )
        session.add(bad_price)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        valid_service = Service(
            name="Consultation",
            duration_minutes=30,
            price=Decimal("50.00"),
        )
        session.add(valid_service)
        session.flush()

        bad_capacity = TimeSlot(
            service_id=valid_service.id,
            starts_at=datetime.now(timezone.utc) + timedelta(days=1),
            capacity=0,
        )
        session.add(bad_capacity)
        with pytest.raises(IntegrityError):
            session.commit()


def test_slot_unique_service_and_start_time() -> None:
    engine = _make_sqlite_engine()
    Base.metadata.create_all(engine)
    starts_at = datetime(2027, 1, 10, 10, 0, tzinfo=timezone.utc)

    with Session(engine) as session:
        service = Service(name="Checkup", duration_minutes=30, price=Decimal("60.00"))
        session.add(service)
        session.flush()

        session.add(TimeSlot(service_id=service.id, starts_at=starts_at, capacity=1))
        session.commit()

        session.add(TimeSlot(service_id=service.id, starts_at=starts_at, capacity=2))
        with pytest.raises(IntegrityError):
            session.commit()


def test_alembic_initial_migration_upgrade_and_downgrade(tmp_path: Path) -> None:
    if importlib.util.find_spec("alembic") is None:
        pytest.skip("alembic is not installed in the current environment")

    from alembic import command
    from alembic.config import Config

    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    project_root = Path(__file__).resolve().parent.parent
    alembic_cfg = Config(str(project_root / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    alembic_cfg.set_main_option("script_location", str(project_root / "migrations"))

    command.upgrade(alembic_cfg, "head")
    engine = create_engine(db_url)
    tables_after_upgrade = set(inspect(engine).get_table_names())
    assert {"users", "services", "time_slots", "bookings", "alembic_version"}.issubset(
        tables_after_upgrade
    )

    command.downgrade(alembic_cfg, "base")
    tables_after_downgrade = set(inspect(engine).get_table_names())
    assert not {"users", "services", "time_slots", "bookings"}.intersection(
        tables_after_downgrade
    )
    engine.dispose()

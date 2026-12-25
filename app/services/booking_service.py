from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, joinedload

from app.models.booking import Booking, BookingStatus
from app.models.service import Service
from app.models.time_slot import TimeSlot
from app.services import notification_service
from app.services.events import event_bus

CANCELLATION_CUTOFF = timedelta(hours=2)


class BookingError(Exception):
    """Base domain error for booking operations."""


class SlotNotFoundError(BookingError):
    pass


class BookingNotFoundError(BookingError):
    pass


class SlotUnavailableError(BookingError):
    pass


class SlotFullError(BookingError):
    pass


class DuplicateBookingError(BookingError):
    pass


class CancellationForbiddenError(BookingError):
    pass


class CancellationWindowError(BookingError):
    pass


class InvalidStatusTransitionError(BookingError):
    pass


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _acquire_slot_lock(db: Session, slot_id: int) -> TimeSlot | None:
    """Lock the target TimeSlot row within the current transaction."""
    dialect = db.get_bind().dialect.name

    if dialect == "sqlite":
        # End any prior read snapshot (e.g. auth user lookup) so BEGIN IMMEDIATE
        # waits cleanly on busy_timeout instead of failing to upgrade a snapshot.
        if db.in_transaction():
            db.rollback()
        db.execute(text("BEGIN IMMEDIATE"))
        return db.scalar(select(TimeSlot).where(TimeSlot.id == slot_id))

    return db.scalar(
        select(TimeSlot).where(TimeSlot.id == slot_id).with_for_update()
    )


def create_booking(
    db: Session,
    *,
    user_id: int,
    slot_id: int,
    now: datetime | None = None,
) -> Booking:
    """Create a booking for a slot without exceeding capacity.

    Uses a DB transaction and row locking (SELECT ... FOR UPDATE on PostgreSQL;
    BEGIN IMMEDIATE write lock on SQLite).
    """
    current_time = _as_utc(now or datetime.now(timezone.utc))

    try:
        slot = _acquire_slot_lock(db, slot_id)
        if slot is None:
            raise SlotNotFoundError("Time slot not found.")

        service = db.get(Service, slot.service_id)
        if service is None or not service.active:
            raise SlotUnavailableError("Service is not available for booking.")

        if slot.is_blocked:
            raise SlotUnavailableError("Time slot is blocked.")

        if _as_utc(slot.starts_at) <= current_time:
            raise SlotUnavailableError("Cannot book a slot in the past.")

        existing_user_booking = db.scalar(
            select(Booking.id).where(
                Booking.slot_id == slot.id,
                Booking.user_id == user_id,
                Booking.status == BookingStatus.booked,
            )
        )
        if existing_user_booking is not None:
            raise DuplicateBookingError("You already have an active booking for this slot.")

        active_count = db.scalar(
            select(func.count(Booking.id)).where(
                Booking.slot_id == slot.id,
                Booking.status == BookingStatus.booked,
            )
        ) or 0

        if int(active_count) >= slot.capacity:
            raise SlotFullError("Time slot is already at full capacity.")

        booking = Booking(
            user_id=user_id,
            service_id=slot.service_id,
            slot_id=slot.id,
            status=BookingStatus.booked,
        )
        db.add(booking)
        db.commit()
        db.refresh(booking)
        new_booked_count = int(active_count) + 1
        new_remaining = max(0, slot.capacity - new_booked_count)
        slot_service_id = slot.service_id
        slot_service_name = service.name
        slot_capacity = slot.capacity
    except Exception:
        db.rollback()
        raise

    notification_service.send_booking_confirmation(booking)
    event_bus.publish_sync(
        "booking.created",
        {
            "booking_id": booking.id,
            "service_id": slot_service_id,
            "service_name": slot_service_name,
            "slot_id": booking.slot_id,
            "capacity": slot_capacity,
            "booked_count": new_booked_count,
            "remaining_capacity": new_remaining,
        },
    )
    return booking


def cancel_booking(
    db: Session,
    *,
    booking_id: int,
    user_id: int,
    now: datetime | None = None,
) -> Booking:
    """Cancel a customer's own booking if at least 2 hours before slot start."""
    current_time = _as_utc(now or datetime.now(timezone.utc))

    booking = db.get(Booking, booking_id)
    if booking is None:
        raise BookingNotFoundError("Booking not found.")

    if booking.user_id != user_id:
        raise CancellationForbiddenError("You can only cancel your own bookings.")

    if booking.status != BookingStatus.booked:
        raise CancellationWindowError(
            f"Cannot cancel a booking with status '{booking.status.value}'."
        )

    slot = db.get(TimeSlot, booking.slot_id)
    if slot is None:
        raise SlotNotFoundError("Associated time slot not found.")

    if _as_utc(slot.starts_at) - current_time < CANCELLATION_CUTOFF:
        raise CancellationWindowError(
            "Bookings can only be cancelled at least 2 hours before the start time."
        )

    booking.status = BookingStatus.cancelled
    booking.cancelled_at = current_time
    db.commit()
    db.refresh(booking)

    remaining_active = int(
        db.scalar(
            select(func.count(Booking.id)).where(
                Booking.slot_id == slot.id,
                Booking.status == BookingStatus.booked,
            )
        )
        or 0
    )
    notification_service.send_booking_cancellation(booking)
    event_bus.publish_sync(
        "booking.cancelled",
        {
            "booking_id": booking.id,
            "service_id": booking.service_id,
            "slot_id": slot.id,
            "capacity": slot.capacity,
            "booked_count": remaining_active,
            "remaining_capacity": 0 if slot.is_blocked else max(0, slot.capacity - remaining_active),
        },
    )
    return booking


def list_user_bookings(db: Session, *, user_id: int) -> list[Booking]:
    """List bookings belonging to a customer, newest first, with eager metadata."""
    stmt = (
        select(Booking)
        .options(
            joinedload(Booking.service),
            joinedload(Booking.slot),
            joinedload(Booking.user),
        )
        .where(Booking.user_id == user_id)
        .order_by(Booking.created_at.desc(), Booking.id.desc())
    )
    return list(db.scalars(stmt).all())


def list_all_bookings(
    db: Session, *, status_filter: BookingStatus | None = None
) -> list[Booking]:
    """List all bookings for the owner, optionally filtered by status, with eager metadata."""
    stmt = select(Booking).options(
        joinedload(Booking.service),
        joinedload(Booking.slot),
        joinedload(Booking.user),
    )
    if status_filter is not None:
        stmt = stmt.where(Booking.status == status_filter)
    stmt = stmt.order_by(Booking.created_at.desc(), Booking.id.desc())
    return list(db.scalars(stmt).all())


def serialize_booking(booking: Booking) -> dict:
    """Serialize a Booking ORM object with optional human-readable metadata."""
    return {
        "id": booking.id,
        "user_id": booking.user_id,
        "service_id": booking.service_id,
        "slot_id": booking.slot_id,
        "status": booking.status,
        "created_at": booking.created_at,
        "cancelled_at": booking.cancelled_at,
        "customer_email": booking.user.email if booking.user else None,
        "service_name": booking.service.name if booking.service else None,
        "service_price": booking.service.price if booking.service else None,
        "slot_starts_at": booking.slot.starts_at if booking.slot else None,
    }


def update_booking_status(
    db: Session,
    *,
    booking_id: int,
    new_status: BookingStatus,
) -> Booking:
    """Allow the owner to mark a booked appointment as completed or no_show."""
    if new_status not in (BookingStatus.completed, BookingStatus.no_show):
        raise InvalidStatusTransitionError(
            "Status can only be updated to 'completed' or 'no_show'."
        )

    booking = db.get(Booking, booking_id)
    if booking is None:
        raise BookingNotFoundError("Booking not found.")

    if booking.status != BookingStatus.booked:
        raise InvalidStatusTransitionError(
            f"Cannot transition booking from '{booking.status.value}' to '{new_status.value}'."
        )

    booking.status = new_status
    db.commit()
    db.refresh(booking)
    event_bus.publish_sync(
        "booking.status_updated",
        {
            "booking_id": booking.id,
            "service_id": booking.service_id,
            "slot_id": booking.slot_id,
            "status": new_status.value,
        },
    )
    return booking

from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from app.models.booking import Booking, BookingStatus
from app.models.service import Service
from app.models.time_slot import TimeSlot

NUMERIC_FEATURES: list[str] = [
    "day_of_week",
    "hour",
    "lead_time_days",
    "past_no_show_count",
]
CATEGORICAL_FEATURES: list[str] = ["service_type"]
FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _compute_row(
    *,
    starts_at: datetime,
    created_at: datetime,
    past_no_show_count: int,
    service_type: str,
) -> dict[str, int | float | str]:
    start_utc = _as_utc(starts_at)
    created_utc = _as_utc(created_at)
    lead_time_days = max(0.0, (start_utc - created_utc).total_seconds() / 86400.0)
    return {
        "day_of_week": start_utc.weekday(),
        "hour": start_utc.hour,
        "lead_time_days": round(lead_time_days, 4),
        "past_no_show_count": int(past_no_show_count),
        "service_type": service_type,
    }


def build_training_dataset(db: Session) -> tuple[pd.DataFrame, pd.Series]:
    """Build chronological, leakage-free features and binary labels from past bookings.

    Includes only finalized bookings (`completed` -> 0, `no_show` -> 1).
    `past_no_show_count` counts strictly earlier `no_show` bookings for each user.
    """
    stmt = (
        select(
            Booking.id,
            Booking.user_id,
            Booking.status,
            Booking.created_at,
            TimeSlot.starts_at,
            Service.name.label("service_type"),
        )
        .join(TimeSlot, Booking.slot_id == TimeSlot.id)
        .join(Service, Booking.service_id == Service.id)
        .where(Booking.status.in_([BookingStatus.completed, BookingStatus.no_show]))
        .order_by(TimeSlot.starts_at.asc(), Booking.created_at.asc(), Booking.id.asc())
    )

    rows = db.execute(stmt).all()
    if not rows:
        return pd.DataFrame(columns=FEATURE_COLUMNS), pd.Series(dtype=int)

    past_no_shows: dict[int, int] = defaultdict(int)
    feature_rows: list[dict[str, int | float | str]] = []
    labels: list[int] = []

    for row in rows:
        feature_rows.append(
            _compute_row(
                starts_at=row.starts_at,
                created_at=row.created_at,
                past_no_show_count=past_no_shows[row.user_id],
                service_type=row.service_type,
            )
        )
        is_no_show = 1 if row.status == BookingStatus.no_show else 0
        labels.append(is_no_show)
        if is_no_show:
            past_no_shows[row.user_id] += 1

    return pd.DataFrame(feature_rows, columns=FEATURE_COLUMNS), pd.Series(
        labels, name="is_no_show", dtype=int
    )


def build_booking_features(db: Session, booking: Booking) -> pd.DataFrame:
    """Build a single-row feature DataFrame for predicting a booking's no-show risk."""
    slot = db.get(TimeSlot, booking.slot_id)
    service = db.get(Service, booking.service_id)
    if slot is None or service is None:
        raise ValueError("Booking is missing its associated time slot or service.")

    prior_no_show_count = db.scalar(
        select(func.count(Booking.id))
        .join(TimeSlot, Booking.slot_id == TimeSlot.id)
        .where(
            Booking.user_id == booking.user_id,
            Booking.id != booking.id,
            Booking.status == BookingStatus.no_show,
            or_(
                TimeSlot.starts_at < slot.starts_at,
                and_(
                    TimeSlot.starts_at == slot.starts_at,
                    Booking.id < booking.id,
                ),
            ),
        )
    ) or 0

    row = _compute_row(
        starts_at=slot.starts_at,
        created_at=booking.created_at,
        past_no_show_count=int(prior_no_show_count),
        service_type=service.name,
    )
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)

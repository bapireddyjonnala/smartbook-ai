from datetime import date, datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.booking import Booking, BookingStatus
from app.models.service import Service
from app.models.time_slot import TimeSlot
from app.schemas.service import ServiceResponse, TimeSlotResponse

router = APIRouter(prefix="/services", tags=["services"])


@router.get("", response_model=list[ServiceResponse])
def list_services(db: Session = Depends(get_db)) -> list[Service]:
    """List active services available for booking."""
    stmt = select(Service).where(Service.active.is_(True)).order_by(Service.id)
    return list(db.scalars(stmt).all())


@router.get("/{service_id}/slots", response_model=list[TimeSlotResponse])
def list_service_slots(
    service_id: int,
    include_past: bool = Query(default=False),
    on_date: date | None = Query(default=None, alias="date"),
    db: Session = Depends(get_db),
) -> list[TimeSlotResponse]:
    """List unblocked time slots for an active service with remaining capacity."""
    service = db.scalar(
        select(Service).where(Service.id == service_id, Service.active.is_(True))
    )
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active service not found.",
        )

    booked_subq = (
        select(Booking.slot_id, func.count(Booking.id).label("booked_count"))
        .where(Booking.status == BookingStatus.booked)
        .group_by(Booking.slot_id)
        .subquery()
    )

    stmt = (
        select(
            TimeSlot,
            func.coalesce(booked_subq.c.booked_count, 0).label("booked_count"),
        )
        .outerjoin(booked_subq, booked_subq.c.slot_id == TimeSlot.id)
        .where(
            TimeSlot.service_id == service_id,
            TimeSlot.is_blocked.is_(False),
        )
        .order_by(TimeSlot.starts_at)
    )
    if not include_past:
        stmt = stmt.where(TimeSlot.starts_at >= datetime.now(timezone.utc))

    rows = db.execute(stmt).all()
    results: list[TimeSlotResponse] = []
    for slot, booked_count in rows:
        starts_utc = (
            slot.starts_at.replace(tzinfo=timezone.utc)
            if slot.starts_at.tzinfo is None
            else slot.starts_at.astimezone(timezone.utc)
        )
        if on_date is not None and starts_utc.date() != on_date:
            continue
        count = int(booked_count)
        results.append(
            TimeSlotResponse(
                id=slot.id,
                service_id=slot.service_id,
                service_name=service.name,
                starts_at=slot.starts_at,
                capacity=slot.capacity,
                is_blocked=slot.is_blocked,
                booked_count=count,
                remaining_capacity=max(0, slot.capacity - count),
            )
        )
    return results

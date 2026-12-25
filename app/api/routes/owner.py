import csv
import io
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from app.api.deps import require_owner
from app.db.session import get_db
from app.ml.predict import (
    ModelNotTrainedError,
    get_model_metadata,
    predict_no_show_risk,
    simulate_no_show_risk,
)
from app.ml.train import train_model
from app.models.booking import Booking, BookingStatus
from app.models.service import Service
from app.models.time_slot import TimeSlot
from app.models.user import User
from app.schemas.booking import (
    BookingResponse,
    BookingStatusUpdate,
    NoShowRiskResponse,
    RiskSimulationRequest,
    RiskSimulationResponse,
)
from app.schemas.service import (
    ServiceCreate,
    ServiceResponse,
    ServiceUpdate,
    TimeSlotCreate,
    TimeSlotResponse,
    TimeSlotUpdate,
)
from app.services import analytics_service, booking_service
from app.services.booking_service import (
    BookingNotFoundError,
    InvalidStatusTransitionError,
)
from app.services.events import event_bus

router = APIRouter(prefix="/owner", tags=["owner"])


def _sanitize_csv_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


@router.get("/services", response_model=list[ServiceResponse])
def list_all_services(
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> list[Service]:
    """List all services (including inactive) for the owner."""
    return list(db.scalars(select(Service).order_by(Service.id)).all())


@router.post(
    "/services",
    response_model=ServiceResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_service(
    payload: ServiceCreate,
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> Service:
    """Create a new bookable service (owner only)."""
    existing = db.scalar(select(Service).where(Service.name == payload.name))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A service with this name already exists.",
        )

    service = Service(
        name=payload.name,
        duration_minutes=payload.duration_minutes,
        price=payload.price,
        active=payload.active,
    )
    db.add(service)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A service with this name already exists.",
        )
    db.refresh(service)
    event_bus.publish_sync(
        "service.updated",
        {"service_id": service.id, "service_name": service.name, "active": service.active},
    )
    return service


@router.patch("/services/{service_id}", response_model=ServiceResponse)
def update_service(
    service_id: int,
    payload: ServiceUpdate,
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> Service:
    """Update a service's details or active flag (owner only)."""
    service = db.get(Service, service_id)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Service not found.",
        )

    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        setattr(service, field, value)

    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A service with this name already exists.",
        )
    db.refresh(service)
    event_bus.publish_sync(
        "service.updated",
        {"service_id": service.id, "service_name": service.name, "active": service.active},
    )
    return service


@router.get("/slots", response_model=list[TimeSlotResponse])
def list_owner_slots(
    service_id: int | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> list[TimeSlotResponse]:
    """List time slots (including blocked) with live booking counts."""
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
        .options(joinedload(TimeSlot.service))
        .outerjoin(booked_subq, booked_subq.c.slot_id == TimeSlot.id)
        .order_by(TimeSlot.starts_at.desc())
        .limit(limit)
    )
    if service_id is not None:
        stmt = stmt.where(TimeSlot.service_id == service_id)

    rows = db.execute(stmt).all()
    results = []
    for slot, booked_count in rows:
        count = int(booked_count)
        results.append(
            TimeSlotResponse(
                id=slot.id,
                service_id=slot.service_id,
                service_name=slot.service.name if slot.service else None,
                starts_at=slot.starts_at,
                capacity=slot.capacity,
                is_blocked=slot.is_blocked,
                booked_count=count,
                remaining_capacity=0 if slot.is_blocked else max(0, slot.capacity - count),
            )
        )
    return results


@router.post(
    "/slots",
    response_model=TimeSlotResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_time_slot(
    payload: TimeSlotCreate,
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> TimeSlotResponse:
    """Create a new time slot for an existing service (owner only)."""
    service = db.get(Service, payload.service_id)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Service not found.",
        )

    slot = TimeSlot(
        service_id=payload.service_id,
        starts_at=payload.starts_at,
        capacity=payload.capacity,
        is_blocked=payload.is_blocked,
    )
    db.add(slot)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A time slot already exists for this service at the specified time.",
        )
    db.refresh(slot)

    event_bus.publish_sync(
        "slot.created",
        {
            "slot_id": slot.id,
            "service_id": slot.service_id,
            "service_name": service.name,
            "capacity": slot.capacity,
            "is_blocked": slot.is_blocked,
        },
    )

    return TimeSlotResponse(
        id=slot.id,
        service_id=slot.service_id,
        service_name=service.name,
        starts_at=slot.starts_at,
        capacity=slot.capacity,
        is_blocked=slot.is_blocked,
        booked_count=0,
        remaining_capacity=0 if slot.is_blocked else slot.capacity,
    )


@router.patch("/slots/{slot_id}", response_model=TimeSlotResponse)
def update_time_slot(
    slot_id: int,
    payload: TimeSlotUpdate,
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> TimeSlotResponse:
    """Block/unblock a slot or safely update its capacity (owner only)."""
    slot = db.scalar(
        select(TimeSlot)
        .options(joinedload(TimeSlot.service))
        .where(TimeSlot.id == slot_id)
    )
    if slot is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Time slot not found.",
        )

    active_count = int(
        db.scalar(
            select(func.count(Booking.id)).where(
                Booking.slot_id == slot.id,
                Booking.status == BookingStatus.booked,
            )
        )
        or 0
    )

    if payload.capacity is not None:
        if payload.capacity < active_count:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Cannot lower capacity to {payload.capacity}: "
                    f"there are already {active_count} active booking(s)."
                ),
            )
        slot.capacity = payload.capacity

    if payload.is_blocked is not None:
        slot.is_blocked = payload.is_blocked

    db.commit()
    db.refresh(slot)
    remaining = 0 if slot.is_blocked else max(0, slot.capacity - active_count)
    event_bus.publish_sync(
        "slot.updated",
        {
            "slot_id": slot.id,
            "service_id": slot.service_id,
            "capacity": slot.capacity,
            "booked_count": active_count,
            "remaining_capacity": remaining,
            "is_blocked": slot.is_blocked,
        },
    )
    return TimeSlotResponse(
        id=slot.id,
        service_id=slot.service_id,
        service_name=slot.service.name if slot.service else None,
        starts_at=slot.starts_at,
        capacity=slot.capacity,
        is_blocked=slot.is_blocked,
        booked_count=active_count,
        remaining_capacity=remaining,
    )


@router.get("/bookings", response_model=list[BookingResponse])
def list_bookings(
    status_filter: BookingStatus | None = Query(default=None, alias="status"),
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> list[BookingResponse]:
    """List all bookings across customers (owner only)."""
    rows = booking_service.list_all_bookings(db, status_filter=status_filter)
    return [BookingResponse(**booking_service.serialize_booking(b)) for b in rows]


@router.get("/bookings/export.csv")
def export_bookings_csv(
    status_filter: BookingStatus | None = Query(default=None, alias="status"),
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Export bookings as a formula-injection-safe CSV download (owner only)."""
    rows = booking_service.list_all_bookings(db, status_filter=status_filter)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "booking_id",
            "status",
            "customer_email",
            "service_name",
            "service_price",
            "slot_starts_at",
            "created_at",
            "cancelled_at",
        ]
    )
    for b in rows:
        data = booking_service.serialize_booking(b)
        writer.writerow(
            [
                _sanitize_csv_cell(data["id"]),
                _sanitize_csv_cell(data["status"].value),
                _sanitize_csv_cell(data["customer_email"]),
                _sanitize_csv_cell(data["service_name"]),
                _sanitize_csv_cell(data["service_price"]),
                _sanitize_csv_cell(
                    data["slot_starts_at"].isoformat() if data["slot_starts_at"] else ""
                ),
                _sanitize_csv_cell(data["created_at"].isoformat()),
                _sanitize_csv_cell(
                    data["cancelled_at"].isoformat() if data["cancelled_at"] else ""
                ),
            ]
        )

    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="bookings_export.csv"'},
    )


@router.patch("/bookings/{booking_id}/status", response_model=BookingResponse)
def set_booking_status(
    booking_id: int,
    payload: BookingStatusUpdate,
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> Booking:
    """Mark a booked appointment as completed or no_show (owner only)."""
    try:
        return booking_service.update_booking_status(
            db,
            booking_id=booking_id,
            new_status=BookingStatus(payload.status),
        )
    except BookingNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except InvalidStatusTransitionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))


@router.get("/bookings/{booking_id}/risk", response_model=NoShowRiskResponse)
def get_booking_risk(
    booking_id: int,
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> NoShowRiskResponse:
    """Return predicted no-show probability and top factors for a booking (owner only)."""
    booking = db.get(Booking, booking_id)
    if booking is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Booking not found.",
        )

    try:
        result = predict_no_show_risk(db, booking)
    except ModelNotTrainedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    return NoShowRiskResponse(**result)


@router.get("/analytics")
def get_analytics(
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return owner dashboard KPIs, breakdowns, and upcoming at-risk watchlist."""
    return analytics_service.build_owner_analytics(db)


@router.get("/ml/metrics")
def get_ml_metrics(
    _owner: User = Depends(require_owner),
) -> dict[str, Any]:
    """Return active model metrics and global feature coefficients."""
    try:
        return get_model_metadata()
    except ModelNotTrainedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )


@router.post("/ml/retrain")
def retrain_ml_model(
    _owner: User = Depends(require_owner),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Retrain the logistic regression model on finalized DB bookings (owner only)."""
    try:
        summary = train_model(db)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )
    event_bus.publish_sync(
        "model.retrained",
        {
            "sample_count": summary["sample_count"],
            "roc_auc": summary["metrics"].get("roc_auc"),
        },
    )
    return summary


@router.post("/ml/simulate", response_model=RiskSimulationResponse)
def simulate_risk(
    payload: RiskSimulationRequest,
    _owner: User = Depends(require_owner),
) -> RiskSimulationResponse:
    """Run real-time 'what-if' no-show risk simulation (owner only)."""
    try:
        result = simulate_no_show_risk(
            day_of_week=payload.day_of_week,
            hour=payload.hour,
            lead_time_days=payload.lead_time_days,
            past_no_show_count=payload.past_no_show_count,
            service_type=payload.service_type,
        )
    except ModelNotTrainedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    return RiskSimulationResponse(**result)

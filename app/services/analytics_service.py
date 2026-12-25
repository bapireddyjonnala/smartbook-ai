from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.ml.predict import ModelNotTrainedError, predict_no_show_risk
from app.models.booking import Booking, BookingStatus

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def build_owner_analytics(db: Session, *, watchlist_limit: int = 8) -> dict[str, Any]:
    """Compute operational KPIs, no-show breakdowns, and upcoming at-risk watchlist."""
    bookings = list(
        db.scalars(
            select(Booking).options(
                joinedload(Booking.service),
                joinedload(Booking.slot),
                joinedload(Booking.user),
            )
        ).all()
    )

    total = len(bookings)
    completed = 0
    no_shows = 0
    cancelled = 0
    upcoming_booked = 0
    revenue_realized = Decimal("0.00")
    revenue_lost = Decimal("0.00")
    revenue_upcoming = Decimal("0.00")

    by_service: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"completed": 0, "no_shows": 0, "total": 0, "revenue_lost": Decimal("0.00")}
    )
    by_day: dict[int, dict[str, int]] = {
        idx: {"completed": 0, "no_shows": 0} for idx in range(7)
    }
    by_hour: dict[int, dict[str, int]] = defaultdict(
        lambda: {"completed": 0, "no_shows": 0}
    )

    now = datetime.now(timezone.utc)
    active_candidates: list[Booking] = []

    for b in bookings:
        price = b.service.price if b.service else Decimal("0.00")
        service_name = b.service.name if b.service else f"Service #{b.service_id}"
        slot_start = _as_utc(b.slot.starts_at) if b.slot else _as_utc(b.created_at)

        if b.status == BookingStatus.completed:
            completed += 1
            revenue_realized += price
            by_service[service_name]["completed"] += 1
            by_service[service_name]["total"] += 1
            by_day[slot_start.weekday()]["completed"] += 1
            by_hour[slot_start.hour]["completed"] += 1
        elif b.status == BookingStatus.no_show:
            no_shows += 1
            revenue_lost += price
            by_service[service_name]["no_shows"] += 1
            by_service[service_name]["total"] += 1
            by_service[service_name]["revenue_lost"] += price
            by_day[slot_start.weekday()]["no_shows"] += 1
            by_hour[slot_start.hour]["no_shows"] += 1
        elif b.status == BookingStatus.cancelled:
            cancelled += 1
        elif b.status == BookingStatus.booked:
            revenue_upcoming += price
            if slot_start >= now:
                upcoming_booked += 1
                active_candidates.append(b)

    finalized = completed + no_shows
    no_show_rate = round(no_shows / finalized, 4) if finalized else 0.0

    service_breakdown = []
    for name, stats in sorted(by_service.items()):
        svc_final = stats["completed"] + stats["no_shows"]
        service_breakdown.append(
            {
                "service_name": name,
                "completed": stats["completed"],
                "no_shows": stats["no_shows"],
                "finalized": svc_final,
                "no_show_rate": round(stats["no_shows"] / svc_final, 4) if svc_final else 0.0,
                "revenue_lost": float(stats["revenue_lost"]),
            }
        )

    day_breakdown = []
    for idx in range(7):
        d = by_day[idx]
        d_final = d["completed"] + d["no_shows"]
        day_breakdown.append(
            {
                "day_index": idx,
                "day": DAY_NAMES[idx],
                "completed": d["completed"],
                "no_shows": d["no_shows"],
                "finalized": d_final,
                "no_show_rate": round(d["no_shows"] / d_final, 4) if d_final else 0.0,
            }
        )

    hour_breakdown = []
    for hour in sorted(by_hour.keys()):
        h = by_hour[hour]
        h_final = h["completed"] + h["no_shows"]
        hour_breakdown.append(
            {
                "hour": hour,
                "label": f"{hour:02d}:00",
                "completed": h["completed"],
                "no_shows": h["no_shows"],
                "finalized": h_final,
                "no_show_rate": round(h["no_shows"] / h_final, 4) if h_final else 0.0,
            }
        )

    watchlist: list[dict[str, Any]] = []
    model_ready = True
    try:
        for candidate in active_candidates:
            pred = predict_no_show_risk(db, candidate)
            watchlist.append(
                {
                    "booking_id": candidate.id,
                    "customer_email": candidate.user.email if candidate.user else None,
                    "service_name": candidate.service.name if candidate.service else None,
                    "slot_starts_at": (
                        _as_utc(candidate.slot.starts_at).isoformat()
                        if candidate.slot
                        else None
                    ),
                    "no_show_probability": pred["no_show_probability"],
                    "risk_level": pred["risk_level"],
                }
            )
        watchlist.sort(key=lambda item: item["no_show_probability"], reverse=True)
        watchlist = watchlist[:watchlist_limit]
    except ModelNotTrainedError:
        model_ready = False
        watchlist = []

    return {
        "kpis": {
            "total_bookings": total,
            "completed": completed,
            "no_shows": no_shows,
            "cancelled": cancelled,
            "upcoming_booked": upcoming_booked,
            "finalized": finalized,
            "no_show_rate": no_show_rate,
            "revenue_realized": float(revenue_realized),
            "revenue_lost": float(revenue_lost),
            "revenue_upcoming": float(revenue_upcoming),
        },
        "by_service": service_breakdown,
        "by_day": day_breakdown,
        "by_hour": hour_breakdown,
        "model_ready": model_ready,
        "at_risk_upcoming": watchlist,
    }

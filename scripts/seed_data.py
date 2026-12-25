"""Idempotent seed script for local development and ML model training.

Creates:
- 1 owner account (email/password from SEED_OWNER_EMAIL and SEED_OWNER_PASSWORD)
- 3 salon/clinic services
- 30 days of past slots (for ~300 historical bookings) + 30 days of upcoming slots
- ~300 synthetic past bookings with realistic no-show probabilities

Run with:
    python -m scripts.seed_data
"""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import math
import os
import random
import secrets
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import hash_password
from app.db.session import get_session_factory
from app.models import Booking, BookingStatus, Service, TimeSlot, User, UserRole

SEED_SERVICES = [
    # Core
    {"name": "Haircut", "duration_minutes": 45, "price": Decimal("35.00"), "ns_bias": 0.0},
    {"name": "Coloring", "duration_minutes": 90, "price": Decimal("95.00"), "ns_bias": -0.45},
    {"name": "Consultation", "duration_minutes": 30, "price": Decimal("25.00"), "ns_bias": 0.60},
    # Salon & Grooming Pack
    {"name": "Beard Trim & Styling", "duration_minutes": 25, "price": Decimal("22.00"), "ns_bias": 0.45},
    {"name": "Hair Spa & Deep Conditioning", "duration_minutes": 60, "price": Decimal("65.00"), "ns_bias": -0.25},
    {"name": "Facial & Skin Cleanup", "duration_minutes": 50, "price": Decimal("70.00"), "ns_bias": -0.30},
    {"name": "Keratin / Smoothening", "duration_minutes": 120, "price": Decimal("150.00"), "ns_bias": -0.95},
    {"name": "Bridal / Event Makeover", "duration_minutes": 120, "price": Decimal("180.00"), "ns_bias": -1.10},
    {"name": "Head & Shoulder Massage", "duration_minutes": 30, "price": Decimal("40.00"), "ns_bias": 0.15},
    # Clinic & Wellness Pack
    {"name": "General Checkup", "duration_minutes": 30, "price": Decimal("50.00"), "ns_bias": 0.10},
    {"name": "Follow-up Visit", "duration_minutes": 15, "price": Decimal("25.00"), "ns_bias": 0.75},
    {"name": "Dental Cleaning", "duration_minutes": 45, "price": Decimal("90.00"), "ns_bias": -0.45},
    {"name": "Physiotherapy Session", "duration_minutes": 60, "price": Decimal("85.00"), "ns_bias": -0.35},
    {"name": "Skin / Dermatology Consult", "duration_minutes": 30, "price": Decimal("75.00"), "ns_bias": 0.05},
    {"name": "Lab Test / Health Package", "duration_minutes": 45, "price": Decimal("110.00"), "ns_bias": -0.60},
    # Food & Dining Pack
    {"name": "Table Reservation (2 Guests)", "duration_minutes": 60, "price": Decimal("10.00"), "ns_bias": 0.85},
    {"name": "Family Table (4-6 Guests)", "duration_minutes": 90, "price": Decimal("20.00"), "ns_bias": 0.50},
    {"name": "Chef's Tasting Menu", "duration_minutes": 120, "price": Decimal("85.00"), "ns_bias": -0.80},
    {"name": "Weekend Brunch Buffet", "duration_minutes": 90, "price": Decimal("35.00"), "ns_bias": 0.15},
    {"name": "Private Dining Room (8-12)", "duration_minutes": 150, "price": Decimal("150.00"), "ns_bias": -1.05},
    {"name": "Coffee Tasting / Barista Workshop", "duration_minutes": 45, "price": Decimal("30.00"), "ns_bias": -0.15},
    {"name": "Candlelight Dinner Setup", "duration_minutes": 120, "price": Decimal("110.00"), "ns_bias": -0.95},
]

_SERVICE_BIAS = {spec["name"]: spec["ns_bias"] for spec in SEED_SERVICES}

PAST_HOURS = (9, 11, 14, 17)
FUTURE_HOURS = (10, 14)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _no_show_probability(
    *,
    day_of_week: int,
    hour: int,
    lead_time_days: float,
    service_name: str,
    customer_bias: float,
) -> float:
    """Compute a realistic synthetic no-show probability for a booking."""
    logit = -1.75 + customer_bias
    logit += 0.09 * lead_time_days
    if day_of_week in (0, 4):  # Mondays and Fridays
        logit += 0.55
    if hour in (9, 17):  # Early morning / late afternoon
        logit += 0.45
    logit += _SERVICE_BIAS.get(service_name, 0.0)
    return _sigmoid(logit)


def seed_database(
    db: Session,
    *,
    owner_email: str,
    owner_password: str,
    target_bookings: int = 300,
    customer_count: int = 40,
    rng_seed: int = 42,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Populate the database idempotently with demo entities and synthetic history."""
    rng = random.Random(rng_seed)
    current_time = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    today_midnight = current_time.replace(hour=0, minute=0, second=0, microsecond=0)

    normalized_owner_email = owner_email.strip().lower()
    owner = db.scalar(select(User).where(User.email == normalized_owner_email))
    owner_created = False
    if owner is None:
        owner = User(
            email=normalized_owner_email,
            password_hash=hash_password(owner_password),
            role=UserRole.owner,
        )
        db.add(owner)
        db.flush()
        owner_created = True

    services: list[Service] = []
    services_created = 0
    for spec in SEED_SERVICES:
        existing_service = db.scalar(
            select(Service).where(Service.name == spec["name"])
        )
        if existing_service is None:
            existing_service = Service(
                name=spec["name"],
                duration_minutes=spec["duration_minutes"],
                price=spec["price"],
                active=True,
            )
            db.add(existing_service)
            db.flush()
            services_created += 1
        services.append(existing_service)

    customers: list[User] = []
    customers_created = 0
    for idx in range(1, customer_count + 1):
        email = f"customer{idx:02d}@seed.local"
        existing_customer = db.scalar(select(User).where(User.email == email))
        if existing_customer is None:
            existing_customer = User(
                email=email,
                password_hash=hash_password(secrets.token_urlsafe(18)),
                role=UserRole.customer,
            )
            db.add(existing_customer)
            db.flush()
            customers_created += 1
        customers.append(existing_customer)

    existing_slot_keys = set(
        db.execute(select(TimeSlot.service_id, TimeSlot.starts_at)).all()
    )
    existing_slot_keys = {
        (svc_id, ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc))
        for svc_id, ts in existing_slot_keys
    }

    past_slots: list[TimeSlot] = []
    slots_created = 0

    for days_ago in range(30, 0, -1):
        day_base = today_midnight - timedelta(days=days_ago)
        for service in services:
            for hour in PAST_HOURS:
                starts_at = day_base.replace(hour=hour)
                if (service.id, starts_at) in existing_slot_keys:
                    slot = db.scalar(
                        select(TimeSlot).where(
                            TimeSlot.service_id == service.id,
                            TimeSlot.starts_at == starts_at,
                        )
                    )
                    if slot is not None:
                        past_slots.append(slot)
                    continue
                slot = TimeSlot(
                    service_id=service.id,
                    starts_at=starts_at,
                    capacity=2,
                    is_blocked=False,
                )
                db.add(slot)
                db.flush()
                past_slots.append(slot)
                slots_created += 1

    for days_ahead in range(1, 31):
        day_base = today_midnight + timedelta(days=days_ahead)
        for service in services:
            for hour in FUTURE_HOURS:
                starts_at = day_base.replace(hour=hour)
                if (service.id, starts_at) in existing_slot_keys:
                    continue
                slot = TimeSlot(
                    service_id=service.id,
                    starts_at=starts_at,
                    capacity=2,
                    is_blocked=False,
                )
                db.add(slot)
                slots_created += 1

    existing_bookings_count = db.scalar(select(func.count(Booking.id))) or 0
    bookings_created = 0
    no_show_created = 0
    service_by_id = {svc.id: svc.name for svc in services}
    customer_biases = {
        customer.id: rng.choice([-1.1, -0.5, 0.0, 0.6, 1.35])
        for customer in customers
    }

    if existing_bookings_count == 0 and past_slots:
        candidate_positions: list[TimeSlot] = []
        for slot in past_slots:
            for _ in range(slot.capacity):
                candidate_positions.append(slot)
        rng.shuffle(candidate_positions)

        chosen_slots = candidate_positions[:target_bookings]
        chosen_slots.sort(
            key=lambda s: s.starts_at.replace(tzinfo=timezone.utc)
            if s.starts_at.tzinfo is None
            else s.starts_at.astimezone(timezone.utc)
        )

        for slot in chosen_slots:
            customer = rng.choice(customers)
            starts_utc = (
                slot.starts_at.replace(tzinfo=timezone.utc)
                if slot.starts_at.tzinfo is None
                else slot.starts_at.astimezone(timezone.utc)
            )
            lead_days = rng.uniform(0.5, 21.0)
            created_at = starts_utc - timedelta(days=lead_days)

            prob = _no_show_probability(
                day_of_week=starts_utc.weekday(),
                hour=starts_utc.hour,
                lead_time_days=lead_days,
                service_name=service_by_id[slot.service_id],
                customer_bias=customer_biases[customer.id],
            )
            is_no_show = rng.random() < prob
            status = BookingStatus.no_show if is_no_show else BookingStatus.completed
            if is_no_show:
                no_show_created += 1

            db.add(
                Booking(
                    user_id=customer.id,
                    service_id=slot.service_id,
                    slot_id=slot.id,
                    status=status,
                    created_at=created_at,
                )
            )
            bookings_created += 1
    elif existing_bookings_count > 0 and past_slots:
        services_with_history = set(
            db.scalars(select(Booking.service_id).distinct()).all()
        )
        missing_history_services = [
            svc for svc in services if svc.id not in services_with_history
        ]
        if missing_history_services:
            missing_ids = {svc.id for svc in missing_history_services}
            missing_past_slots = [s for s in past_slots if s.service_id in missing_ids]
            rng.shuffle(missing_past_slots)
            per_svc_target = 18
            picked_by_svc: dict[int, int] = {svc.id: 0 for svc in missing_history_services}
            for slot in missing_past_slots:
                if picked_by_svc[slot.service_id] >= per_svc_target:
                    continue
                customer = rng.choice(customers)
                starts_utc = (
                    slot.starts_at.replace(tzinfo=timezone.utc)
                    if slot.starts_at.tzinfo is None
                    else slot.starts_at.astimezone(timezone.utc)
                )
                lead_days = rng.uniform(0.5, 21.0)
                created_at = starts_utc - timedelta(days=lead_days)
                prob = _no_show_probability(
                    day_of_week=starts_utc.weekday(),
                    hour=starts_utc.hour,
                    lead_time_days=lead_days,
                    service_name=service_by_id[slot.service_id],
                    customer_bias=customer_biases[customer.id],
                )
                is_no_show = rng.random() < prob
                if is_no_show:
                    no_show_created += 1
                db.add(
                    Booking(
                        user_id=customer.id,
                        service_id=slot.service_id,
                        slot_id=slot.id,
                        status=BookingStatus.no_show if is_no_show else BookingStatus.completed,
                        created_at=created_at,
                    )
                )
                bookings_created += 1
                picked_by_svc[slot.service_id] += 1

    db.commit()

    return {
        "owner_email": normalized_owner_email,
        "owner_created": owner_created,
        "services_created": services_created,
        "customers_created": customers_created,
        "slots_created": slots_created,
        "bookings_created": bookings_created,
        "no_show_created": no_show_created,
        "no_show_rate": (
            round(no_show_created / bookings_created, 4) if bookings_created else None
        ),
    }


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    owner_email = os.getenv("SEED_OWNER_EMAIL", "owner@example.com")
    owner_password = os.getenv("SEED_OWNER_PASSWORD")
    if not owner_password:
        raise RuntimeError(
            "SEED_OWNER_PASSWORD must be set in the environment before running seed_data.py."
        )

    session_factory = get_session_factory()
    with session_factory() as db:
        summary = seed_database(
            db,
            owner_email=owner_email,
            owner_password=owner_password,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

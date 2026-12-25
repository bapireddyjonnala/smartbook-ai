from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import threading

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.security import create_access_token, hash_password
from app.models import Booking, BookingStatus, Service, TimeSlot, User, UserRole
from app.services import booking_service


def _auth_header(user: User) -> dict[str, str]:
    token = create_access_token(subject=user.id, role=user.role.value)
    return {"Authorization": f"Bearer {token}"}


def _seed_service_and_users(
    db: Session, *, customer_count: int = 2
) -> tuple[User, list[User], Service]:
    owner = User(
        email="owner@clinic.test",
        password_hash=hash_password("ownerpass123"),
        role=UserRole.owner,
    )
    customers = [
        User(
            email=f"cust{i}@clinic.test",
            password_hash=hash_password("custpass123"),
            role=UserRole.customer,
        )
        for i in range(customer_count)
    ]
    service = Service(
        name="Consultation",
        duration_minutes=30,
        price="60.00",
        active=True,
    )
    db.add_all([owner, *customers, service])
    db.commit()
    return owner, customers, service


def test_customer_books_and_lists_own_bookings(
    client: TestClient, db_session: Session
) -> None:
    _, customers, service = _seed_service_and_users(db_session, customer_count=2)
    slot = TimeSlot(
        service_id=service.id,
        starts_at=datetime.now(timezone.utc) + timedelta(days=2),
        capacity=2,
    )
    db_session.add(slot)
    db_session.commit()

    created = client.post(
        "/bookings",
        json={"slot_id": slot.id},
        headers=_auth_header(customers[0]),
    )
    assert created.status_code == 201
    booking_id = created.json()["id"]
    assert created.json()["status"] == "booked"

    dup = client.post(
        "/bookings",
        json={"slot_id": slot.id},
        headers=_auth_header(customers[0]),
    )
    assert dup.status_code == 409

    my_list = client.get("/bookings/me", headers=_auth_header(customers[0]))
    assert my_list.status_code == 200
    assert [b["id"] for b in my_list.json()] == [booking_id]

    other_list = client.get("/bookings/me", headers=_auth_header(customers[1]))
    assert other_list.status_code == 200
    assert other_list.json() == []


def test_booking_rejects_blocked_past_and_inactive_slots(
    client: TestClient, db_session: Session
) -> None:
    _, customers, active_service = _seed_service_and_users(db_session, customer_count=1)
    inactive_service = Service(
        name="Retired", duration_minutes=30, price="10.00", active=False
    )
    db_session.add(inactive_service)
    db_session.flush()

    now = datetime.now(timezone.utc)
    blocked = TimeSlot(
        service_id=active_service.id,
        starts_at=now + timedelta(days=1),
        capacity=2,
        is_blocked=True,
    )
    past = TimeSlot(
        service_id=active_service.id,
        starts_at=now - timedelta(hours=1),
        capacity=2,
    )
    inactive_slot = TimeSlot(
        service_id=inactive_service.id,
        starts_at=now + timedelta(days=1),
        capacity=2,
    )
    db_session.add_all([blocked, past, inactive_slot])
    db_session.commit()

    headers = _auth_header(customers[0])
    assert client.post("/bookings", json={"slot_id": 9999}, headers=headers).status_code == 404
    assert client.post("/bookings", json={"slot_id": blocked.id}, headers=headers).status_code == 409
    assert client.post("/bookings", json={"slot_id": past.id}, headers=headers).status_code == 409
    assert (
        client.post("/bookings", json={"slot_id": inactive_slot.id}, headers=headers).status_code
        == 409
    )


def test_concurrent_bookings_never_exceed_capacity(
    db_session_factory: sessionmaker[Session],
) -> None:
    with db_session_factory() as setup_db:
        _, customers, service = _seed_service_and_users(setup_db, customer_count=10)
        slot_cap_1 = TimeSlot(
            service_id=service.id,
            starts_at=datetime.now(timezone.utc) + timedelta(days=3),
            capacity=1,
        )
        slot_cap_2 = TimeSlot(
            service_id=service.id,
            starts_at=datetime.now(timezone.utc) + timedelta(days=4),
            capacity=2,
        )
        setup_db.add_all([slot_cap_1, slot_cap_2])
        setup_db.commit()
        customer_ids = [c.id for c in customers]
        slot_1_id = slot_cap_1.id
        slot_2_id = slot_cap_2.id

    def _run_race(slot_id: int, contender_ids: list[int]) -> list[str]:
        barrier = threading.Barrier(len(contender_ids))

        def _attempt(user_id: int) -> str:
            with db_session_factory() as session:
                barrier.wait()
                try:
                    booking_service.create_booking(
                        session, user_id=user_id, slot_id=slot_id
                    )
                    return "ok"
                except booking_service.SlotFullError:
                    return "full"

        with ThreadPoolExecutor(max_workers=len(contender_ids)) as pool:
            return list(pool.map(_attempt, contender_ids))

    outcomes_cap_1 = _run_race(slot_1_id, customer_ids)
    assert outcomes_cap_1.count("ok") == 1
    assert outcomes_cap_1.count("full") == 9

    outcomes_cap_2 = _run_race(slot_2_id, customer_ids[:8])
    assert outcomes_cap_2.count("ok") == 2
    assert outcomes_cap_2.count("full") == 6

    with db_session_factory() as verify_db:
        c1 = verify_db.scalar(
            select(func.count(Booking.id)).where(
                Booking.slot_id == slot_1_id,
                Booking.status == BookingStatus.booked,
            )
        )
        c2 = verify_db.scalar(
            select(func.count(Booking.id)).where(
                Booking.slot_id == slot_2_id,
                Booking.status == BookingStatus.booked,
            )
        )
        assert c1 == 1
        assert c2 == 2


def test_cancellation_rules_and_capacity_release(
    client: TestClient, db_session: Session
) -> None:
    _, customers, service = _seed_service_and_users(db_session, customer_count=2)
    now = datetime.now(timezone.utc)

    soon_slot = TimeSlot(
        service_id=service.id,
        starts_at=now + timedelta(hours=1, minutes=30),
        capacity=1,
    )
    later_slot = TimeSlot(
        service_id=service.id,
        starts_at=now + timedelta(hours=5),
        capacity=1,
    )
    db_session.add_all([soon_slot, later_slot])
    db_session.commit()

    soon_booking = client.post(
        "/bookings",
        json={"slot_id": soon_slot.id},
        headers=_auth_header(customers[0]),
    ).json()
    too_late = client.post(
        f"/bookings/{soon_booking['id']}/cancel",
        headers=_auth_header(customers[0]),
    )
    assert too_late.status_code == 409

    later_booking = client.post(
        "/bookings",
        json={"slot_id": later_slot.id},
        headers=_auth_header(customers[0]),
    ).json()

    forbidden = client.post(
        f"/bookings/{later_booking['id']}/cancel",
        headers=_auth_header(customers[1]),
    )
    assert forbidden.status_code == 403

    cancelled = client.post(
        f"/bookings/{later_booking['id']}/cancel",
        headers=_auth_header(customers[0]),
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert cancelled.json()["cancelled_at"] is not None

    # Second cancel fails because booking is no longer 'booked'.
    repeat = client.post(
        f"/bookings/{later_booking['id']}/cancel",
        headers=_auth_header(customers[0]),
    )
    assert repeat.status_code == 409

    # Released capacity allows another customer to book the slot.
    rebooked = client.post(
        "/bookings",
        json={"slot_id": later_slot.id},
        headers=_auth_header(customers[1]),
    )
    assert rebooked.status_code == 201


def test_owner_lists_bookings_and_updates_status(
    client: TestClient, db_session: Session
) -> None:
    owner, customers, service = _seed_service_and_users(db_session, customer_count=2)
    slot = TimeSlot(
        service_id=service.id,
        starts_at=datetime.now(timezone.utc) + timedelta(days=1),
        capacity=2,
    )
    db_session.add(slot)
    db_session.commit()

    b1 = client.post(
        "/bookings",
        json={"slot_id": slot.id},
        headers=_auth_header(customers[0]),
    ).json()
    b2 = client.post(
        "/bookings",
        json={"slot_id": slot.id},
        headers=_auth_header(customers[1]),
    ).json()

    assert (
        client.get("/owner/bookings", headers=_auth_header(customers[0])).status_code
        == 403
    )

    all_bookings = client.get("/owner/bookings", headers=_auth_header(owner))
    assert all_bookings.status_code == 200
    assert len(all_bookings.json()) == 2

    completed = client.patch(
        f"/owner/bookings/{b1['id']}/status",
        json={"status": "completed"},
        headers=_auth_header(owner),
    )
    assert completed.status_code == 200
    assert completed.json()["status"] == "completed"

    no_show = client.patch(
        f"/owner/bookings/{b2['id']}/status",
        json={"status": "no_show"},
        headers=_auth_header(owner),
    )
    assert no_show.status_code == 200
    assert no_show.json()["status"] == "no_show"

    invalid_transition = client.patch(
        f"/owner/bookings/{b1['id']}/status",
        json={"status": "no_show"},
        headers=_auth_header(owner),
    )
    assert invalid_transition.status_code == 409

    filtered = client.get(
        "/owner/bookings?status=no_show", headers=_auth_header(owner)
    )
    assert filtered.status_code == 200
    assert [b["id"] for b in filtered.json()] == [b2["id"]]

    assert (
        client.patch(
            "/owner/bookings/9999/status",
            json={"status": "completed"},
            headers=_auth_header(owner),
        ).status_code
        == 404
    )


def test_http_concurrent_bookings_never_exceed_capacity(
    app: FastAPI, db_session: Session
) -> None:
    _, customers, service = _seed_service_and_users(db_session, customer_count=8)
    slot = TimeSlot(
        service_id=service.id,
        starts_at=datetime.now(timezone.utc) + timedelta(days=5),
        capacity=1,
    )
    db_session.add(slot)
    db_session.commit()
    slot_id = slot.id

    headers_list = [_auth_header(c) for c in customers]
    barrier = threading.Barrier(len(headers_list))

    def _post_booking(headers: dict[str, str]) -> int:
        with TestClient(app) as tc:
            barrier.wait()
            resp = tc.post("/bookings", json={"slot_id": slot_id}, headers=headers)
            return resp.status_code

    with ThreadPoolExecutor(max_workers=len(headers_list)) as pool:
        statuses = list(pool.map(_post_booking, headers_list))

    assert statuses.count(201) == 1
    assert statuses.count(409) == 7


def test_cancellation_exact_two_hour_boundary_and_rebook(
    db_session: Session,
) -> None:
    _, customers, service = _seed_service_and_users(db_session, customer_count=1)
    now = datetime(2027, 1, 20, 10, 0, tzinfo=timezone.utc)
    slot_start = now + timedelta(hours=2)

    slot = TimeSlot(service_id=service.id, starts_at=slot_start, capacity=1)
    db_session.add(slot)
    db_session.commit()

    booking = booking_service.create_booking(
        db_session,
        user_id=customers[0].id,
        slot_id=slot.id,
        now=now - timedelta(days=1),
    )

    # 1 second inside the 2-hour cutoff must be rejected.
    with pytest.raises(booking_service.CancellationWindowError):
        booking_service.cancel_booking(
            db_session,
            booking_id=booking.id,
            user_id=customers[0].id,
            now=now + timedelta(seconds=1),
        )

    # Exactly 2 hours before start is allowed.
    cancelled = booking_service.cancel_booking(
        db_session,
        booking_id=booking.id,
        user_id=customers[0].id,
        now=now,
    )
    assert cancelled.status == BookingStatus.cancelled

    # Customer can rebook the slot after cancelling.
    rebooked = booking_service.create_booking(
        db_session,
        user_id=customers[0].id,
        slot_id=slot.id,
        now=now,
    )
    assert rebooked.id != booking.id
    assert rebooked.status == BookingStatus.booked

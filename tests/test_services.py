from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.security import create_access_token, hash_password
from app.models import Booking, BookingStatus, Service, TimeSlot, User, UserRole


def _auth_header(user: User) -> dict[str, str]:
    token = create_access_token(subject=user.id, role=user.role.value)
    return {"Authorization": f"Bearer {token}"}


def _create_users(db: Session) -> tuple[User, User]:
    owner = User(
        email="owner@salon.test",
        password_hash=hash_password("ownerpass123"),
        role=UserRole.owner,
    )
    customer = User(
        email="cust@salon.test",
        password_hash=hash_password("custpass123"),
        role=UserRole.customer,
    )
    db.add_all([owner, customer])
    db.commit()
    return owner, customer


def test_owner_creates_service_and_rbac_enforced(
    client: TestClient, db_session: Session
) -> None:
    owner, customer = _create_users(db_session)
    payload = {"name": "Haircut", "duration_minutes": 45, "price": "35.00"}

    assert client.post("/owner/services", json=payload).status_code == 401
    assert (
        client.post(
            "/owner/services", json=payload, headers=_auth_header(customer)
        ).status_code
        == 403
    )

    created = client.post(
        "/owner/services", json=payload, headers=_auth_header(owner)
    )
    assert created.status_code == 201
    body = created.json()
    assert body["name"] == "Haircut"
    assert body["duration_minutes"] == 45
    assert body["price"] == "35.00"
    assert body["active"] is True

    dup = client.post("/owner/services", json=payload, headers=_auth_header(owner))
    assert dup.status_code == 409


def test_list_services_returns_only_active(
    client: TestClient, db_session: Session
) -> None:
    owner, _ = _create_users(db_session)
    client.post(
        "/owner/services",
        json={"name": "Facial", "duration_minutes": 60, "price": "80.00", "active": True},
        headers=_auth_header(owner),
    )
    client.post(
        "/owner/services",
        json={"name": "Old Service", "duration_minutes": 30, "price": "20.00", "active": False},
        headers=_auth_header(owner),
    )

    response = client.get("/services")
    assert response.status_code == 200
    names = [s["name"] for s in response.json()]
    assert names == ["Facial"]


def test_owner_creates_slots_and_validates_errors(
    client: TestClient, db_session: Session
) -> None:
    owner, customer = _create_users(db_session)
    starts_at = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()

    missing_service = client.post(
        "/owner/slots",
        json={"service_id": 999, "starts_at": starts_at, "capacity": 2},
        headers=_auth_header(owner),
    )
    assert missing_service.status_code == 404

    service = client.post(
        "/owner/services",
        json={"name": "Massage", "duration_minutes": 60, "price": "90.00"},
        headers=_auth_header(owner),
    ).json()

    payload = {"service_id": service["id"], "starts_at": starts_at, "capacity": 3}
    assert (
        client.post(
            "/owner/slots", json=payload, headers=_auth_header(customer)
        ).status_code
        == 403
    )

    created = client.post("/owner/slots", json=payload, headers=_auth_header(owner))
    assert created.status_code == 201
    assert created.json()["remaining_capacity"] == 3

    dup = client.post("/owner/slots", json=payload, headers=_auth_header(owner))
    assert dup.status_code == 409

    naive = client.post(
        "/owner/slots",
        json={"service_id": service["id"], "starts_at": "2027-02-01T10:00:00", "capacity": 1},
        headers=_auth_header(owner),
    )
    assert naive.status_code == 422


def test_list_service_slots_filters_and_computes_remaining_capacity(
    client: TestClient, db_session: Session
) -> None:
    owner, customer = _create_users(db_session)
    now = datetime.now(timezone.utc)

    active_svc = Service(name="Checkup", duration_minutes=30, price="50.00", active=True)
    inactive_svc = Service(name="Legacy", duration_minutes=30, price="10.00", active=False)
    db_session.add_all([active_svc, inactive_svc])
    db_session.flush()

    future_open = TimeSlot(
        service_id=active_svc.id,
        starts_at=now + timedelta(days=1),
        capacity=2,
        is_blocked=False,
    )
    future_blocked = TimeSlot(
        service_id=active_svc.id,
        starts_at=now + timedelta(days=2),
        capacity=2,
        is_blocked=True,
    )
    past_open = TimeSlot(
        service_id=active_svc.id,
        starts_at=now - timedelta(days=1),
        capacity=2,
        is_blocked=False,
    )
    db_session.add_all([future_open, future_blocked, past_open])
    db_session.flush()

    # One active booking consumes capacity; one cancelled booking does not.
    db_session.add_all(
        [
            Booking(
                user_id=customer.id,
                service_id=active_svc.id,
                slot_id=future_open.id,
                status=BookingStatus.booked,
            ),
            Booking(
                user_id=customer.id,
                service_id=active_svc.id,
                slot_id=future_open.id,
                status=BookingStatus.cancelled,
            ),
        ]
    )
    db_session.commit()

    assert client.get(f"/services/{inactive_svc.id}/slots").status_code == 404

    resp = client.get(f"/services/{active_svc.id}/slots")
    assert resp.status_code == 200
    slots = resp.json()
    assert len(slots) == 1
    assert slots[0]["id"] == future_open.id
    assert slots[0]["booked_count"] == 1
    assert slots[0]["remaining_capacity"] == 1

    with_past = client.get(f"/services/{active_svc.id}/slots?include_past=true")
    assert len(with_past.json()) == 2

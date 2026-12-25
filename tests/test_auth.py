from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.security import create_access_token, hash_password, verify_password
from app.models.user import User, UserRole


def test_password_hashing_and_verification() -> None:
    hashed = hash_password("S3curePass!")
    assert hashed != "S3curePass!"
    assert hashed.startswith("$2")
    assert verify_password("S3curePass!", hashed) is True
    assert verify_password("WrongPass!", hashed) is False


def test_register_creates_customer_and_hashes_password(
    client: TestClient, db_session: Session
) -> None:
    response = client.post(
        "/auth/register",
        json={"email": "Alice@Example.com", "password": "strongpassword123"},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "alice@example.com"
    assert body["role"] == "customer"
    assert "password_hash" not in body
    assert "password" not in body

    stored = db_session.get(User, body["id"])
    assert stored is not None
    assert stored.password_hash != "strongpassword123"
    assert verify_password("strongpassword123", stored.password_hash)


def test_register_rejects_duplicate_email(client: TestClient) -> None:
    payload = {"email": "dup@example.com", "password": "strongpassword123"}
    assert client.post("/auth/register", json=payload).status_code == 201
    response = client.post("/auth/register", json=payload)
    assert response.status_code == 409


def test_login_and_me_flow(client: TestClient) -> None:
    client.post(
        "/auth/register",
        json={"email": "bob@example.com", "password": "bobpassword123"},
    )

    bad_login = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "wrongpassword"},
    )
    assert bad_login.status_code == 401

    login = client.post(
        "/auth/login",
        json={"email": "bob@example.com", "password": "bobpassword123"},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    assert login.json()["token_type"] == "bearer"

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "bob@example.com"
    assert me.json()["role"] == "customer"


def test_me_rejects_missing_invalid_and_expired_tokens(
    client: TestClient, db_session: Session
) -> None:
    assert client.get("/auth/me").status_code == 401

    bad = client.get("/auth/me", headers={"Authorization": "Bearer not-a-real-jwt"})
    assert bad.status_code == 401

    user = User(
        email="exp@example.com",
        password_hash=hash_password("validpassword123"),
        role=UserRole.customer,
    )
    db_session.add(user)
    db_session.commit()

    expired = create_access_token(
        subject=user.id,
        role=user.role.value,
        expires_delta=timedelta(seconds=-10),
    )
    resp = client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert resp.status_code == 401


def test_require_owner_allows_owner_and_blocks_customer(
    client: TestClient, db_session: Session
) -> None:
    customer = User(
        email="cust@example.com",
        password_hash=hash_password("custpass123"),
        role=UserRole.customer,
    )
    owner = User(
        email="owner@example.com",
        password_hash=hash_password("ownerpass123"),
        role=UserRole.owner,
    )
    db_session.add_all([customer, owner])
    db_session.commit()

    cust_token = create_access_token(customer.id, customer.role.value)
    owner_token = create_access_token(owner.id, owner.role.value)

    assert (
        client.get(
            "/_test/owner-only",
            headers={"Authorization": f"Bearer {cust_token}"},
        ).status_code
        == 403
    )

    ok_resp = client.get(
        "/_test/owner-only",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"owner": "owner@example.com"}


def test_register_ignores_role_escalation_and_validates_inputs(
    client: TestClient,
) -> None:
    resp = client.post(
        "/auth/register",
        json={
            "email": "Sneaky@Example.com",
            "password": "strongpassword123",
            "role": "owner",
        },
    )
    assert resp.status_code == 201
    assert resp.json()["role"] == "customer"

    assert (
        client.post(
            "/auth/register",
            json={"email": "not-an-email", "password": "strongpassword123"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/auth/register",
            json={"email": "short@example.com", "password": "short"},
        ).status_code
        == 422
    )


def test_me_rejects_token_signed_with_wrong_secret(
    client: TestClient, db_session: Session
) -> None:
    from jose import jwt

    user = User(
        email="wrongsig@example.com",
        password_hash=hash_password("validpassword123"),
        role=UserRole.owner,
    )
    db_session.add(user)
    db_session.commit()

    forged = jwt.encode(
        {"sub": str(user.id), "role": "owner"},
        "different-secret-key",
        algorithm="HS256",
    )
    resp = client.get("/auth/me", headers={"Authorization": f"Bearer {forged}"})
    assert resp.status_code == 401

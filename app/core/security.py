from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
from jose import JWTError, jwt

from app.core.config import get_settings

try:
    from passlib.context import CryptContext

    _pwd_context: CryptContext | None = CryptContext(
        schemes=["bcrypt"], deprecated="auto"
    )
except ImportError:
    _pwd_context = None


def _bcrypt_version_major() -> int:
    version = getattr(bcrypt, "__version__", "0")
    try:
        return int(version.split(".", 1)[0])
    except ValueError:
        return 0


def _use_passlib() -> bool:
    # passlib 1.7.4 fails with bcrypt >= 4.1 (removed __about__ and 72-byte self-test bug).
    return _pwd_context is not None and _bcrypt_version_major() < 4


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt (via passlib when compatible)."""
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > 72:
        raise ValueError("Password must not exceed 72 UTF-8 bytes.")

    if _use_passlib() and _pwd_context is not None:
        return _pwd_context.hash(password)

    return bcrypt.hashpw(password_bytes, bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > 72:
        return False

    if _use_passlib() and _pwd_context is not None:
        return _pwd_context.verify(plain_password, password_hash)

    try:
        return bcrypt.checkpw(password_bytes, password_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(
    subject: str | int,
    role: str,
    expires_delta: timedelta | None = None,
) -> str:
    """Create a signed JWT access token."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expire = now + (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload: dict[str, Any] = {
        "sub": str(subject),
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    """Decode and validate a signed JWT access token. Raises JWTError on failure."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
    except JWTError:
        raise
    if "sub" not in payload:
        raise JWTError("Token missing subject claim.")
    return payload

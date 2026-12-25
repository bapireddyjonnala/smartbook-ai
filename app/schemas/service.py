from datetime import datetime, timezone
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ServiceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    duration_minutes: int = Field(gt=0)
    price: Decimal = Field(ge=0, decimal_places=2)
    active: bool = True

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Service name must not be blank.")
        return cleaned


class ServiceUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    duration_minutes: int | None = Field(default=None, gt=0)
    price: Decimal | None = Field(default=None, ge=0, decimal_places=2)
    active: bool | None = None

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Service name must not be blank.")
        return cleaned


class ServiceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    duration_minutes: int
    price: Decimal
    active: bool


class TimeSlotCreate(BaseModel):
    service_id: int = Field(gt=0)
    starts_at: datetime
    capacity: int = Field(gt=0)
    is_blocked: bool = False

    @field_validator("starts_at")
    @classmethod
    def require_timezone_and_normalize_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("starts_at must include a timezone offset (e.g. Z or +00:00).")
        return value.astimezone(timezone.utc)


class TimeSlotUpdate(BaseModel):
    capacity: int | None = Field(default=None, gt=0)
    is_blocked: bool | None = None


class TimeSlotResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    service_id: int
    service_name: str | None = None
    starts_at: datetime
    capacity: int
    is_blocked: bool
    booked_count: int = 0
    remaining_capacity: int = 0

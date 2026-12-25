from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.booking import BookingStatus


class BookingCreate(BaseModel):
    slot_id: int = Field(gt=0)


class BookingStatusUpdate(BaseModel):
    status: Literal["completed", "no_show"]


class BookingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    service_id: int
    slot_id: int
    status: BookingStatus
    created_at: datetime
    cancelled_at: datetime | None = None
    # Enriched metadata for human-readable UIs (backward-compatible optionals)
    customer_email: str | None = None
    service_name: str | None = None
    service_price: Decimal | None = None
    slot_starts_at: datetime | None = None


class RiskFactor(BaseModel):
    feature: str
    label: str
    contribution: float
    direction: Literal["increases_risk", "reduces_risk"]


class NoShowRiskResponse(BaseModel):
    booking_id: int
    no_show_probability: float = Field(ge=0.0, le=1.0)
    risk_level: Literal["low", "medium", "high"]
    recommendation: str = ""
    features: dict[str, Any]
    top_factors: list[RiskFactor] = Field(default_factory=list)
    model_trained_at: str | None = None


class RiskSimulationRequest(BaseModel):
    day_of_week: int = Field(ge=0, le=6)
    hour: int = Field(ge=0, le=23)
    lead_time_days: float = Field(ge=0.0, le=365.0)
    past_no_show_count: int = Field(ge=0, le=100)
    service_type: str = Field(min_length=1, max_length=120)


class RiskSimulationResponse(BaseModel):
    no_show_probability: float = Field(ge=0.0, le=1.0)
    risk_level: Literal["low", "medium", "high"]
    recommendation: str
    features: dict[str, Any]
    top_factors: list[RiskFactor] = Field(default_factory=list)
    model_trained_at: str | None = None

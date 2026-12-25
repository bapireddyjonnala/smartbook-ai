from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.booking import Booking
from app.models.user import User
from app.schemas.booking import BookingCreate, BookingResponse
from app.services import booking_service
from app.services.booking_service import (
    BookingNotFoundError,
    CancellationForbiddenError,
    CancellationWindowError,
    DuplicateBookingError,
    SlotFullError,
    SlotNotFoundError,
    SlotUnavailableError,
)

router = APIRouter(prefix="/bookings", tags=["bookings"])


@router.post("", response_model=BookingResponse, status_code=status.HTTP_201_CREATED)
def book_slot(
    payload: BookingCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Booking:
    """Create a booking for the authenticated customer."""
    try:
        return booking_service.create_booking(
            db,
            user_id=current_user.id,
            slot_id=payload.slot_id,
        )
    except SlotNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except (SlotUnavailableError, SlotFullError, DuplicateBookingError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))


@router.get("/me", response_model=list[BookingResponse])
def my_bookings(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[BookingResponse]:
    """List bookings owned by the authenticated customer."""
    rows = booking_service.list_user_bookings(db, user_id=current_user.id)
    return [BookingResponse(**booking_service.serialize_booking(b)) for b in rows]


@router.post("/{booking_id}/cancel", response_model=BookingResponse)
def cancel_my_booking(
    booking_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Booking:
    """Cancel the authenticated customer's booking (at least 2 hours before start)."""
    try:
        return booking_service.cancel_booking(
            db,
            booking_id=booking_id,
            user_id=current_user.id,
        )
    except BookingNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except CancellationForbiddenError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    except (CancellationWindowError, SlotNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))

import logging

from app.models.booking import Booking

logger = logging.getLogger(__name__)


def send_booking_confirmation(booking: Booking) -> None:
    """Stub notification hook emitting a structured log entry."""
    logger.info(
        "Booking confirmation notification queued",
        extra={
            "event": "booking_confirmed",
            "booking_id": booking.id,
            "user_id": booking.user_id,
            "slot_id": booking.slot_id,
        },
    )


def send_booking_cancellation(booking: Booking) -> None:
    """Stub notification hook emitting a structured log entry."""
    logger.info(
        "Booking cancellation notification queued",
        extra={
            "event": "booking_cancelled",
            "booking_id": booking.id,
            "user_id": booking.user_id,
            "slot_id": booking.slot_id,
        },
    )

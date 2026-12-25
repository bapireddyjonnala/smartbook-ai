import asyncio
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.services.events import event_bus, format_sse

router = APIRouter(prefix="/events", tags=["realtime"])

_HEARTBEAT_SECONDS = 15.0


@router.get("/recent")
def get_recent_events() -> dict:
    """Return recent non-PII live activity events and current connected viewer count."""
    return {
        "viewers": event_bus.subscriber_count,
        "events": event_bus.get_recent_events(),
    }


@router.get("/stream")
async def stream_events(request: Request) -> StreamingResponse:
    """Stream real-time booking/slot/model events via Server-Sent Events (SSE)."""
    event_bus.bind_loop(asyncio.get_running_loop())
    queue = event_bus.subscribe()

    async def _generator() -> AsyncGenerator[str, None]:
        try:
            welcome = {
                "type": "connected",
                "timestamp": "",
                "data": {"viewers": event_bus.subscriber_count},
            }
            yield format_sse(welcome)

            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(
                        queue.get(), timeout=_HEARTBEAT_SECONDS
                    )
                    yield format_sse(event)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            event_bus.unsubscribe(queue)

    return StreamingResponse(
        _generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

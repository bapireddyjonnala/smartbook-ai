import asyncio
from datetime import datetime, timezone
import json
import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)


class RealtimeEventBus:
    """In-process pub/sub fanout for Server-Sent Events (SSE).

    Thread-safe: sync FastAPI worker threads can publish via `publish_sync()`.
    """

    def __init__(self, max_queue_size: int = 100) -> None:
        self._max_queue_size = max_queue_size
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._recent_events: list[dict[str, Any]] = []
        self._max_recent = 25

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def get_recent_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent_events)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
            maxsize=self._max_queue_size
        )
        with self._lock:
            self._subscribers.add(queue)
            count = len(self._subscribers)
        self._dispatch_to_all(
            self._build_event("presence.updated", {"viewers": count}),
            record=False,
        )
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard(queue)
            count = len(self._subscribers)
        self._dispatch_to_all(
            self._build_event("presence.updated", {"viewers": count}),
            record=False,
        )

    def _build_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": payload,
        }

    def _enqueue_nowait(
        self, queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]
    ) -> None:
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            try:
                queue.get_nowait()
                queue.put_nowait(event)
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass

    def _dispatch_to_all(self, event: dict[str, Any], *, record: bool = True) -> None:
        with self._lock:
            if record:
                self._recent_events.insert(0, event)
                self._recent_events = self._recent_events[: self._max_recent]
            targets = list(self._subscribers)
            loop = self._loop

        if not targets:
            return

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is not None and (loop is None or running_loop is loop):
            for q in targets:
                self._enqueue_nowait(q, event)
        elif loop is not None and not loop.is_closed():
            for q in targets:
                loop.call_soon_threadsafe(self._enqueue_nowait, q, event)

    def publish_sync(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Publish an event safely from sync route handlers or service functions."""
        event = self._build_event(event_type, payload)
        self._dispatch_to_all(event, record=True)
        logger.info(
            "Realtime event published",
            extra={"event_type": event_type, "viewers": self.subscriber_count},
        )
        return event


def format_sse(event: dict[str, Any]) -> str:
    """Serialize an event dict into the Server-Sent Events wire format."""
    body = json.dumps(event, default=str)
    return f"event: {event['type']}\ndata: {body}\n\n"


event_bus = RealtimeEventBus()

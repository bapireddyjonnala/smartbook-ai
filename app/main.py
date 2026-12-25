import logging
import os
from pathlib import Path
import time
from typing import Callable
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import auth as auth_routes
from app.api.routes import bookings as bookings_routes
from app.api.routes import events as events_routes
from app.api.routes import owner as owner_routes
from app.api.routes import services as services_routes
from app.api.routes import ui as ui_routes
from app.core.logging import configure_logging
from app.db.session import check_db_connection
from app.ml.predict import is_model_available

_STATIC_DIR = Path(__file__).resolve().parent / "static"

logger = logging.getLogger(__name__)


def get_db_health_checker() -> Callable[[], bool]:
    """Dependency returning the callable used to probe DB connectivity."""
    return check_db_connection


def create_app() -> FastAPI:
    configure_logging(os.getenv("LOG_LEVEL", "INFO"))

    application = FastAPI(
        title=os.getenv("APP_NAME", "booking-app"),
        version="0.2.0",
    )

    @application.middleware("http")
    async def request_context_and_security_headers(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

        logger.info(
            "HTTP request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @application.get("/health", tags=["health"])
    def health_check(
        checker: Callable[[], bool] = Depends(get_db_health_checker),
    ) -> JSONResponse:
        db_ok = checker()
        status_code = 200 if db_ok else 503
        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ok" if db_ok else "degraded",
                "database": "ok" if db_ok else "unreachable",
            },
        )

    @application.get("/health/details", tags=["health"])
    def health_details(
        checker: Callable[[], bool] = Depends(get_db_health_checker),
    ) -> JSONResponse:
        db_ok = checker()
        model_ok = is_model_available()
        status_code = 200 if db_ok else 503
        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ok" if db_ok else "degraded",
                "version": "0.2.0",
                "database": "ok" if db_ok else "unreachable",
                "ml_model": "ready" if model_ok else "not_trained",
            },
        )

    application.mount(
        "/static", StaticFiles(directory=str(_STATIC_DIR)), name="static"
    )

    application.include_router(ui_routes.router)
    application.include_router(events_routes.router)
    application.include_router(auth_routes.router)
    application.include_router(services_routes.router)
    application.include_router(bookings_routes.router)
    application.include_router(owner_routes.router)

    return application


app = create_app()

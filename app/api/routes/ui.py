from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

_TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

router = APIRouter(include_in_schema=False)


@router.get("/", response_class=HTMLResponse)
def booking_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html")


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "auth.html")


@router.get("/my-bookings", response_class=HTMLResponse)
def my_bookings_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "my_bookings.html")


@router.get("/owner", response_class=HTMLResponse)
def owner_dashboard_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "owner.html")

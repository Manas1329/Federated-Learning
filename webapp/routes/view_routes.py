import os
from fastapi import APIRouter, Depends, Request, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from pathlib import Path
from inspect import signature

from ..database.connection import get_db
from ..core.dependencies import get_current_user_from_cookie
from ..models.db_models import User, UserRole


BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
_TEMPLATE_RESPONSE_TAKES_REQUEST = "request" in signature(templates.TemplateResponse).parameters

router = APIRouter(tags=["Views"])


def _template_response(request: Request, name: str, context: dict):
    template_context = {**context, "request": request}
    if _TEMPLATE_RESPONSE_TAKES_REQUEST:
        return templates.TemplateResponse(request=request, name=name, context=template_context)
    return templates.TemplateResponse(name, template_context)


def _ensure_role(current_user, required_role: str):
    if not current_user:
        return False
    if required_role == "admin" and current_user.role != UserRole.ADMIN:
        return False
    if required_role == "hospital" and current_user.role != UserRole.HOSPITAL:
        return False
    return True


@router.get("/", response_class=HTMLResponse)
async def root(request: Request, current_user: User = Depends(get_current_user_from_cookie)):
    frontend_url = os.getenv("FRONTEND_URL", "").strip()
    if not frontend_url:
        frontend_url = str(request.url.replace(port=5173, path="/", query="", fragment=""))
    return RedirectResponse(url=frontend_url)


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, current_user: User = Depends(get_current_user_from_cookie)):
    if current_user:
        if current_user.role == UserRole.ADMIN:
            return RedirectResponse(url="/admin/dashboard")
        return RedirectResponse(url="/hospital/dashboard")
    return _template_response(request, "login.html", {})


@router.get("/admin")
async def admin_base():
    return RedirectResponse(url="/admin/dashboard")


@router.get("/admin/dashboard", response_class=HTMLResponse)
async def admin_dashboard(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_dashboard.html", {
        "user": current_user,
        "current_datetime": getattr(request.state, "current_datetime", "")
    })


@router.get("/admin/hospitals", response_class=HTMLResponse)
async def admin_hospitals(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_hospitals.html", {
        "user": current_user
    })


@router.get("/admin/global-model", response_class=HTMLResponse)
async def admin_global_model(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_global_model.html", {
        "user": current_user
    })


@router.get("/admin/training", response_class=HTMLResponse)
async def admin_training(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_training.html", {
        "user": current_user
    })


@router.get("/admin/trust", response_class=HTMLResponse)
async def admin_trust(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_trust.html", {
        "user": current_user
    })


@router.get("/admin/unlearning", response_class=HTMLResponse)
async def admin_unlearning(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_unlearning.html", {
        "user": current_user
    })


@router.get("/admin/audit", response_class=HTMLResponse)
async def admin_audit(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_audit.html", {
        "user": current_user
    })


@router.get("/admin/settings", response_class=HTMLResponse)
async def admin_settings(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_settings.html", {
        "user": current_user
    })


@router.get("/admin/operations", response_class=HTMLResponse)
async def admin_operations(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_operations.html", {
        "user": current_user
    })


@router.get("/admin/outputs", response_class=HTMLResponse)
async def admin_outputs(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_outputs.html", {
        "user": current_user
    })


@router.get("/admin/experiments", response_class=HTMLResponse)
async def admin_experiments(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "admin"):
        return RedirectResponse(url="/login")
    return _template_response(request, "admin_experiments.html", {
        "user": current_user
    })


@router.get("/hospital")
async def hospital_base():
    return RedirectResponse(url="/hospital/dashboard")


@router.get("/hospital/dashboard", response_class=HTMLResponse)
async def hospital_dashboard(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "hospital"):
        return RedirectResponse(url="/login")
    return _template_response(request, "hospital_dashboard.html", {
        "user": current_user
    })


@router.get("/hospital/training", response_class=HTMLResponse)
async def hospital_training(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "hospital"):
        return RedirectResponse(url="/login")
    return _template_response(request, "hospital_training.html", {
        "user": current_user
    })


@router.get("/hospital/performance", response_class=HTMLResponse)
async def hospital_performance(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "hospital"):
        return RedirectResponse(url="/login")
    return _template_response(request, "hospital_performance.html", {
        "user": current_user
    })


@router.get("/hospital/privacy", response_class=HTMLResponse)
async def hospital_privacy(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "hospital"):
        return RedirectResponse(url="/login")
    return _template_response(request, "hospital_privacy.html", {
        "user": current_user
    })


@router.get("/hospital/unlearning", response_class=HTMLResponse)
async def hospital_unlearning(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "hospital"):
        return RedirectResponse(url="/login")
    return _template_response(request, "hospital_unlearning.html", {
        "user": current_user
    })


@router.get("/hospital/activity", response_class=HTMLResponse)
async def hospital_activity(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "hospital"):
        return RedirectResponse(url="/login")
    return _template_response(request, "hospital_activity.html", {
        "user": current_user
    })


@router.get("/hospital/settings", response_class=HTMLResponse)
async def hospital_settings(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "hospital"):
        return RedirectResponse(url="/login")
    return _template_response(request, "hospital_settings.html", {
        "user": current_user
    })


@router.get("/hospital/outputs", response_class=HTMLResponse)
async def hospital_outputs(
    request: Request,
    current_user: User = Depends(get_current_user_from_cookie)
):
    if not _ensure_role(current_user, "hospital"):
        return RedirectResponse(url="/login")
    return _template_response(request, "hospital_outputs.html", {
        "user": current_user
    })

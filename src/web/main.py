"""The web app: uvicorn src.web.main:app --reload"""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.datastructures import FormData

from src.diseases.intake import parse_patient
from src.diseases.registry import DEFAULT_SERVICES, SERVICES, assess, warm_up
from src.web.forms import field_errors, form_view, parse_form, pending, results_view
from src.web.presets import NOTICE, presets

WEB_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=WEB_DIR / "templates")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load every model and schema, and run SHAP once, before the first request."""
    warm_up()
    for preset in presets().values():
        assess(preset.patient, preset.services)
    yield


# The built-in /docs pages load from a CDN, so they are off: the app works offline.
app = FastAPI(title="MLA ensemble decision support", lifespan=lifespan,
              docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


def _is_htmx(request: Request) -> bool:
    return request.headers.get("HX-Request") == "true"


def _page(request: Request, values=None, selected=DEFAULT_SERVICES, status_code=200, **context):
    context = {"form": form_view(values or {}, selected), "presets": presets().values(),
               "preset": None, "results": None, "errors": None, "notice": NOTICE, **context}
    return templates.TemplateResponse(request, "index.html", context, status_code=status_code)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return _page(request)


@app.get("/preset/{name}", response_class=HTMLResponse)
def preset(request: Request, name: str):
    chosen = presets().get(name)
    if chosen is None:
        raise HTTPException(404, f"Unknown preset: {name}")
    if not _is_htmx(request):
        return _page(request, chosen.patient, chosen.services, preset=chosen)
    return templates.TemplateResponse(request, "partials/preset.html", {
        "form": form_view(chosen.patient, chosen.services), "preset": chosen, "notice": NOTICE})


async def _form(request: Request) -> FormData:
    return await request.form()


def _run(patient: dict, selected: list) -> tuple:
    """(status code, template context) for one submission."""
    errors = field_errors(patient)
    if errors:
        return 422, {"errors": {"title": "Check the highlighted values", "items": errors}}
    if not any(value is not None for value in patient.values()):
        return 422, {"errors": {"title": "No patient data entered", "items": [],
                                "hint": "Fill in the patient profile or load an example."}}
    if not selected:
        return 422, {"errors": {"title": "No service selected", "items": [],
                                "hint": "Tick at least one disease service."}}
    try:
        start = time.perf_counter()
        results = assess(patient, selected, explain=True)
        elapsed = (time.perf_counter() - start) * 1000
        return 200, {"results": results_view(results, parse_patient(patient), elapsed)}
    except ValueError as error:
        return 422, {"errors": {"title": "These values cannot be assessed", "items": [],
                                "hint": str(error)}}
    except Exception:
        log.exception("Assessment failed")
        return 500, {"errors": {"title": "The assessment failed", "items": [],
                                "hint": "The server log has the details."}}


# Plain def: the models and SHAP are CPU-bound, so this runs in the thread pool.
@app.post("/assess", response_class=HTMLResponse)
def run_assessment(request: Request, form: FormData = Depends(_form)):
    patient, selected = parse_form(form)
    status, context = _run(patient, selected)
    if _is_htmx(request):
        context = {"results": None, "errors": None, **context}
        return templates.TemplateResponse(request, "partials/results.html", context,
                                          status_code=status)
    return _page(request, patient, selected, status_code=status, **context)


@app.get("/health")
def health():
    services = {s: "pending_model" if pending(s) else "ready" for s in SERVICES}
    counts = {state: list(services.values()).count(state) for state in ("ready", "pending_model")}
    return {"status": "ok", "services": services, "counts": {**counts, "total": len(services)}}

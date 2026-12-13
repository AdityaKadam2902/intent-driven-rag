from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.cache.metrics import get_cache_metrics
from app.cache.redis_client import get_redis_breaker_state, get_redis_client
from app.database.postgres import get_db_breaker_state, ping_db
from app.llm.gemini import get_breaker_state as get_gemini_breaker_state
from app.logging import configure_json_logging
from app.observability.metrics import render_prometheus
from web.app.admin.routes import router as admin_router
from web.app.auth.routes import router as auth_router
from web.app.auth.users import ensure_seed_admin
from web.app.chat.feedback import feedback_summary
from web.app.chat.routes import router as chat_router
from web.app.config import get_settings
from web.app.dashboard.routes import router as dashboard_router
from web.app.db import close_pool
from web.app.dependencies import RedirectToLogin
from web.app.documents.routes import router as documents_router
from web.app.observability import ObservabilityMiddleware
from web.app.security import SecurityHeadersMiddleware

logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_json_logging()
    ensure_seed_admin(settings.APP_USERNAME, settings.APP_PASSWORD)
    if settings.APP_ENV.lower() == "production" and not settings.SESSION_HTTPS_ONLY:
        logger.warning(
            "APP_ENV=production: forcing Secure session cookies and HSTS. "
            "Set SESSION_HTTPS_ONLY=true to silence this warning."
        )
    yield
    close_pool()


app = FastAPI(title=settings.APP_BRAND_NAME, lifespan=lifespan)

app.add_middleware(
    SessionMiddleware,
    secret_key=settings.SECRET_KEY,
    session_cookie=settings.SESSION_COOKIE_NAME,
    max_age=settings.SESSION_MAX_AGE_SECONDS,
    same_site="lax",
    https_only=settings.SESSION_HTTPS_ONLY or settings.APP_ENV.lower() == "production",
)

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(ObservabilityMiddleware)

app.mount("/static", StaticFiles(directory="web/app/static"), name="static")


@app.exception_handler(RedirectToLogin)
def redirect_to_login(request: Request, exc: RedirectToLogin):
    return RedirectResponse(url="/login", status_code=303)


@app.get("/health")
def health():
    return {"status": "ok", "service": settings.APP_BRAND_NAME}


def _check_redis_bounded(timeout_seconds: float = 1.5) -> str:
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(lambda: get_redis_client().ping())
    try:
        return "ok" if future.result(timeout=timeout_seconds) else "unavailable"
    except (FuturesTimeoutError, Exception):
        return "unavailable"
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


@app.get("/ready")
def ready():
    db_ok = False
    try:
        db_ok = ping_db()
    except Exception as exc:
        logger.warning("Readiness DB ping failed: %s", exc)

    redis_status = _check_redis_bounded()

    payload = {
        "status": "ready" if db_ok else "not_ready",
        "dependencies": {
            "postgres": "ok" if db_ok else "unavailable",
            "redis": redis_status,
        },
        "circuit_breakers": {
            "gemini": get_gemini_breaker_state(),
            "postgres": get_db_breaker_state(),
            "redis": get_redis_breaker_state(),
        },
    }
    return JSONResponse(payload, status_code=200 if db_ok else 503)


_BREAKER_STATE_MAP = {"CLOSED": 0, "HALF_OPEN": 1, "OPEN": 2}


@app.get("/metrics")
def metrics():
    snap = get_cache_metrics().snapshot()
    fb = feedback_summary()
    breakers = {
        "gemini": get_gemini_breaker_state(),
        "postgres": get_db_breaker_state(),
        "redis": get_redis_breaker_state(),
    }
    lines = [
        "# HELP veripolicy_cache_hits_total Total L0 and L1 cache hits",
        "# TYPE veripolicy_cache_hits_total counter",
        f'veripolicy_cache_hits_total{{layer="l0"}} {snap.get("l0_hits", 0)}',
        f'veripolicy_cache_hits_total{{layer="l1"}} {snap.get("l1_hits", 0)}',
        "# HELP veripolicy_cache_misses_total Total semantic cache misses",
        "# TYPE veripolicy_cache_misses_total counter",
        f'veripolicy_cache_misses_total {snap.get("misses", 0)}',
        "# HELP veripolicy_cache_hit_ratio Current cache hit ratio (0..1)",
        "# TYPE veripolicy_cache_hit_ratio gauge",
        f'veripolicy_cache_hit_ratio {snap.get("hit_rate", 0.0)}',
        "# HELP veripolicy_llm_calls_saved_total Estimated LLM calls saved by caching",
        "# TYPE veripolicy_llm_calls_saved_total counter",
        f'veripolicy_llm_calls_saved_total {snap.get("estimated_llm_calls_saved", 0)}',
        "# HELP veripolicy_feedback_total User feedback counts by rating",
        "# TYPE veripolicy_feedback_total counter",
        f'veripolicy_feedback_total{{rating="up"}} {fb.get("up", 0)}',
        f'veripolicy_feedback_total{{rating="down"}} {fb.get("down", 0)}',
        "# HELP veripolicy_circuit_breaker_state Circuit breaker state (0=CLOSED,1=HALF_OPEN,2=OPEN)",
        "# TYPE veripolicy_circuit_breaker_state gauge",
    ]
    for name, state_info in breakers.items():
        raw_state = (state_info.get("state") if isinstance(state_info, dict) else str(state_info)).upper()
        val = _BREAKER_STATE_MAP.get(raw_state, -1)
        lines.append(f'veripolicy_circuit_breaker_state{{breaker="{name}"}} {val}')

    extra = render_prometheus()
    if extra:
        lines.append(extra)

    return PlainTextResponse("\n".join(lines).rstrip() + "\n", media_type="text/plain; version=0.0.4")


app.include_router(auth_router)
app.include_router(dashboard_router)
app.include_router(chat_router)
app.include_router(documents_router)
app.include_router(admin_router)

import secrets
import uuid

from starlette.requests import Request

USER_KEY = "user_id"
ROLE_KEY = "user_role"
CHAT_SESSION_KEY = "chat_session_id"


def log_in(request: Request, user_id: str, user_role: str = "admin") -> None:
    request.session[USER_KEY] = user_id
    request.session[ROLE_KEY] = user_role
    request.session["csrf_token"] = secrets.token_urlsafe(32)
    request.session.setdefault(CHAT_SESSION_KEY, str(uuid.uuid4()))


def log_out(request: Request) -> None:
    request.session.clear()


def current_user(request: Request) -> str | None:
    return request.session.get(USER_KEY)


def current_role(request: Request) -> str:
    return request.session.get(ROLE_KEY) or "employee"


def is_authenticated(request: Request) -> bool:
    return current_user(request) is not None


def chat_session_id(request: Request) -> str:
    if CHAT_SESSION_KEY not in request.session:
        request.session[CHAT_SESSION_KEY] = str(uuid.uuid4())
    return request.session[CHAT_SESSION_KEY]

import os
import re

import bleach
import markdown as md
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from web.app.auth.csrf import get_csrf_token
from web.app.auth.session import current_role
from web.app.config import get_settings

_ALLOWED_TAGS = ["p", "strong", "em", "ul", "ol", "li", "br", "code", "pre", "a"]
_ALLOWED_ATTRS = {"a": ["href", "title", "rel", "class", "data-cite"]}
_CITATION_LINK_RE = re.compile(r"\[(F?\d+)\]")


def render_markdown(text: str) -> Markup:
    if not text:
        return Markup("")
    html = md.markdown(text, extensions=["extra", "nl2br"])
    clean = bleach.clean(html, tags=_ALLOWED_TAGS, attributes=_ALLOWED_ATTRS)
    linked = _CITATION_LINK_RE.sub(
        r'<a href="#cite-\1" class="cite-pill" data-cite="\1">[\1]</a>',
        clean,
    )
    return Markup(linked)


def _resolve_brand_name() -> str:
    try:
        return get_settings().APP_BRAND_NAME
    except Exception:
        return os.getenv("APP_BRAND_NAME", "VeriPolicy AI")


def highlight_span(excerpt: str, matched_span: str | None = None) -> Markup:
    """Escapes source excerpt HTML and wraps any exact matched_span in <mark class='cite-match'>."""
    raw = excerpt or ""
    if not raw:
        return Markup("")
    escaped_excerpt = str(escape(raw))
    if not matched_span:
        return Markup(escaped_excerpt)
    escaped_span = str(escape(matched_span.strip()))
    if escaped_span and escaped_span in escaped_excerpt:
        highlighted = escaped_excerpt.replace(
            escaped_span,
            f'<mark class="cite-match">{escaped_span}</mark>',
            1,
        )
        return Markup(highlighted)
    return Markup(escaped_excerpt)


templates = Jinja2Templates(directory="web/app/templates")
templates.env.filters["render_markdown"] = render_markdown
templates.env.filters["highlight_span"] = highlight_span
templates.env.globals["brand_name"] = _resolve_brand_name()
templates.env.globals["csrf_token"] = get_csrf_token
templates.env.globals["current_role"] = current_role

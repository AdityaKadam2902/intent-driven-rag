import re

import bleach
import markdown as md
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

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


templates = Jinja2Templates(directory="web/app/templates")
templates.env.filters["render_markdown"] = render_markdown
templates.env.globals["brand_name"] = get_settings().APP_BRAND_NAME
templates.env.globals["csrf_token"] = get_csrf_token
templates.env.globals["current_role"] = current_role

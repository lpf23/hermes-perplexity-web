"""Perplexity Search & Context as a Hermes web backend, provider name ``plexity``.

- ``search``: ``POST https://api.perplexity.ai/search`` with ``{"query", "max_results",
  "search_type", "max_tokens_per_page"}``. ``PLEXITY_SEARCH_TYPE`` picks ``fast`` (the default) or
  ``web``.
- ``extract``: ``POST https://api.perplexity.ai/v1/context`` with ``{"urls", "formats",
  "timeout_ms"}``, in batches sized by ``PLEXITY_CONTEXT_TIER`` (default 0: 10 URLs a request, one
  request start a second). Each URL gets its own status; temporary failures are retried once in a
  follow-up batch.

``PERPLEXITY_API_KEY`` and the settings are read through Hermes' secret scope, so each profile has
its own. Retries and the time budget are those of hermes-deepseek-web 0.2.0 by Adolanium, which
this plugin is derived from. The HTTP clients never store a cookie.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import re
import time
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any, Callable, Union
from urllib.parse import urlsplit

import httpx

from agent.secret_scope import get_secret
from agent.web_search_provider import WebSearchProvider

logger = logging.getLogger(__name__)

VERSION = "0.1.0"
KEY_ENV = "PERPLEXITY_API_KEY"
KEY_URL = "https://console.perplexity.ai/project/keys"
TOP_UP_URL = "https://console.perplexity.ai"
STATUS_URL = "https://status.perplexity.com/"
SEARCH_URL = "https://api.perplexity.ai/search"
CONTEXT_URL = "https://api.perplexity.ai/v1/context"

# HTTP timeout of one attempt. /v1/context is also sent a timeout_ms that ends before it.
TIMEOUT = 60.0
# Perplexity returns at most 20 web results (more only for people search).
SEARCH_LIMIT_MAX = 20
SEARCH_TYPE_ENV = "PLEXITY_SEARCH_TYPE"
# "fast" costs $1 per 1,000 searches and "web" $5; both answer in the same format.
SEARCH_TYPES = ("fast", "web")
# Caps each result's snippet at about 1,100 characters; without it five results run to several
# thousand. Perplexity ignores unknown fields on /search, so a misspelling here fails silently.
SNIPPET_TOKENS = 256
# Perplexity's limit; a longer query would only come back as a 400.
SEARCH_QUERY_MAX = 8192
SEARCH_LIMIT_DEFAULT = 5
URL_MAX = 8192
CONTEXT_TIER_ENV = "PLEXITY_CONTEXT_TIER"
# Context API limits by Perplexity usage tier: (URLs per request, requests a second). Too many URLs
# is a 400, not a 429, so the batch size has to be right from the start.
CONTEXT_TIERS = {0: (10, 1), 1: (15, 3), 2: (15, 3), 3: (15, 3), 4: (25, 5), 5: (25, 5)}
# Added to the gap between request starts, so network jitter can't put two in one rate window.
PACE_MARGIN = 0.1
# The timeout_ms sent to /v1/context ends this long before the attempt's HTTP timeout, so Perplexity
# answers (marking slow pages crawl_timeout) before httpx gives up on the whole batch.
TIMEOUT_MARGIN = 3.0
TIMEOUT_MS_RANGE = (1_000, 120_000)
# Per-URL statuses worth one more try, in a follow-up batch of just those URLs.
TRANSIENT_STATUSES = frozenset({"crawl_timeout", "transient_error", "internal_error"})
# The page metadata copied into a document; Perplexity sends dozens of page meta tags besides.
METADATA_KEYS = ("source_url", "published_date", "origin", "fetched_at", "language")
TITLE_MAX = 200
# A date at the start of a metadata value: the only part copied into the page's dates line.
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Retry 408, 429 and 5xx after waiting (504 only once); other 4xx need a changed request.
MAX_RETRIES = 2
RETRY_DELAYS = (1.0, 3.0)
RETRY_AFTER_MAX = 10.0
# Hermes cancels an extract() call that runs past web.extract_timeout (120 s by default) and
# replaces every page in it with a timeout error, even pages already fetched. All attempts in one
# call, waits included, end within this budget so the call always returns first.
CALL_BUDGET = 100.0
# A retry is skipped when less time than this would be left for it.
MIN_ATTEMPT_TIME = 5.0
# How often a wait checks whether the user stopped the agent.
_POLL = 0.25
# These failures happen before Perplexity receives the request, so sending it again is safe.
_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
_MESSAGE_MAX = 300

_BASE_HEADERS = {
    "Accept": "application/json",
    "User-Agent": f"hermes-perplexity-web/{VERSION}",
}

MISSING_KEY = f"Perplexity search and extract require {KEY_ENV}. Get a key at {KEY_URL} and set it with `hermes tools`."

NO_CONTENT = "Perplexity returned no content for this page."
NO_RESULT = "Perplexity returned no result for this URL."

# What each per-URL ``status.type`` means for the agent. ``crawl_failed`` with the site's own HTTP
# status is reported as ``HTTP <code> from origin``, the form Hermes reads as the page's answer.
_STATUS_ERRORS = {
    "invalid_url": "Perplexity says this is not a valid http(s) URL.",
    "blocked": "This site blocks Perplexity's page fetcher. Try another extract backend.",
    "bot_challenge": "This site answered Perplexity's page fetcher with a bot check. Try another extract backend.",
    "no_text": "The page has no readable text.",
    "no_content": "The page has no readable text.",
    "crawl_failed": "Perplexity could not fetch the page.",
    "persistent_error": "Perplexity could not fetch the page.",
    "crawl_timeout": "The page took too long to load. Try again later.",
    "transient_error": "Perplexity could not fetch the page just now. Try again later.",
    "internal_error": "Perplexity could not fetch the page just now. Try again later.",
}

# What one attempt produced: Perplexity's response, or the transport error that stopped it.
Outcome = Union[httpx.Response, httpx.HTTPError]


class PlexityError(Exception):
    """A failure whose message is safe to hand to the model."""


def _api_key() -> str:
    return (get_secret(KEY_ENV, "") or "").strip()


def _search_type() -> str:
    value = (get_secret(SEARCH_TYPE_ENV, "") or "").strip().lower()
    if not value:
        return SEARCH_TYPES[0]
    if value not in SEARCH_TYPES:
        logger.warning("%s=%r is not one of %s; using %s", SEARCH_TYPE_ENV, value,
                       ", ".join(SEARCH_TYPES), SEARCH_TYPES[0])
        return SEARCH_TYPES[0]
    return value


def _context_tier() -> int:
    value = (get_secret(CONTEXT_TIER_ENV, "") or "").strip()
    if not value:
        return 0
    try:
        tier = int(value)
    except ValueError:
        tier = -1
    if tier not in CONTEXT_TIERS:
        logger.warning("%s=%r is not a tier from 0 to 5; using 0", CONTEXT_TIER_ENV, value)
        return 0
    return tier


def _limit(value: Any) -> int:
    """The result count to ask for: 1-20, with 0, ``None`` or anything that isn't a number meaning 5."""
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        count = 0
    return max(1, min(count or SEARCH_LIMIT_DEFAULT, SEARCH_LIMIT_MAX))


def _headers(api_key: str) -> dict[str, str]:
    return {**_BASE_HEADERS, "Authorization": f"Bearer {api_key}"}


def _client_options() -> dict[str, Any]:
    """Keyword arguments for every ``httpx`` client. The API sets Cloudflare cookies; the jar
    refuses them all, so nothing ties one request to the next."""
    return {"timeout": TIMEOUT, "cookies": CookieJar(policy=DefaultCookiePolicy(allowed_domains=[]))}


def _interrupted() -> bool:
    """True when the user stopped the agent (``/stop``) while this call was running."""
    try:
        from tools.context import is_interrupted
    except ImportError:
        return False
    return is_interrupted()


def _error(response: httpx.Response) -> dict[str, Any]:
    """The ``error`` object of a Perplexity error body, or ``{}``."""
    try:
        body = response.json()
    except ValueError:
        return {}
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else {}


def _message(response: httpx.Response) -> str:
    """Perplexity's own error text, shortened: ``error.message``, or ``detail[0].msg`` in the
    422 validation shape."""
    message = _error(response).get("message")
    if not message:
        try:
            body = response.json()
        except ValueError:
            return ""
        detail = body.get("detail") if isinstance(body, dict) else None
        first = detail[0] if isinstance(detail, list) and detail else None
        message = first.get("msg") if isinstance(first, dict) else ""
    return str(message or "").strip()[:_MESSAGE_MAX]


def _status_error(response: httpx.Response, kind: str, attempts: int = 1) -> PlexityError:
    """``kind`` is ``"search"`` or ``"extract"``; ``attempts`` counts the tries already made, so the
    agent knows retrying straight away is pointless."""
    code = response.status_code
    error = _error(response)
    tried = f"Tried {attempts} times." if attempts > 1 else ""
    later = f"Try again later or check {STATUS_URL}."
    if code == 400:
        param = str(error.get("param") or "")[:_MESSAGE_MAX]
        hints = ["This is a bug in the plugin.", f"Parameter: {param}." if param else ""]
    elif code == 401 and error.get("type") == "insufficient_quota":
        hints = [f"The Perplexity account is out of credit; top up at {TOP_UP_URL}."]
    elif code == 401:
        hints = [f"Check {KEY_ENV}."]
    elif code == 403:
        api = "Search" if kind == "search" else "Context"
        hints = [f"This key cannot use the {api} API."]
    elif code == 429 and kind == "search":
        hints = ["Rate limit reached (50 search query units a second).", tried,
                 "Wait a little before searching again."]
    elif code == 429:
        hints = ["Rate limit reached (extract requests a second are limited by usage tier: 1 at tier 0).",
                 tried, "Wait a little before trying again."]
    elif code == 504 and kind == "extract":
        hints = [tried, "Send fewer URLs at once."]
    elif code == 408 or code >= 500:
        hints = [tried, later]
    else:
        hints = []
    parts = [f"Perplexity returned HTTP {code}.", *hints, _message(response)]
    return PlexityError(" ".join(part for part in parts if part))


def _retryable(response: httpx.Response) -> bool:
    code = response.status_code
    return code in (408, 429) or code >= 500


def _number(header: str) -> float | None:
    """A header's value as a finite number, or ``None``."""
    try:
        value = float(header.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    """Seconds to wait before retry number ``attempt + 1``, at most ``RETRY_AFTER_MAX`` when a
    header sets it: ``Retry-After`` in seconds; else, on a 429, the time left until
    ``x-ratelimit-reset`` (a Unix timestamp); else the fixed wait from ``RETRY_DELAYS``."""
    seconds = _number(response.headers.get("retry-after", ""))
    if seconds is not None and seconds >= 0:
        return min(seconds, RETRY_AFTER_MAX)
    if response.status_code == 429:
        reset = _number(response.headers.get("x-ratelimit-reset", ""))
        if reset is not None:
            return min(max(reset - time.time(), 0.0), RETRY_AFTER_MAX)
    return _backoff(attempt)


def _backoff(attempt: int) -> float:
    return RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)]


def _jitter(delay: float) -> float:
    """Spread retries out, so requests rate-limited together (several pages from one site) don't
    all retry at the same moment. Only ever lengthens the wait, so a Retry-After is never cut short."""
    return delay * random.uniform(1.0, 1.5)


def _retry_wait(outcome: Outcome, attempt: int, deadline: float) -> float | None:
    """Seconds to wait before trying again after attempt number ``attempt`` (from 0), or ``None``
    to stop: the outcome is final, retries are used up, the user stopped the agent, or the call's
    time budget would not leave room for another attempt."""
    if attempt >= MAX_RETRIES or _interrupted():
        return None
    if isinstance(outcome, httpx.Response):
        if not _retryable(outcome) or (outcome.status_code == 504 and attempt >= 1):
            return None
        delay = _retry_delay(outcome, attempt)
    elif isinstance(outcome, _CONNECT_ERRORS):
        delay = _backoff(attempt)
    else:  # a read timeout or a broken response: Perplexity may still be working on it
        return None
    delay = _jitter(delay)
    if deadline - time.monotonic() - delay < MIN_ATTEMPT_TIME:
        return None
    return delay


def _attempt_timeout(deadline: float) -> float:
    """The HTTP timeout for one attempt: the usual one, cut short to end within the call's budget."""
    return max(0.1, min(TIMEOUT, deadline - time.monotonic()))


def _describe(outcome: Outcome) -> str:
    if isinstance(outcome, httpx.Response):
        return f"HTTP {outcome.status_code}"
    return type(outcome).__name__


def _pause(seconds: float) -> bool:
    """Wait ``seconds``, waking early if the user stops the agent. False when interrupted."""
    end = time.monotonic() + seconds
    while not _interrupted():
        left = end - time.monotonic()
        if left <= 0:
            return True
        time.sleep(min(_POLL, left))
    return False


async def _apause(seconds: float) -> bool:
    """:func:`_pause` for the event loop."""
    end = time.monotonic() + seconds
    while not _interrupted():
        left = end - time.monotonic()
        if left <= 0:
            return True
        await asyncio.sleep(min(_POLL, left))
    return False


def _send(client: httpx.Client, url: str, body: dict[str, Any], headers: dict[str, str],
          deadline: float, kind: str) -> tuple[Outcome, int]:
    """POST with retries. Returns the last outcome and how many attempts were made."""
    attempt = 0
    while True:
        try:
            outcome: Outcome = client.post(url, json=body, headers=headers, timeout=_attempt_timeout(deadline))
        except httpx.HTTPError as exc:
            outcome = exc
        wait = _retry_wait(outcome, attempt, deadline)
        if wait is None:
            return outcome, attempt + 1
        logger.info("Perplexity %s %s, retrying in %.1fs", kind, _describe(outcome), wait)
        if not _pause(wait):
            return outcome, attempt + 1
        attempt += 1


class _Pacer:
    """An async context manager that starts requests at least ``interval`` seconds apart.

    Perplexity limits Context API requests a second, by usage tier; requests may overlap."""

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._next: float | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> None:
        async with self._lock:
            if self._next is not None:
                wait = self._next - time.monotonic()
                if wait > 0:
                    await _apause(wait)
            self._next = time.monotonic() + self._interval

    async def __aexit__(self, *exc_info: Any) -> None:
        return None


def _pace_interval(rate: int) -> float:
    return 1.0 / rate + PACE_MARGIN


Body = Union[dict[str, Any], Callable[[float], dict[str, Any]]]


async def _asend(client: httpx.AsyncClient, url: str, body: Body, headers: dict[str, str],
                 deadline: float, kind: str, slot: Any) -> tuple[Outcome, int]:
    """:func:`_send` for the event loop. ``slot`` is an async context manager entered before each
    attempt and held only while it is in flight (a semaphore, or a :class:`_Pacer`), so other
    requests go ahead during a retry wait. ``body`` may be a function of the attempt's HTTP timeout.

    Raises :class:`PlexityError` when the first attempt's turn comes after the user stopped the
    agent or too late in the time budget; a retry in that position is dropped instead."""
    attempt = 0
    outcome: Outcome | None = None
    while True:
        async with slot:
            stopped = _interrupted()
            if stopped or deadline - time.monotonic() < MIN_ATTEMPT_TIME:
                if outcome is not None:
                    return outcome, attempt
                if stopped:
                    raise PlexityError("Not fetched: the agent was stopped.")
                raise PlexityError("Not fetched: this extract call ran out of time. "
                                   "Extract this URL again on its own.")
            timeout = _attempt_timeout(deadline)
            payload = body(timeout) if callable(body) else body
            try:
                outcome = await client.post(url, json=payload, headers=headers, timeout=timeout)
            except httpx.HTTPError as exc:
                outcome = exc
        wait = _retry_wait(outcome, attempt, deadline)
        if wait is None:
            return outcome, attempt + 1
        logger.info("Perplexity %s %s, retrying in %.1fs", kind, _describe(outcome), wait)
        if not await _apause(wait):
            return outcome, attempt + 1
        attempt += 1


def _transport_error(exc: Exception, attempts: int = 1) -> PlexityError:
    tried = f" after {attempts} attempts" if attempts > 1 else ""
    if isinstance(exc, httpx.TimeoutException):
        return PlexityError(f"Perplexity request timed out{tried}. Try again later.")
    if isinstance(exc, httpx.RequestError):
        return PlexityError(f"Could not reach Perplexity{tried}. Check your network connection.")
    return PlexityError("Perplexity returned an invalid response.")


def _payload(outcome: Outcome, kind: str, attempts: int = 1) -> dict[str, Any]:
    """The JSON object of a successful response, or raise :class:`PlexityError`."""
    if not isinstance(outcome, httpx.Response):
        raise _transport_error(outcome, attempts)
    if outcome.status_code >= 400:
        raise _status_error(outcome, kind, attempts)
    try:
        body = outcome.json()
    except ValueError as exc:
        raise PlexityError("Perplexity returned a response that is not JSON.") from exc
    if not isinstance(body, dict):
        raise PlexityError("Perplexity returned an invalid response.")
    return body


def _url_problem(url: str) -> str:
    """Why Perplexity would reject ``url``, or ``""`` when it is acceptable."""
    if len(url) > URL_MAX:
        return f"URLs longer than {URL_MAX} characters cannot be extracted."
    try:
        parts = urlsplit(url)
    except ValueError:
        parts = None
    if parts is None or parts.scheme not in ("http", "https") or not parts.hostname:
        return "Only http:// and https:// URLs can be extracted."
    if parts.username is not None or parts.password is not None:
        return "URLs with a username or password cannot be extracted."
    return ""


def _failed(url: str, error: str) -> dict[str, Any]:
    return {"url": url, "title": "", "content": "", "raw_content": "", "error": error, "metadata": {"sourceURL": url}}


def _context_body(urls: list[str], timeout: float) -> dict[str, Any]:
    """The /v1/context request. ``timeout_ms`` ends ``TIMEOUT_MARGIN`` before the attempt's HTTP
    ``timeout``, which itself never runs past the call budget. Unknown fields are a 400 there."""
    low, high = TIMEOUT_MS_RANGE
    timeout_ms = max(low, min(high, int((timeout - TIMEOUT_MARGIN) * 1000)))
    return {"urls": urls, "formats": ["markdown"], "timeout_ms": timeout_ms}


def _title(metadata: dict[str, Any], markdown: str) -> str:
    """Perplexity's title when the page was fetched live or the title is in the Markdown; otherwise
    the Markdown's first line. A cached copy can carry another page's title."""
    title = metadata.get("title")
    if isinstance(title, str) and title.strip():
        title = title.strip()
        if metadata.get("origin") == "live" or title.casefold() in markdown.casefold():
            return title
    for line in markdown.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:TITLE_MAX]
    return ""


def _date(value: Any) -> str:
    """``YYYY-MM-DD`` from the start of a metadata value, or ``""``."""
    match = _DATE.match(value.strip()) if isinstance(value, str) else None
    return match.group(0) if match else ""


def _dates_line(page: dict[str, Any]) -> str:
    """A first line telling the model how current the page is, or ``""`` when there's nothing to
    tell. Hermes passes only a document's URL, title and content to the model, so dates kept in
    ``metadata`` would never reach it. Only dates are copied, so a page can't put text here."""
    parts = []
    published = _date(page.get("published_date"))
    if published:
        parts.append(f"Published: {published}")
    if page.get("origin") == "cached":
        fetched = _date(page.get("fetched_at"))
        parts.append(f"Perplexity's cached copy from {fetched}" if fetched else "Perplexity's cached copy")
    return f"[{' · '.join(parts)}]" if parts else ""


def _document(url: str, result: dict[str, Any]) -> dict[str, Any]:
    markdown = result.get("markdown")
    if not isinstance(markdown, str) or not markdown.strip():
        return _failed(url, NO_CONTENT)
    page = result.get("metadata")
    page = page if isinstance(page, dict) else {}
    title = _title(page, markdown)
    metadata: dict[str, Any] = {"sourceURL": url, "title": title}
    for key in METADATA_KEYS:
        value = page.get(key)
        if isinstance(value, str) and value.strip():
            metadata[key] = value.strip()
    dates = _dates_line(page)
    content = f"{dates}\n\n{markdown}" if dates else markdown
    return {"url": _final_url(url, page), "title": title, "content": content, "raw_content": content,
            "metadata": metadata}


def _final_url(url: str, page: dict[str, Any]) -> str:
    """Perplexity's URL after redirects when it is a usable http(s) URL, else the requested one.

    A ``url`` other than the requested one makes Hermes (1.0 and later) run its website policy
    and private-address checks on the redirect target, which it otherwise never sees. The
    requested URL stays in ``metadata.sourceURL``, which Hermes caches the page under."""
    source = page.get("source_url")
    if isinstance(source, str) and source.strip() and not _url_problem(source.strip()):
        return source.strip()
    return url


def _status_problem(status: dict[str, Any]) -> str:
    """The error for a per-URL status other than ``ok``."""
    kind = str(status.get("type") or "")
    message = str(status.get("message") or "").strip()[:_MESSAGE_MAX]
    code = status.get("status_code")
    if kind == "crawl_failed" and isinstance(code, int) and not isinstance(code, bool) and 400 <= code <= 599:
        return f"HTTP {code} from origin: {message or _STATUS_ERRORS[kind]}"
    if kind in _STATUS_ERRORS:
        return _STATUS_ERRORS[kind]
    return " ".join(part for part in (f"Perplexity could not fetch the page ({kind[:40] or 'no status'}).",
                                      message) if part)


def _result(url: str, result: Any, retried: bool) -> tuple[dict[str, Any], bool]:
    """The document for ``url`` from the result at its position, and whether to retry it. A result
    for another URL counts as missing, so no page is filed under the wrong URL."""
    if not isinstance(result, dict) or result.get("url") != url:
        return _failed(url, NO_RESULT), False
    status = result.get("status")
    status = status if isinstance(status, dict) else {}
    if status.get("type") == "ok":
        return _document(url, result), False
    transient = status.get("type") in TRANSIENT_STATUSES
    error = _status_problem(status)
    if transient and retried:
        error += " Tried twice."
    return _failed(url, error), transient and not retried


def _log_cost(body: dict[str, Any], sent: int) -> None:
    """Log what the batch cost (failed URLs are free). Never shown to the model."""
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    cost = usage.get("cost") if isinstance(usage.get("cost"), dict) else {}
    logger.info("Perplexity extract: %s of %d URL(s) fetched, cost %s %s", usage.get("fetched_urls", "?"),
                sent, cost.get("total_cost", "?"), cost.get("currency", "USD"))


def _hit(row: dict[str, Any], position: int) -> dict[str, Any]:
    hit = {
        "title": row.get("title") or "",
        "url": row["url"],
        "description": row.get("snippet") or "",
        "position": position,
    }
    # Hermes hands the result JSON to the model as-is, so extra keys reach it and let it judge how
    # current a result is. ``date`` (published) is often missing; neither is sent when unknown.
    for key in ("date", "last_updated"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            hit[key] = value.strip()
    return hit


class PlexityWebSearchProvider(WebSearchProvider):
    """Perplexity Search + Context."""

    @property
    def name(self) -> str:
        # Not "perplexity": Hermes bundles a provider with that name and would let one replace the other.
        return "plexity"

    @property
    def display_name(self) -> str:
        return "Perplexity (Context)"

    def is_available(self) -> bool:
        return bool(_api_key())

    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return True

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": "Perplexity (Context)",
            "badge": "paid",
            "tag": "Search and full-page Markdown from Perplexity; uses your PERPLEXITY_API_KEY.",
            "env_vars": [{
                "key": KEY_ENV,
                "prompt": "Perplexity API key",
                "url": KEY_URL,
            }],
        }

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        api_key = _api_key()
        if not api_key:
            return {"success": False, "error": MISSING_KEY}
        query = (query or "").strip()
        if not query:
            return {"success": False, "error": "The search query is empty."}
        if len(query) > SEARCH_QUERY_MAX:
            return {"success": False, "error": f"The search query is {len(query)} characters long; "
                                               f"Perplexity accepts at most {SEARCH_QUERY_MAX}. Shorten it."}
        limit = _limit(limit)
        payload = {"query": query, "max_results": limit, "search_type": _search_type(),
                   "max_tokens_per_page": SNIPPET_TOKENS}
        logger.info("Perplexity search (%s, limit=%d)", payload["search_type"], limit)
        deadline = time.monotonic() + CALL_BUDGET
        try:
            with httpx.Client(**_client_options()) as client:
                outcome, attempts = _send(client, SEARCH_URL, payload, _headers(api_key), deadline, "search")
            rows = _payload(outcome, "search", attempts).get("results")
        except PlexityError as exc:
            return {"success": False, "error": str(exc)}
        except httpx.HTTPError as exc:
            return {"success": False, "error": str(_transport_error(exc))}
        if not isinstance(rows, list):
            return {"success": False, "error": "Perplexity returned an invalid search response."}
        rows = [row for row in rows if isinstance(row, dict) and isinstance(row.get("url"), str) and row["url"]]
        return {"success": True, "data": {"web": [_hit(row, i + 1) for i, row in enumerate(rows[:limit])]}}

    async def extract(self, urls: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        """Full pages as Markdown, one document per URL in request order. ``format`` is ignored:
        the Context API is always asked for Markdown."""
        urls = list(urls)
        api_key = _api_key()
        if not api_key:
            return [_failed(url, MISSING_KEY) for url in urls]
        docs: list[dict[str, Any] | None] = [None] * len(urls)
        pending = []
        for position, url in enumerate(urls):
            problem = _url_problem(url) if isinstance(url, str) else "Only http:// and https:// URLs can be extracted."
            if problem:
                docs[position] = _failed(url, problem)
            else:
                pending.append(position)
        tier = _context_tier()
        size, rate = CONTEXT_TIERS[tier]
        logger.info("Perplexity extract: %d URL(s), tier %d", len(pending), tier)
        pacer = _Pacer(_pace_interval(rate))
        headers = _headers(api_key)
        # One budget for the whole call: Hermes' timeout covers every batch and retry together.
        deadline = time.monotonic() + CALL_BUDGET

        def batches(positions: list[int]) -> list[list[int]]:
            return [positions[i:i + size] for i in range(0, len(positions), size)]

        async def run(client: httpx.AsyncClient, positions: list[int], retried: bool) -> list[int]:
            """Send one batch and file its documents; return the positions worth retrying."""
            batch = [urls[i] for i in positions]
            try:
                outcome, attempts = await _asend(client, CONTEXT_URL, lambda t: _context_body(batch, t),
                                                 headers, deadline, "extract", pacer)
                body = _payload(outcome, "extract", attempts)
                results = body.get("results")
                if not isinstance(results, list):
                    raise PlexityError("Perplexity returned an invalid extract response.")
            except PlexityError as exc:
                for i in positions:
                    docs[i] = _failed(urls[i], str(exc))
                return []
            except httpx.HTTPError as exc:
                for i in positions:
                    docs[i] = _failed(urls[i], str(_transport_error(exc)))
                return []
            _log_cost(body, len(batch))
            again = []
            for k, i in enumerate(positions):
                docs[i], retry = _result(urls[i], results[k] if k < len(results) else None, retried)
                if retry:
                    again.append(i)
            return again

        async with httpx.AsyncClient(**_client_options()) as client:
            rounds = await asyncio.gather(*(run(client, chunk, False) for chunk in batches(pending)))
            again = sorted(i for found in rounds for i in found)
            # One follow-up for temporary failures, when the stop and the budget allow it; otherwise
            # those URLs keep their first error.
            if again and not _interrupted() and deadline - time.monotonic() >= MIN_ATTEMPT_TIME:
                logger.info("Perplexity extract: retrying %d URL(s) with temporary failures", len(again))
                await asyncio.gather(*(run(client, chunk, True) for chunk in batches(again)))
        return [doc if doc is not None else _failed(url, NO_RESULT) for doc, url in zip(docs, urls, strict=True)]

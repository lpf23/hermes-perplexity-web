"""Plexity provider contracts, exercised through Hermes' real plugin discovery.

Phases 1 and 2: registration, selection, the retry machinery ported from
hermes-deepseek-web 0.2.0, Perplexity's errors, the no-cookie rule, and the shape
of the Phase 0 fixtures. search() and extract() are not built yet, and must send
nothing.
"""

import asyncio
import json
import shutil
import sys
import time
from pathlib import Path

import httpx
import pytest

PLUGIN = "hermes-perplexity-web"
KEY = "pplx-test-0123456789"
ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.perplexity.test/endpoint"


def install(tmp_path, monkeypatch, web=None):
    """Install this checkout as a user plugin in a throwaway profile and discover it."""
    home = tmp_path / "profile"
    plugin_dir = home / "plugins" / PLUGIN
    plugin_dir.mkdir(parents=True)
    for filename in ("plugin.yaml", "__init__.py", "provider.py"):
        shutil.copy2(ROOT / filename, plugin_dir / filename)
    config = {"plugins": {"enabled": [PLUGIN]}}
    if web:
        config["web"] = web
    # JSON is valid YAML; Hermes does not ship PyYAML.
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "empty-bundled"))
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    from hermes_cli.plugins import _ensure_plugins_discovered
    from agent.web_search_registry import get_provider

    _ensure_plugins_discovered(force=True)
    return get_provider("plexity")


@pytest.fixture
def provider(tmp_path, monkeypatch):
    found = install(tmp_path, monkeypatch)
    assert found is not None, "the installed plugin must register the 'plexity' provider"
    return found


@pytest.fixture
def module(provider):
    """The plugin's provider module, as Hermes loaded it."""
    return sys.modules[type(provider).__module__]


@pytest.fixture
def keyed(provider, monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", KEY)
    return provider


@pytest.fixture
def requests(monkeypatch):
    """Route every httpx client through ``handler``; record what was sent."""
    seen = []
    state = {"handler": None}

    def dispatch(request):
        seen.append(request)
        return state["handler"](request)

    mock = httpx.MockTransport(dispatch)
    sync_client, async_client = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(httpx, "Client", lambda **kw: sync_client(transport=mock, **kw))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: async_client(transport=mock, **kw))

    def use(handler):
        state["handler"] = handler
        return seen

    return use


@pytest.fixture
def waits(module, monkeypatch):
    """Record each retry wait instead of sleeping, with jitter off and the real backoff values."""
    recorded = []

    def pause(seconds):
        recorded.append(seconds)
        return True

    async def apause(seconds):
        recorded.append(seconds)
        await asyncio.sleep(0)
        return True

    monkeypatch.setattr(module, "_pause", pause)
    monkeypatch.setattr(module, "_apause", apause)
    monkeypatch.setattr(module, "_jitter", lambda delay: delay)
    monkeypatch.setattr(module, "RETRY_DELAYS", (1.0, 3.0))
    monkeypatch.setattr(module, "RETRY_AFTER_MAX", 10.0)
    return recorded


def error(status, **headers):
    return httpx.Response(status, json={"error": {"message": "no", "type": "x", "code": status}}, headers=headers)


def send(module, budget=None):
    budget = module.CALL_BUDGET if budget is None else budget
    with httpx.Client() as client:
        return module._send(client, URL, {}, {}, time.monotonic() + budget, "search")


# --- registration and selection ------------------------------------------------


def test_registers_plexity_and_not_the_bundled_or_deepseek_names(provider):
    from agent.web_search_registry import get_provider

    assert provider.name == "plexity"
    assert provider.display_name == "Perplexity (Context)"
    assert get_provider("deepseek") is None
    # The plugin must never take the bundled backend's name.
    assert get_provider("perplexity") is not provider


def test_without_a_key_plexity_is_never_auto_selected(provider):
    from agent.web_search_registry import get_active_extract_provider, get_active_search_provider

    assert not provider.is_available()
    assert not provider.is_keyless_available()
    assert get_active_extract_provider() is not provider
    assert get_active_search_provider() is not provider


def test_a_key_makes_plexity_available(keyed):
    assert keyed.is_available()


def test_explicit_backends_select_plexity(tmp_path, monkeypatch):
    from agent.web_search_registry import get_active_extract_provider, get_active_search_provider

    found = install(tmp_path, monkeypatch, web={"search_backend": "plexity", "extract_backend": "plexity"})
    assert get_active_search_provider() is found
    assert get_active_extract_provider() is found


def test_setup_asks_for_the_perplexity_key(provider):
    [env_var] = provider.get_setup_schema()["env_vars"]

    assert env_var["key"] == "PERPLEXITY_API_KEY"
    assert "perplexity.ai" in env_var["url"]


def test_manifest_matches_the_provider(module):
    manifest = (ROOT / "plugin.yaml").read_text(encoding="utf-8")

    assert "name: hermes-perplexity-web" in manifest
    assert 'version: "0.1.0"' in manifest
    assert module.VERSION == "0.1.0"
    assert "provides_web_providers:\n  - plexity\n" in manifest
    assert "name: PERPLEXITY_API_KEY" in manifest
    assert 'requires_hermes: ">=0.21.6"' in manifest


def test_headers_identify_only_this_plugin(module):
    headers = module._headers(KEY)

    assert headers["User-Agent"] == f"hermes-perplexity-web/{module.VERSION}"
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert not {"x-pplx-integration", "referer", "http-referer"} & {name.lower() for name in headers}


# --- search and extract are not built yet --------------------------------------


def test_search_is_not_built_yet_and_sends_nothing(keyed, requests):
    seen = requests(lambda r: pytest.fail("no request expected"))

    result = keyed.search("hermes agent")

    assert result["success"] is False and "not implemented" in result["error"]
    assert KEY not in result["error"]
    assert seen == []


def test_extract_is_not_built_yet_and_sends_nothing(keyed, requests):
    seen = requests(lambda r: pytest.fail("no request expected"))
    urls = ["https://example.com/a", "https://example.com/b"]

    docs = asyncio.run(keyed.extract(urls))

    assert [d["url"] for d in docs] == urls
    assert all("not implemented" in d["error"] and d["content"] == "" for d in docs)
    assert seen == []


@pytest.mark.parametrize("filename", ["provider.py", "__init__.py", "plugin.yaml"])
def test_nothing_points_at_deepseek(filename):
    """A copied URL would send the Perplexity key to another company."""
    text = (ROOT / filename).read_text(encoding="utf-8")
    assert "deepseek.com" not in text
    assert "DeepSeekError" not in text and "DEEPSEEK" not in text


def test_urls_and_limits_are_perplexitys(module):
    assert module.SEARCH_URL == "https://api.perplexity.ai/search"
    assert module.CONTEXT_URL == "https://api.perplexity.ai/v1/context"
    assert module.SEARCH_LIMIT_MAX == 20
    assert not hasattr(module, "QUERY_MAX"), "Perplexity needs no local query length cap"


# --- retry machinery, ported from hermes-deepseek-web 0.2.0 --------------------


def test_retry_delay_honours_retry_after_up_to_a_cap(module, monkeypatch):
    monkeypatch.setattr(module, "RETRY_DELAYS", (1.0, 3.0))
    monkeypatch.setattr(module, "RETRY_AFTER_MAX", 10.0)

    assert module._retry_delay(error(429, **{"retry-after": "2"}), 0) == 2.0
    assert module._retry_delay(error(429, **{"retry-after": "600"}), 0) == 10.0
    assert module._retry_delay(error(429), 0) == 1.0
    assert module._retry_delay(error(429), 1) == 3.0
    assert module._retry_delay(error(429, **{"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}), 0) == 1.0


def test_jitter_only_ever_lengthens_the_wait(module):
    samples = [module._jitter(2.0) for _ in range(200)]

    assert all(2.0 <= s <= 3.0 for s in samples)
    assert len(set(samples)) > 1


def test_retries_back_off_and_never_wait_after_the_last_attempt(module, requests, waits):
    seen = requests(lambda r: error(503))

    outcome, attempts = send(module)

    assert outcome.status_code == 503 and attempts == 3 and len(seen) == 3
    assert waits == [1.0, 3.0]


@pytest.mark.parametrize("status", [400, 401, 403])
def test_errors_that_need_a_changed_request_are_not_retried(module, requests, waits, status):
    seen = requests(lambda r: error(status))

    _, attempts = send(module)

    assert attempts == 1 and len(seen) == 1 and waits == []


def test_connection_failures_are_retried(module, requests, waits):
    def handler(request):
        if len(seen) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={})

    seen = requests(handler)

    outcome, attempts = send(module)

    assert outcome.status_code == 200 and attempts == 2


def test_read_timeouts_are_not_retried(module, requests, waits):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    seen = requests(handler)

    outcome, attempts = send(module)

    assert isinstance(outcome, httpx.ReadTimeout) and attempts == 1 and len(seen) == 1


def test_a_stopped_agent_gets_no_retries(module, requests, waits, monkeypatch):
    monkeypatch.setattr(module, "_interrupted", lambda: True)
    seen = requests(lambda r: error(503))

    send(module)

    assert len(seen) == 1 and waits == []


def test_retries_and_timeouts_stay_within_the_call_budget(module, requests, waits, monkeypatch):
    monkeypatch.setattr(module, "RETRY_DELAYS", (2.0, 2.0))
    seen = requests(lambda r: error(503))

    send(module, budget=6.0)

    assert len(seen) == 1 and waits == []
    assert seen[0].extensions["timeout"]["read"] <= 6.0


def test_waiting_to_retry_does_not_hold_the_concurrency_slot(module, requests, waits, monkeypatch):
    seen = requests(lambda r: error(429) if len(seen) == 1 else httpx.Response(200, json={}))
    sent_during_wait = []

    async def apause(seconds):
        before = len(seen)
        for _ in range(5):
            await asyncio.sleep(0)
        sent_during_wait.append(len(seen) - before)
        return True

    monkeypatch.setattr(module, "_apause", apause)

    async def run():
        semaphore = asyncio.Semaphore(1)
        deadline = time.monotonic() + module.CALL_BUDGET
        async with httpx.AsyncClient() as client:
            return await asyncio.gather(
                *(module._asend(client, URL, {}, {}, deadline, "extract", semaphore) for _ in range(2)))

    results = asyncio.run(run())

    assert [outcome.status_code for outcome, _ in results] == [200, 200]
    assert sent_during_wait == [1]


# --- Perplexity's errors -------------------------------------------------------


def reply(status, type_="x", message="upstream says no", **extra):
    return httpx.Response(status, json={"error": {"message": message, "type": type_, "code": status, **extra}})


def recorded(name):
    """A Phase 0 fixture as an httpx response."""
    fixture = json.loads((ROOT / "tests" / "fixtures" / f"{name}.json").read_text(encoding="utf-8"))
    headers = {k: v for k, v in fixture["headers"].items() if k != "content-length"}
    return httpx.Response(fixture["status"], json=fixture["body"], headers=headers)


def test_message_reads_the_error_object(module):
    assert module._message(reply(400, message="  bad thing  ")) == "bad thing"


def test_message_falls_back_to_the_422_detail_list(module):
    body = {"detail": [{"loc": ["body", "max_results"], "msg": "Input should be at most 20", "type": "x"}]}

    assert module._message(httpx.Response(422, json=body)) == "Input should be at most 20"


@pytest.mark.parametrize("body", [
    {}, [], "text", {"error": "text"}, {"error": {}}, {"detail": "text"}, {"detail": []}, {"detail": ["text"]},
])
def test_message_is_empty_for_other_shapes(module, body):
    assert module._message(httpx.Response(400, json=body)) == ""


def test_message_is_empty_for_a_non_json_body_and_capped_otherwise(module):
    assert module._message(httpx.Response(502, text="<html>Bad gateway</html>")) == ""
    assert len(module._message(reply(400, message="x" * 1000))) == 300
    assert len(module._message(httpx.Response(422, json={"detail": [{"msg": "y" * 1000}]}))) == 300


@pytest.mark.parametrize("status,type_,kind,hint", [
    (400, "invalid_request", "search", "bug in the plugin"),
    (401, "invalid_api_key", "search", "Check PERPLEXITY_API_KEY"),
    (401, "token_expired", "extract", "Check PERPLEXITY_API_KEY"),
    (401, "insufficient_quota", "extract", "top up at https://console.perplexity.ai"),
    (403, "forbidden", "extract", "cannot use the Context API"),
    (403, "api_product_not_allowed", "search", "cannot use the Search API"),
    (429, "request_rate_limit_exceeded", "search", "50 search query units a second"),
    (429, "request_rate_limit_exceeded", "extract", "extract requests a second"),
    (500, "x", "search", "status.perplexity.com"),
    (503, "x", "extract", "Try again later"),
    (504, "gateway_timeout", "extract", "fewer URLs"),
    (504, "gateway_timeout", "search", "Try again later"),
])
def test_status_errors_say_what_to_do(module, status, type_, kind, hint):
    text = str(module._status_error(reply(status, type_), kind))

    assert text.startswith(f"Perplexity returned HTTP {status}.")
    assert hint in text and text.endswith("upstream says no")


def test_an_empty_balance_is_not_reported_as_a_bad_key(module):
    assert "Check PERPLEXITY_API_KEY" not in str(module._status_error(reply(401, "insufficient_quota"), "search"))


def test_status_errors_say_how_many_tries_were_made(module):
    assert "Tried 3 times." in str(module._status_error(reply(429), "search", 3))
    assert "Tried" not in str(module._status_error(reply(429), "search", 1))


def test_a_422_passes_the_detail_through(module):
    response = httpx.Response(422, json={"detail": [{"msg": "Field required"}]})

    assert str(module._status_error(response, "search")) == "Perplexity returned HTTP 422. Field required"


@pytest.mark.parametrize("name,kind,expected", [
    ("search_bad_key", "search", ["HTTP 401", "Check PERPLEXITY_API_KEY"]),
    ("context_bad_key", "extract", ["HTTP 401", "Check PERPLEXITY_API_KEY"]),
    ("search_empty_query", "search", ["HTTP 400", "bug in the plugin"]),
    ("search_max_results_21", "search", ["HTTP 400", "bug in the plugin"]),
    ("context_over_tier0_11_urls", "extract", ["HTTP 400", "Parameter: urls.", "at most 10 URLs"]),
    ("context_unknown_field", "extract", ["HTTP 400", "Parameter: bogus_field."]),
    ("context_429_2", "extract", ["HTTP 429", "Rate limit"]),
])
def test_recorded_errors_are_explained(module, name, kind, expected):
    text = str(module._status_error(recorded(name), kind))

    assert all(part in text for part in expected), text


def test_payload_raises_a_plexity_error_that_never_holds_the_key(module):
    with pytest.raises(module.PlexityError) as caught:
        module._payload(reply(401, "invalid_api_key"), "search")

    assert KEY not in str(caught.value)
    assert module._payload(httpx.Response(200, json={"results": []}), "search") == {"results": []}
    for bad in (httpx.Response(200, text="nope"), httpx.Response(200, json=[])):
        with pytest.raises(module.PlexityError, match="Perplexity returned"):
            module._payload(bad, "search")


@pytest.mark.parametrize("exc,text", [
    (httpx.ReadTimeout("x"), "Perplexity request timed out after 3 attempts."),
    (httpx.ConnectError("x"), "Could not reach Perplexity after 3 attempts."),
])
def test_transport_errors_name_perplexity(module, exc, text):
    with pytest.raises(module.PlexityError, match=text):
        module._payload(exc, "search", 3)


def test_bad_urls_are_refused_with_the_reason(module):
    assert module._url_problem("https://example.com/") == ""
    assert "http" in module._url_problem("file:///etc/passwd")
    assert "username or password" in module._url_problem("https://user:pw@example.com/")
    assert "8192" in module._url_problem("https://example.com/" + "x" * 8200)


# --- rate-limit reset and 504 --------------------------------------------------


@pytest.fixture
def clock(module, monkeypatch):
    monkeypatch.setattr(module.time, "time", lambda: 1_796_964_910.0)
    monkeypatch.setattr(module, "RETRY_DELAYS", (1.0, 3.0))
    monkeypatch.setattr(module, "RETRY_AFTER_MAX", 10.0)


@pytest.mark.parametrize("reset,delay", [
    ("1796964914", 4.0),       # a Unix timestamp, not seconds to wait
    ("1796964900", 0.0),       # already past
    ("1796965910", 10.0),      # capped at RETRY_AFTER_MAX
    ("soon", 1.0), ("", 1.0), ("nan", 1.0), ("inf", 1.0),
])
def test_a_429_without_retry_after_waits_until_the_reset(module, clock, reset, delay):
    assert module._retry_delay(error(429, **{"x-ratelimit-reset": reset}), 0) == delay


def test_retry_after_wins_over_the_reset(module, clock):
    response = error(429, **{"retry-after": "2", "x-ratelimit-reset": "1796964918"})

    assert module._retry_delay(response, 0) == 2.0


def test_the_reset_is_ignored_for_server_errors(module, clock):
    """It says when the rate limit refills, not when a failing server recovers."""
    assert module._retry_delay(error(503, **{"x-ratelimit-reset": "1796964900"}), 1) == 3.0


def test_a_recorded_reset_header_is_read_as_a_timestamp(module, clock, monkeypatch):
    headers = recorded("context_good").headers
    monkeypatch.setattr(module.time, "time", lambda: float(headers["x-ratelimit-reset"]) - 3)

    assert module._retry_delay(httpx.Response(429, headers=headers), 0) == 3.0


def test_a_504_is_retried_only_once(module, requests, waits):
    seen = requests(lambda r: error(504))

    outcome, attempts = send(module)

    assert outcome.status_code == 504 and attempts == 2 and len(seen) == 2 and waits == [1.0]


# --- cookies -------------------------------------------------------------------

SET_COOKIES = [("set-cookie", "__cf_bm=abc; Path=/; Secure"), ("set-cookie", "__cflb=def; Path=/")]


def test_the_sync_client_never_stores_a_cookie(module, requests):
    seen = requests(lambda r: httpx.Response(200, headers=SET_COOKIES, json={}))

    with httpx.Client(**module._client_options()) as client:
        client.post(URL, json={})
        client.post(URL, json={})
        assert len(client.cookies.jar) == 0

    assert "cookie" not in seen[1].headers


def test_the_async_client_never_stores_a_cookie(module, requests):
    seen = requests(lambda r: httpx.Response(200, headers=SET_COOKIES, json={}))

    async def run():
        async with httpx.AsyncClient(**module._client_options()) as client:
            await client.post(URL, json={})
            await client.post(URL, json={})
            return len(client.cookies.jar)

    assert asyncio.run(run()) == 0
    assert "cookie" not in seen[1].headers


# --- Phase 0 fixtures ----------------------------------------------------------

FIXTURES = sorted((ROOT / "tests" / "fixtures").glob("*.json"))


def exchanges(fixture):
    """The request/response records in a fixture (a burst holds several)."""
    return fixture.get("responses", [fixture])


def strings(value, key):
    if isinstance(value, dict):
        for name, item in value.items():
            if name == key and isinstance(item, str):
                yield item
            else:
                yield from strings(item, key)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item, key)


def test_every_phase_0_capture_is_present():
    assert len(FIXTURES) == 27


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_fixture_has_the_probe_format_and_no_secrets(path):
    text = path.read_text(encoding="utf-8")
    fixture = json.loads(text)

    assert fixture["probe"] == path.stem
    for record in exchanges(fixture):
        assert {"request", "status", "headers", "body"} <= set(record)
        assert record["request"]["path"] in ("/search", "/v1/context")
        assert isinstance(record["status"], int)
        assert all(name == name.lower() for name in record["headers"])
        assert not [n for n in record["headers"] if n in ("set-cookie", "cookie", "authorization")
                    or n.startswith("cf-")]
    assert "__cf" not in text
    assert not [s for s in text.split('"') if s.startswith("pplx-")]
    for key in ("snippet", "markdown"):
        assert all(len(s) <= 200 for s in strings(fixture, key))


def test_fixtures_keep_the_cases_later_phases_need():
    def load(name):
        return json.loads((ROOT / "tests" / "fixtures" / f"{name}.json").read_text(encoding="utf-8"))

    [wrong_title] = load("context_good")["body"]["results"]
    assert wrong_title["metadata"]["title"] not in wrong_title["markdown"]
    assert wrong_title["metadata"]["origin"] == "cached"
    for name in ("context_429_2", "context_429_3"):
        assert load(name)["status"] == 429 and load(name)["headers"]["retry-after"] == "1"
    assert load("context_404_real")["headers"]["x-ratelimit-reset"].isdigit()


def test_the_recorded_429_waits_one_second_then_retries(module, requests, waits):
    recorded = json.loads((ROOT / "tests" / "fixtures" / "context_429_2.json").read_text(encoding="utf-8"))
    headers = {k: v for k, v in recorded["headers"].items() if k != "content-length"}
    replies = [httpx.Response(recorded["status"], json=recorded["body"], headers=headers),
               httpx.Response(200, json={})]
    requests(lambda r: replies.pop(0))

    outcome, attempts = send(module)

    assert outcome.status_code == 200 and attempts == 2 and waits == [1.0]

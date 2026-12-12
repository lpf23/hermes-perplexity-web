"""Plexity provider contracts, exercised through Hermes' real plugin discovery.

Registration, selection, search, the retry machinery ported from
hermes-deepseek-web 0.2.0, Perplexity's errors, the no-cookie rule, and the Phase 0
fixtures. extract() is not built yet, and must send nothing.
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
    monkeypatch.delenv("PLEXITY_SEARCH_TYPE", raising=False)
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


@pytest.fixture(autouse=True)
def instant_retries(request, monkeypatch):
    """Retries wait 0 seconds, unless a test sets its own delays.

    Only tests that use the ``provider`` fixture (directly or through another) get this."""
    if "provider" in request.fixturenames:
        mod = request.getfixturevalue("module")
        monkeypatch.setattr(mod, "RETRY_DELAYS", (0.0, 0.0))
        monkeypatch.setattr(mod, "RETRY_AFTER_MAX", 0.0)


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


# --- search --------------------------------------------------------------------


def results(*rows):
    return lambda r: httpx.Response(200, json={"id": "x", "results": list(rows)})


def row(**fields):
    return {"title": "T", "url": "https://r.test/", "snippet": "S", **fields}


def sent(request):
    return json.loads(request.content)


def test_search_posts_exactly_the_documented_fields(keyed, requests):
    seen = requests(results())

    assert keyed.search("  hermes agent  ", limit=3) == {"success": True, "data": {"web": []}}

    [request] = seen
    assert request.method == "POST"
    assert str(request.url) == "https://api.perplexity.ai/search"
    # Perplexity ignores unknown fields silently, so a misspelled one would pass unnoticed.
    assert sent(request) == {"query": "hermes agent", "max_results": 3, "search_type": "fast",
                             "max_tokens_per_page": 256}
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["user-agent"].startswith("hermes-perplexity-web/")


def test_search_maps_results_and_honours_limit(keyed, requests):
    rows = [row(title=f"T{i}", url=f"https://r{i}.test/", snippet=f"S{i}") for i in range(5)]
    rows.insert(1, {"title": "no url"})
    rows.insert(2, "not a row")
    rows.insert(3, row(url=7))
    requests(results(*rows))

    assert keyed.search("q", limit=3) == {"success": True, "data": {"web": [
        {"title": "T0", "url": "https://r0.test/", "description": "S0", "position": 1},
        {"title": "T1", "url": "https://r1.test/", "description": "S1", "position": 2},
        {"title": "T2", "url": "https://r2.test/", "description": "S2", "position": 3},
    ]}}


def test_search_passes_dates_through_only_when_they_are_non_empty_strings(keyed, requests):
    requests(results(
        row(date="2026-11-25", last_updated="2026-12-09"),
        row(date=None, last_updated="  "),
        row(date=20261125, last_updated="2026-12-01"),
    ))

    first, second, third = keyed.search("q")["data"]["web"]

    assert (first["date"], first["last_updated"]) == ("2026-11-25", "2026-12-09")
    assert "date" not in second and "last_updated" not in second
    assert "date" not in third and third["last_updated"] == "2026-12-01"


def test_search_copes_with_a_missing_title_and_snippet(keyed, requests):
    requests(results({"url": "https://r.test/", "title": None}))

    [hit] = keyed.search("q")["data"]["web"]

    assert hit["title"] == "" and hit["description"] == ""


@pytest.mark.parametrize("limit,max_results", [(500, 20), (20, 20), (0, 5), (None, 5), (-3, 1), (1, 1)])
def test_search_clamps_the_limit(keyed, requests, limit, max_results):
    seen = requests(results())

    keyed.search("q", limit=limit)

    assert sent(seen[0])["max_results"] == max_results


@pytest.mark.parametrize("setting,search_type", [
    (None, "fast"), ("", "fast"), ("fast", "fast"), ("web", "web"), (" WEB ", "web"),
])
def test_the_search_type_setting(keyed, requests, monkeypatch, caplog, setting, search_type):
    if setting is not None:
        monkeypatch.setenv("PLEXITY_SEARCH_TYPE", setting)
    seen = requests(results())

    keyed.search("q")

    assert sent(seen[0])["search_type"] == search_type
    assert "PLEXITY_SEARCH_TYPE" not in caplog.text


@pytest.mark.parametrize("setting", ["pro", "people"])
def test_an_unknown_search_type_falls_back_to_fast_with_a_warning(keyed, requests, monkeypatch, caplog, setting):
    monkeypatch.setenv("PLEXITY_SEARCH_TYPE", setting)
    seen = requests(results())

    keyed.search("q")

    assert sent(seen[0])["search_type"] == "fast"
    [warning] = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "PLEXITY_SEARCH_TYPE" in warning.getMessage() and setting in warning.getMessage()


@pytest.fixture
def profile_scope():
    """Run as a multiplexing gateway does: the turn's profile supplies its own ``.env`` values."""
    from agent.secret_scope import reset_secret_scope, set_multiplex_active, set_secret_scope

    tokens = []

    def use(values):
        set_multiplex_active(True)
        tokens.append(set_secret_scope(values))

    yield use
    for token in reversed(tokens):
        reset_secret_scope(token)
    set_multiplex_active(False)


def test_a_profile_without_the_key_sends_nothing(provider, requests, monkeypatch, profile_scope):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-another-profiles-key")
    seen = requests(lambda r: pytest.fail("no request expected"))
    profile_scope({})

    assert "PERPLEXITY_API_KEY" in provider.search("q")["error"]
    assert seen == []


def test_the_search_type_is_read_per_profile(provider, requests, monkeypatch, profile_scope):
    monkeypatch.setenv("PLEXITY_SEARCH_TYPE", "fast")
    seen = requests(results())
    profile_scope({"PERPLEXITY_API_KEY": KEY, "PLEXITY_SEARCH_TYPE": "web"})

    provider.search("q")

    assert sent(seen[0])["search_type"] == "web"


def test_search_without_a_key_fails_without_a_request(provider, requests):
    seen = requests(lambda r: pytest.fail("no request expected"))

    result = provider.search("hermes agent")

    assert result["success"] is False
    assert "PERPLEXITY_API_KEY" in result["error"]
    assert seen == []


@pytest.mark.parametrize("query", ["", "   ", None])
def test_search_refuses_an_empty_query_without_a_request(keyed, requests, query):
    seen = requests(lambda r: pytest.fail("no request expected"))

    assert keyed.search(query) == {"success": False, "error": "The search query is empty."}
    assert seen == []


@pytest.mark.parametrize("query", [
    "x" * 300, "site:kernel.org release notes", "after:2026-01-01 -site:a.com lang:de news",
])
def test_search_sends_the_query_as_written(keyed, requests, query):
    seen = requests(results())

    keyed.search(query)

    assert sent(seen[0])["query"] == query
    assert not {"search_domain_filter", "search_after_date_filter"} & set(sent(seen[0]))


def failure(status, type_="x", message="upstream says no"):
    return lambda r: httpx.Response(status, json={"error": {"message": message, "type": type_, "code": status}})


@pytest.mark.parametrize("status,type_,hint", [
    (401, "invalid_api_key", "PERPLEXITY_API_KEY"),
    (401, "insufficient_quota", "top up"),
    (429, "request_rate_limit_exceeded", "Rate limit"),
    (503, "x", "Try again later"),
])
def test_search_errors_explain_what_to_do_but_never_leak_the_key(keyed, requests, status, type_, hint):
    requests(failure(status, type_))

    result = keyed.search("q")

    assert result["success"] is False
    assert f"HTTP {status}" in result["error"] and hint in result["error"]
    assert "upstream says no" in result["error"]
    assert KEY not in result["error"]


def test_search_passes_a_422_detail_through(keyed, requests):
    requests(lambda r: httpx.Response(422, json={"detail": [{"msg": "Field required"}]}))

    assert keyed.search("q")["error"] == "Perplexity returned HTTP 422. Field required"


@pytest.mark.parametrize("body", [{"results": {"not": "a list"}}, {}])
def test_search_rejects_a_malformed_envelope(keyed, requests, body):
    requests(lambda r: httpx.Response(200, json=body))

    assert keyed.search("q") == {"success": False, "error": "Perplexity returned an invalid search response."}


def test_search_retries_a_rate_limit_then_succeeds(keyed, requests):
    replies = [error(429), httpx.Response(200, json={"results": [row()]})]
    seen = requests(lambda r: replies.pop(0))

    assert keyed.search("q")["success"] is True
    assert len(seen) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 422])
def test_search_does_not_retry_errors_that_need_a_changed_request(keyed, requests, status):
    seen = requests(failure(status))

    assert keyed.search("q")["success"] is False
    assert len(seen) == 1


def test_a_final_search_error_says_retries_were_made(keyed, requests, module):
    seen = requests(failure(429))

    message = keyed.search("q")["error"]

    assert len(seen) == module.MAX_RETRIES + 1
    assert "Tried 3 times." in message and "searching again" in message


def test_search_waits_until_the_rate_limit_resets(keyed, requests, module, waits, monkeypatch):
    monkeypatch.setattr(module.time, "time", lambda: 1_796_964_910.0)
    replies = [error(429, **{"x-ratelimit-reset": "1796964912"}), httpx.Response(200, json={"results": []})]
    requests(lambda r: replies.pop(0))

    assert keyed.search("q")["success"] is True
    assert waits == [2.0]


@pytest.mark.parametrize("exc,message", [
    (httpx.ConnectError, "Could not reach Perplexity after 3 attempts. Check your network connection."),
    (httpx.ReadTimeout, "Perplexity request timed out. Try again later."),
])
def test_search_transport_failures_become_readable_errors(keyed, requests, exc, message):
    def handler(request):
        raise exc("boom", request=request)

    requests(handler)

    assert keyed.search("q") == {"success": False, "error": message}


def test_a_stopped_agent_gets_no_search_retries(keyed, requests, module, monkeypatch):
    monkeypatch.setattr(module, "_interrupted", lambda: True)
    seen = requests(failure(503))

    assert keyed.search("q")["success"] is False
    assert len(seen) == 1


def test_a_search_fits_the_call_budget(keyed, requests, module, monkeypatch):
    monkeypatch.setattr(module, "CALL_BUDGET", 6.0)
    seen = requests(results())

    keyed.search("q")

    assert seen[0].extensions["timeout"]["read"] <= 6.0


def test_a_retried_search_sends_no_cookie_back(keyed, requests):
    replies = [httpx.Response(429, headers=SET_COOKIES), httpx.Response(200, json={"results": []})]
    seen = requests(lambda r: replies.pop(0))

    assert keyed.search("q")["success"] is True
    assert len(seen) == 2 and "cookie" not in seen[1].headers


# --- extract is not built yet --------------------------------------------------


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


SEARCH_FIXTURES = sorted((ROOT / "tests" / "fixtures").glob("search_*.json"))


@pytest.mark.parametrize("path", SEARCH_FIXTURES, ids=lambda p: p.stem)
def test_each_recorded_search_goes_through_the_parser(keyed, requests, path):
    body = json.loads(path.read_text(encoding="utf-8"))["body"]
    requests(lambda r: recorded(path.stem))

    result = keyed.search("q", limit=20)

    if "error" in body:
        assert result["success"] is False and "Perplexity returned HTTP" in result["error"]
        return
    web = result["data"]["web"]
    assert [hit["url"] for hit in web] == [r["url"] for r in body["results"]]
    assert [hit["description"] for hit in web] == [r["snippet"] for r in body["results"]]
    assert [hit.get("date") for hit in web] == [r.get("date") for r in body["results"]]
    assert [hit.get("last_updated") for hit in web] == [r.get("last_updated") for r in body["results"]]
    assert [hit["position"] for hit in web] == list(range(1, len(web) + 1))

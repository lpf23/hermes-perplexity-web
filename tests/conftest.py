"""Fixtures shared by the test files: the plugin installed through Hermes' real discovery, a mocked
HTTP transport, and controllable waits and clocks."""

import asyncio
import sys

import httpx
import pytest
from support import KEY, install


def pytest_configure(config):
    config.addinivalue_line("markers", "live: calls the real Perplexity API; needs PLEXITY_LIVE_KEY")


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
    """Retries and the gaps between extract requests take 0 seconds, unless a test sets its own.

    Only tests that use the ``provider`` fixture (directly or through another) get this."""
    if "provider" in request.fixturenames:
        mod = request.getfixturevalue("module")
        monkeypatch.setattr(mod, "RETRY_DELAYS", (0.0, 0.0))
        monkeypatch.setattr(mod, "RETRY_AFTER_MAX", 0.0)
        if "fake_clock" not in request.fixturenames:  # that one keeps the real pacing
            monkeypatch.setattr(mod, "_pace_interval", lambda rate: 0.0)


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


class FakeClock:
    """``time.monotonic`` for the plugin that only moves when it waits (or a test moves it)."""

    def __init__(self):
        self.now = 1000.0
        self.waits = []

    def monotonic(self):
        return self.now

    async def apause(self, seconds):
        self.waits.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)
        return True


@pytest.fixture
def fake_clock(module, monkeypatch):
    """A fake clock driving every wait, retry and pacing gap. Pacing stays real."""
    clock = FakeClock()
    monkeypatch.setattr(module.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(module, "_apause", clock.apause)
    monkeypatch.setattr(module, "_jitter", lambda delay: delay)
    monkeypatch.setattr(module, "RETRY_DELAYS", (1.0, 3.0))
    monkeypatch.setattr(module, "RETRY_AFTER_MAX", 10.0)
    return clock

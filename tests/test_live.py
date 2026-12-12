"""Smoke tests against the real Perplexity API. They spend money (well under a cent a run), so they
are skipped unless ``PLEXITY_LIVE_KEY`` holds a key; use a separate key with a low spending limit,
never a profile's key. Run them on purpose, with plain pytest from a Hermes checkout:

    read -rs PLEXITY_LIVE_KEY && export PLEXITY_LIVE_KEY
    python -m pytest /path/to/hermes-perplexity-web/tests/test_live.py -m live -p no:cacheprovider
"""

import asyncio
import os

import pytest

LIVE_KEY = os.environ.get("PLEXITY_LIVE_KEY", "").strip()

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not LIVE_KEY, reason="set PLEXITY_LIVE_KEY to call the real Perplexity API"),
]


@pytest.fixture
def live(provider, monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", LIVE_KEY)
    return provider


def test_a_fast_search_returns_a_hit_with_a_url(live):
    result = live.search("Hermes Agent Nous Research", limit=3)

    assert result["success"] is True, result.get("error")
    hits = result["data"]["web"]
    assert hits and all(hit["url"].startswith("http") for hit in hits)


def test_extracting_example_com_returns_its_markdown(live):
    [doc] = asyncio.run(live.extract(["https://example.com"]))

    assert "error" not in doc, doc.get("error")
    assert "Example Domain" in doc["content"]
    assert doc["title"] == "Example Domain"


def test_a_bad_key_gets_the_key_hint(provider, monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "pplx-not-a-real-key-0000")

    result = provider.search("q")
    [doc] = asyncio.run(provider.extract(["https://example.com"]))

    assert result["success"] is False and "PERPLEXITY_API_KEY" in result["error"]
    assert "PERPLEXITY_API_KEY" in doc["error"]
    assert LIVE_KEY not in result["error"] + doc["error"]

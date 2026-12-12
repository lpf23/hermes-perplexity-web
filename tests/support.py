"""Helpers shared by the test files. Fixtures are in conftest.py."""

import json
import shutil
import time
from pathlib import Path

import httpx

PLUGIN = "hermes-perplexity-web"
KEY = "pplx-test-0123456789"
ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = ROOT / "tests" / "fixtures"
URL = "https://api.perplexity.test/endpoint"
CONTEXT_URL = "https://api.perplexity.ai/v1/context"
SET_COOKIES = [("set-cookie", "__cf_bm=abc; Path=/; Secure"), ("set-cookie", "__cflb=def; Path=/")]


def install(tmp_path, monkeypatch, web=None, bundled=None):
    """Install this checkout as a user plugin in a throwaway profile and discover it.

    ``bundled`` is the folder Hermes loads its bundled plugins from; by default an empty one."""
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
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled or tmp_path / "empty-bundled"))
    for name in ("PERPLEXITY_API_KEY", "PLEXITY_SEARCH_TYPE", "PLEXITY_CONTEXT_TIER"):
        monkeypatch.delenv(name, raising=False)
    from hermes_cli.plugins import _ensure_plugins_discovered
    from agent.web_search_registry import get_provider

    _ensure_plugins_discovered(force=True)
    return get_provider("plexity")


def error(status, **headers):
    return httpx.Response(status, json={"error": {"message": "no", "type": "x", "code": status}}, headers=headers)


def send(module, budget=None):
    budget = module.CALL_BUDGET if budget is None else budget
    with httpx.Client() as client:
        return module._send(client, URL, {}, {}, time.monotonic() + budget, "search")


def sent(request):
    return json.loads(request.content)


def fixture(name):
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def as_response(record):
    """A fixture's request/response record as an httpx response."""
    headers = {k: v for k, v in record["headers"].items() if k != "content-length"}
    return httpx.Response(record["status"], json=record["body"], headers=headers)


def recorded(name):
    """A Phase 0 fixture as an httpx response."""
    return as_response(fixture(name))

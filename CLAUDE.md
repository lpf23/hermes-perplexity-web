# CLAUDE.md

`hermes-perplexity-web` is a Hermes Agent web backend, provider name `plexity`. It sends `web_search` to Perplexity's Search API (`POST /search`) and `web_extract` to its Context API (`POST /v1/context`, which returns whole pages as Markdown). It is derived from `hermes-deepseek-web` 0.2.0 (MIT, Adolanium); keep both copyright lines in `LICENSE`.

It runs in production in two of the maintainer's Hermes installs (the `assistant` profile on orang-mint and the agent on midnightcruiser), installed with `hermes plugins install lpf23/hermes-perplexity-web` (no `--ref`), so it tracks `main`. An installed copy moves to the newest `main` when `hermes plugins update hermes-perplexity-web` runs, or on its own if the profile turned on `plugins.auto_apply` (off by default; otherwise the gateway only checks once a day and logs that an update exists). **Treat every merge to `main` as able to reach production.**

## Layout

| Path | What it is |
|---|---|
| `provider.py` | Everything: constants, retry machinery, search, extract |
| `__init__.py` | `register(ctx)`; registers `PlexityWebSearchProvider` |
| `plugin.yaml` | Manifest. `version` must equal `VERSION` in `provider.py` (a test checks) |
| `tests/conftest.py` | Fixtures: `provider`, `module`, `keyed`, `requests`, `waits`, `fake_clock`, autouse `instant_retries` |
| `tests/support.py` | Helpers (`install`, `recorded`, `sent`, …) imported by the test files |
| `tests/test_provider.py` | Registration, search, retry machinery, error hints, fixture checks |
| `tests/test_extract.py` | Extract: batching, pacing, per-URL statuses, budget, titles, dates, redirects |
| `tests/test_live.py` | Real API; skipped unless `PLEXITY_LIVE_KEY` is set |
| `tests/fixtures/*.json` | Phase 0 live captures (Dec 2026), key and cookies removed, text cut to 200 chars |
| `scripts/test.sh` | Wraps Hermes's `scripts/run_tests.sh` |

The design history, API findings and decisions are in the maintainer's "Hermes Perplexity Web Plugin Plan" doc, not in this repo. Ask for it if you need the background.

## Running the tests

They need **Python 3.14** (Hermes's core dependencies require it) and a Hermes Agent source checkout. They never touch the network.

```sh
# Once: Hermes at a pinned ref, installed from its lockfile (as CI does)
git clone https://github.com/NousResearch/hermes-agent.git ../hermes
cd ../hermes && git checkout 064c0c9df2d1df27a813b5978bcd11fd757dcb2d   # v1.1.0
UV_PROJECT_ENVIRONMENT=../hermes-venv uv sync --frozen --group dev --python 3.14
cd -

# Every time
HERMES_SOURCE=../hermes HERMES_PYTHON=../hermes-venv/bin/python HERMES_HOME=$(mktemp -d) bash scripts/test.sh
(cd ../hermes && ../hermes-venv/bin/python -m hermes_cli.main plugins validate "$OLDPWD" --install-deps)
```

- CI (`.github/workflows/tests.yml`) runs both commands against Hermes **v0.21.6** (the `requires_hermes` floor) and **v1.1.0** (the version in production). Both must pass. Plain pip can't resolve Hermes v1.0+; use `uv sync --frozen`.
- Expected skips: on 0.21.6, two tests that need Hermes 1.0 features (`is_origin_http_error`, `_gate_final_urls`); on both, the 3 live tests.
- The validator's warning about the private `tools.context.is_interrupted` import is accepted (decided Dec 12, 2026). Don't "fix" it.
- Live tests: plain pytest with `-m live` (Hermes's config deselects `live`, and `scripts/test.sh` may blank env vars). Use the low-limit test key, never a profile key; see the README. Don't run them unless asked: they spend money.

## Rules for changes

**Secrets and privacy**
- The key is read only through `agent.secret_scope.get_secret` (per profile). Never log it, put it in an error, or send it anywhere but `api.perplexity.ai`.
- **Secret check:** `.githooks/pre-commit` stops commits that look like they contain a secret. Git leaves it off in a new clone until you run `git config core.hooksPath .githooks` there. Never use `--no-verify` to get past it; show Lee the match instead. `.githooks/secret-patterns` and `.claude/hooks/guard.sh` hold the same patterns, so add a new key format to both.
- Every `httpx` client is built with `**_client_options()`, whose cookie jar refuses all cookies.
- Headers: only `Accept`, `Authorization` and `User-Agent: hermes-perplexity-web/<version>`. No `X-Pplx-Integration`, no referrer.
- Error text shown to the model is short, says what to do, and is capped at 300 characters (`_MESSAGE_MAX`).

**Payloads are exact**
- `/search` silently ignores unknown fields, so a typo fails quietly. `/v1/context` rejects unknown fields with a 400. Tests assert the exact body; update them with any payload change.
- Search: `{query, max_results, search_type, max_tokens_per_page}`. Extract: `{urls, formats: ["markdown"], timeout_ms}`.

**Time budget**
- One call, all attempts and waits included, ends within `CALL_BUDGET` (100 s), under Hermes's 120 s `web.extract_timeout`. Don't add waits or requests outside it.
- `timeout_ms` = the attempt's HTTP timeout − `TIMEOUT_MARGIN`; an attempt only starts with ≥ `MIN_ATTEMPT_TIME` left. A test guards this invariant.
- Extract request starts are paced by `_Pacer` (tier 0: 1.1 s apart), retries included. Batch size comes from `CONTEXT_TIERS`; too many URLs is a 400, not a 429.
- Retries: 408, 429, 5xx and connect errors, at most twice; 504 once; never read timeouts or other 4xx. Respect `/stop` (`_interrupted()`).

**Extract documents**
- One document per requested URL, in request order. Match results to URLs by position *and* `url`; anything else is "no result".
- `url` is Perplexity's `source_url` when it's a usable http(s) URL (so Hermes 1.0+ re-checks redirect targets); the requested URL stays in `metadata.sourceURL`, which Hermes caches under.
- `metadata` copies only `METADATA_KEYS`. Perplexity sends dozens of page meta tags; don't pass them through.
- Hermes gives the model only `url`, `title`, `content`, `error`. Anything the model must see goes in `content`, like the dates line (`_dates_line`), which copies only `YYYY-MM-DD` values so a page can't inject text.
- Title rule: Perplexity's title only if `origin` is `live` or the title appears in the Markdown, else the Markdown's first line (cached titles can belong to another page).
- `crawl_failed` with a site status becomes `HTTP <code> from origin: …`, the form Hermes 1.0+ reads as the page's own answer.

**Naming**
- Provider name stays `plexity`, never `perplexity` (Hermes bundles that one, and its registry lets one replace the other). Settings use the `PLEXITY_` prefix; the key is the shared `PERPLEXITY_API_KEY`.

## Tests: conventions

- Mock the network with the `requests` fixture (`httpx.MockTransport`); never call the real API outside `test_live.py`.
- `instant_retries` (autouse) zeroes backoff and pacing. For timing, use `fake_clock`: it keeps real pacing and advances a fake `time.monotonic` on each wait. `waits` records retry waits without sleeping.
- Hermes-version-specific checks use `pytest.importorskip` / `hasattr` skips, so they pass on both pins.
- Every fixture in `tests/fixtures/` goes through the parser with its expectation listed in `test_extract.py` (`EXPECTED`, `DATES`). A new fixture needs an entry there; `test_fixture_has_the_probe_format_and_no_secrets` checks it holds no key, cookie or `cf-*` header.
- When a change matters, check the tests catch it: break the code and confirm something fails.

## Workflow

- Work on a branch and push it; the maintainer reviews and merges the PR. Don't merge, and don't push to `main`.
- Before pushing: tests and validation pass on both Hermes pins, and `ruff check --select F,E9,B` is clean apart from deliberate pairwise `zip(x, x[1:])`.
- A behaviour change updates the README (it documents costs, limits, privacy and the coexistence with the bundled `perplexity` backend) and, for a release, `version` in both `plugin.yaml` and `provider.py`.
- Hermes CLI commands in docs and instructions are written as plain `hermes …` (the maintainer's shell wraps it), e.g. `hermes plugins update hermes-perplexity-web`.

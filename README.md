# Hermes Perplexity Web

A web backend for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that sends `web_search` to Perplexity's Search API and `web_extract` to its Context API, which returns **whole pages as Markdown**. It registers a provider named `plexity` and adds no tools of its own: the agent keeps calling `web_search` and `web_extract`, and Hermes routes them here when you choose this backend.

Version 0.1.0. Needs Hermes Agent 0.21.6 or later and a Perplexity API key.

## Install

```sh
hermes plugins install lpf23/hermes-perplexity-web
```

Put `PERPLEXITY_API_KEY` in the `.env` of the profile that should use it, or set it with `hermes tools`. The plugin reads the key and its settings through Hermes's secret scope, so each profile keeps its own. Get a key at [console.perplexity.ai](https://console.perplexity.ai/project/keys).

Then choose it explicitly in that profile's `config.yaml`:

```yaml
web:
  search_backend: plexity
  extract_backend: plexity
```

Set only one of them to keep your current provider for the other.

## Hermes's own `perplexity` backend

Hermes bundles a backend named `perplexity`. Both are installed side by side: this plugin uses the name `plexity` so neither replaces the other. They read the **same** `PERPLEXITY_API_KEY`, so in a profile with that key both show as available, and Hermes may pick either if you leave the backends unset. Always set `search_backend` and `extract_backend` as above.

What differs:

| | Bundled `perplexity` | `plexity` (this plugin) |
| --- | --- | --- |
| Extract | Passages relevant to a query guessed from the URL's path | The whole page as Markdown, with title and dates |
| Result dates | Dropped | `date` and `last_updated` on each search result |
| Retries | None | 429s, 5xx and failed connections, within a time budget |
| Errors | Perplexity's raw response | A short message saying what to do |
| Without a key | Can route search through the Nous gateway | Does nothing; nothing goes through Nous |
| Extra headers | `X-Pplx-Integration`, a Hermes referrer | Only `User-Agent: hermes-perplexity-web/<version>` |

## Settings

Both go in the profile's `.env`, next to the key.

| Setting | Values | Default |
| --- | --- | --- |
| `PLEXITY_SEARCH_TYPE` | `fast` or `web`. `web` costs five times as much and may give better results | `fast` |
| `PLEXITY_CONTEXT_TIER` | Your Perplexity usage tier, `0` to `5`. Sets the extract batch size and pace (see below) | `0` |

An unknown value falls back to the default and logs a warning. Only raise the tier once Perplexity shows your account at that tier: sending more URLs than it allows fails the whole batch.

## Search

- Each result has a title, URL and snippet (up to about 1,100 characters, from `max_tokens_per_page: 256`), plus `date` and `last_updated` when Perplexity gives them.
- 1 to 20 results; a missing or odd limit means 5.
- Queries can be up to 8,192 characters, Perplexity's limit. Longer or empty queries are refused without a request.
- The query is sent as written. Operators such as `site:` and `after:` are not turned into Perplexity's filter fields; Perplexity may still honour some of them as written.

## Extract

- Each URL comes back as a document with the page's Markdown and title. Its metadata keeps only `source_url` (after redirects), `published_date`, `origin` (`live` or `cached`), `fetched_at` and `language`.
- **Redirects:** a page's `url` is where Perplexity ended up after redirects (its `source_url`), when that is a usable http(s) URL; the URL that was asked for stays in `metadata.sourceURL`, which Hermes caches the page under. On Hermes 1.0 and later this makes Hermes run its website policy and private-address checks on the redirect target too, so a redirect to a blocked site is refused. Hermes 0.21.6 doesn't check redirect targets.
- **Dates:** Hermes passes only a document's URL, title and content to the model, so the content starts with a short line when there's something to say about how current the page is, for example `[Published: 2026-10-15 · Perplexity's cached copy from 2026-12-10]`. Only dates are copied into it. A live page with no published date gets no line.
- **Titles:** a cached copy can carry another page's title, so Perplexity's title is used only when the page was fetched live or the title appears in the Markdown. Otherwise the title is the Markdown's first line, without `#`, cut to 200 characters.
- **Batches:** URLs go in batches sized by your tier, in order. Request starts are spaced by the tier's rate (plus 0.1 s); batches may overlap.

  | Tier | URLs per request | Requests a second |
  | --- | --- | --- |
  | 0 (default) | 10 | 1 |
  | 1–3 | 15 | 3 |
  | 4–5 | 25 | 5 |

- **Each URL gets its own result.** A page that is blocked, has no text, or fails doesn't affect the others:

  | Perplexity's status | What the agent gets | Retried |
  | --- | --- | --- |
  | `blocked`, `bot_challenge` | The site blocks Perplexity's fetcher; try another backend | No |
  | `no_text`, `no_content` | The page has no readable text | No |
  | `crawl_failed` | `HTTP 404 from origin: …` when the site answered with an error code; otherwise "could not fetch" | No |
  | `invalid_url`, `persistent_error`, anything new | Could not fetch, with the status | No |
  | `crawl_timeout`, `transient_error`, `internal_error` | Try again later | Once, in one follow-up batch of just those URLs |

- Only `http://` and `https://` URLs of up to 8,192 characters, without a username or password, are sent. Others are refused before any request and don't take a batch slot.
- An error for a whole request (bad key, out of credit, a 400) fails only that batch's URLs. Other batches still return.

## Limits, retries and timing

- Rate limits (429), server errors (5xx) and failed connections are retried up to twice, waiting 1 then 3 seconds or Perplexity's `Retry-After` (up to 10 s), lengthened by a random 0–50%. A 504 is retried once. Read timeouts and errors that need a changed request (400, 401, 403) are not retried. A final error says how many tries were made.
- A stopped agent (`/stop`) ends any wait at once and sends nothing more.
- Each request times out after 60 seconds. Each extract request also asks Perplexity to stop fetching 3 seconds before that (`timeout_ms`), so slow pages come back as `crawl_timeout` rather than losing the whole batch.
- One search or extract call, retries and waits included, ends within 100 seconds, inside Hermes's `web.extract_timeout` (120 s by default). Batches that would start too late come back asking the agent to extract those URLs again. If you lower `web.extract_timeout` below about 110 seconds, lower `CALL_BUDGET` in `provider.py` to match.
- Search is limited to 50 requests a second per account, on every tier; one agent won't reach it.

## Costs

Perplexity bills your API credit, only for successful work. Prices as of December 2026; check Perplexity's pricing before relying on them.

| | Price | Billed for |
| --- | --- | --- |
| Search, `fast` (default) | $1 per 1,000 requests | Each successful search |
| Search, `web` | $5 per 1,000 requests | Each successful search |
| Extract | $1 per 1,000 URLs | Each URL returned `ok`; failed URLs are free |

Rate-limited (429) requests are not billed, so retries cost nothing. The cost of each extract batch is logged at INFO level; it is never shown to the model. When the credit runs out, errors say to top up at [console.perplexity.ai](https://console.perplexity.ai).

## Privacy

```text
Hermes web_search / web_extract  →  api.perplexity.ai (Perplexity, US)  →  results or pages
```

- **What leaves your machine:** the agent's search queries and every URL it reads go to Perplexity, a US company. Perplexity fetches the pages from its own servers, so `web_extract` can't reach your LAN. A page may be served from Perplexity's cache, up to 2 days old.
- **Your key** is sent to Perplexity as a bearer token. The plugin reads it only through Hermes and never stores, logs or returns it in an error.
- **No cookies:** Perplexity's API sets Cloudflare cookies; the plugin's HTTP client refuses them all, so nothing links one request to the next.
- **Nothing else:** no files read or written, no shell commands, no background processes, no telemetry, nothing sent to Nous.
- **Hermes's keyless rescue:** when every result of a search or extract call fails (for example a wrong key, no credit, or every page blocked), Hermes itself may resend the query or URLs through its keyless backends (Exa, Parallel, Firecrawl, Keenable). That is Hermes's `web.keyless_rescue` setting, on by default, not this plugin. Set `web.keyless_rescue: false` to keep those requests with Perplexity. Pages that failed with `HTTP … from origin` don't trigger it on Hermes 1.0 and later.

## Tests

The tests use Hermes's real plugin discovery with a mocked HTTP transport, so they make no network calls and cost nothing. They need Python 3.14 and a Hermes Agent source checkout:

```sh
HERMES_SOURCE=/path/to/hermes-agent bash scripts/test.sh
```

Then check the plugin as Hermes does:

```sh
hermes plugins validate . --install-deps
```

CI runs both on every push, against Hermes 0.21.6 and 1.0.2 on Python 3.14.

`tests/fixtures/` holds live responses recorded on 2026-12-11, with snippets and Markdown cut to 200 characters; the tests replay each one through the parser. The payloads of the four curl captures were filled in from the commands that made them.

`tests/test_live.py` calls the real API and is skipped unless `PLEXITY_LIVE_KEY` is set. A run costs well under a cent. Use a separate key with a low spending limit, never a profile's key, and run it with plain pytest from a Hermes checkout:

```sh
read -rs PLEXITY_LIVE_KEY && export PLEXITY_LIVE_KEY
python -m pytest /path/to/hermes-perplexity-web/tests/test_live.py -m live -p no:cacheprovider
unset PLEXITY_LIVE_KEY
```

## License

[MIT](LICENSE). Derived from [hermes-deepseek-web](https://github.com/Adolanium/hermes-deepseek-web) by Adolanium.

This is an independent community plugin, not affiliated with or endorsed by Perplexity or Nous Research.

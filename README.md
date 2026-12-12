# Hermes Perplexity Web

A web backend for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that sends `web_search` to Perplexity's Search API, as a provider named `plexity`. `web_extract` through its Context API is next.

**Status: 0.1.0, in progress. Search works; extract is not implemented yet** and sends nothing. Don't set it as the extract backend: name another one in `web.extract_backend`, so Hermes doesn't pick this one by itself.

## Search

- Each result has a title, URL and snippet (up to about 1,100 characters), plus `date` and `last_updated` when Perplexity gives them.
- At most 20 results. The query is sent as written; operators such as `site:` are not translated into Perplexity's filters.
- `PLEXITY_SEARCH_TYPE` in the profile's `.env` picks `fast` (default, $1 per 1,000 searches) or `web` ($5 per 1,000).
- Queries go to Perplexity, a US company.

Hermes already bundles a backend named `perplexity`. This plugin uses its own name, so both can be installed. They share `PERPLEXITY_API_KEY`, so a profile using this plugin must set the backends explicitly:

```yaml
web:
  search_backend: plexity
```

## Tests

The tests use Hermes's real plugin discovery with a mocked HTTP transport, so they make no network calls and cost nothing. They need Python 3.14 and a Hermes Agent source checkout:

```sh
HERMES_SOURCE=/path/to/hermes-agent bash scripts/test.sh
```

`tests/fixtures/` holds live responses recorded on 2026-12-11, with snippets and Markdown cut to 200 characters. The payloads of the four curl captures were filled in from the commands that made them.

## License

[MIT](LICENSE). Derived from [hermes-deepseek-web](https://github.com/Adolanium/hermes-deepseek-web) by Adolanium.

This is an independent community plugin, not affiliated with or endorsed by Perplexity or Nous Research.

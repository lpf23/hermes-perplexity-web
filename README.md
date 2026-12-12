# Hermes Perplexity Web

A web backend for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that will send `web_search` to Perplexity's Search API and `web_extract` to its Context API, as a provider named `plexity`.

**Status: 0.1.0 skeleton. Search and extract are not implemented yet** and send nothing. Don't set it as a backend.

Hermes already bundles a backend named `perplexity`. This plugin uses its own name, so both can be installed. They share `PERPLEXITY_API_KEY`, so a profile using this plugin must set the backends explicitly once it works:

```yaml
web:
  search_backend: plexity
  extract_backend: plexity
```

## Tests

The tests use Hermes's real plugin discovery with a mocked HTTP transport, so they make no network calls and cost nothing. They need Python 3.14 and a Hermes Agent source checkout:

```sh
HERMES_SOURCE=/path/to/hermes-agent bash scripts/test.sh
```

`tests/fixtures/` holds live responses recorded on 2026-12-11, with snippets and Markdown cut to 200 characters. For the four captures made with curl, the request payload was not saved; each says what is known in `request.note`.

## License

[MIT](LICENSE). Derived from [hermes-deepseek-web](https://github.com/Adolanium/hermes-deepseek-web) by Adolanium.

This is an independent community plugin, not affiliated with or endorsed by Perplexity or Nous Research.

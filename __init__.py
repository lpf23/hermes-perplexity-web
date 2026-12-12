"""Perplexity Search & Context backend for Hermes' web_search and web_extract tools."""


def register(ctx):
    from .provider import PlexityWebSearchProvider

    ctx.register_web_search_provider(PlexityWebSearchProvider())

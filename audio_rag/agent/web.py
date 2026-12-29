"""
web.py  -  finding and reading things on the internet

Job:   a query  ->  a few search results with links and short excerpts
       a link   ->  the text of that page (web page, online PDF or code file)

Tavily does both: it is a search service made for language models, so it returns
clean text instead of HTML. It reads PDFs and GitHub files too. A search or a page
costs about 1 credit; the free plan has 1,000 a month. The key is TAVILY_API_KEY in .env.

Every result starts with its link, so the answer can cite where a fact came from.
"""

import requests
import tavily
from tavily import errors

from audio_rag import config

# Everything that can go wrong at Tavily's side or on the way there.
FAILURES = (requests.RequestException, errors.BadRequestError, errors.ForbiddenError, errors.InvalidAPIKeyError,
            errors.MissingAPIKeyError, errors.TimeoutError, errors.UsageLimitExceededError)


# Goes back to Claude under every search. A reminder at this moment works better
# than the same rule in the system prompt, thousands of words earlier.
EXCERPTS_NOTE = ("[These are short excerpts. To explain, summarize or compare something, "
                 "first open its original paper or repository with read_web_page.]")


class WebError(Exception):
    """The search or the page did not work; the message says why."""


def search(query: str) -> str:
    """The best matching pages: title, link and a short excerpt of each."""
    try:
        found = tavily.TavilyClient().search(query, max_results=config.WEB_RESULTS)["results"]
    except FAILURES as error:
        raise WebError(f"Web search failed ({type(error).__name__}: {error}).") from error
    if not found:
        raise WebError("No web results. Try other words.")
    results = [f"{page['title']}\n{page['url']}\n{page['content']}" for page in found]
    return "\n\n".join([*results, EXCERPTS_NOTE])


def read(url: str) -> str:
    """The text of one page, cut off after config.WEB_PAGE_WORDS words."""
    if not url.startswith(("https://", "http://")):
        raise WebError("The link must start with https:// or http://.")
    try:
        pages = tavily.TavilyClient().extract([url], format="text")["results"]
    except FAILURES as error:
        raise WebError(f"Could not read {url} ({type(error).__name__}: {error}).") from error
    if not pages or not pages[0]["raw_content"]:
        raise WebError(f"Could not read {url}. Try another source.")
    return f"{url}\n{cut(pages[0]['raw_content'], config.WEB_PAGE_WORDS)}"


def cut(text: str, max_words: int) -> str:
    """Keep the start of a long page. Line breaks stay: code needs them."""
    kept, words = [], 0
    for line in text.splitlines():
        words += len(line.split())
        if words > max_words:
            return "\n".join(kept) + f"\n[The page is longer; only its first {max_words:,} words are shown.]"
        kept.append(line)
    return "\n".join(kept)

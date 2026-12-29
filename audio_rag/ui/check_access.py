"""
check_access.py  -  can this machine reach everything the agent needs?

Run once on a new machine, inside a job on Great Lakes (compute nodes reach the
internet differently from login nodes):
    python -m audio_rag.ui.check_access

It makes one tiny Claude call (far less than a cent) and one Tavily search
(1 of the 1,000 free credits a month) to test both API keys.
"""

import anthropic

from audio_rag import config
from audio_rag.agent import web


def check_claude() -> str:
    """Send Claude one tiny message. Returns OK, or FAILED with what to fix."""
    try:
        anthropic.Anthropic(max_retries=0, timeout=30).messages.create(
            model=config.AGENT_MODEL, max_tokens=1000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": "Reply with: ok"}],
        )
        return "OK"
    except anthropic.AuthenticationError:
        return "FAILED: the key is wrong. Check ANTHROPIC_API_KEY in .env"
    except anthropic.APIConnectionError as error:
        return f"FAILED: no connection ({error.__cause__ or error})"
    except anthropic.APIStatusError as error:
        return f"FAILED: {error.message}"    # e.g. no credit left on the account
    except (anthropic.AnthropicError, TypeError) as error:
        return f"FAILED: no key found. Add ANTHROPIC_API_KEY to .env ({error})"


def check_web() -> str:
    """Do one web search with Tavily. Returns OK, or FAILED with what to fix."""
    try:
        web.search("audio watermarking")
        return "OK"
    except web.WebError as error:
        return f"FAILED: {error} Check TAVILY_API_KEY in .env"


if __name__ == "__main__":
    print(f"{'Claude (' + config.AGENT_MODEL + ')':<30} {check_claude()}", flush=True)
    print(f"{'Web search (Tavily)':<30} {check_web()}", flush=True)

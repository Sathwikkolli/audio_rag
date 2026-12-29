"""
check_access.py  -  can this machine reach everything the agent needs?

Run once on a new machine, inside a job on Great Lakes (compute nodes reach the
internet differently from login nodes):
    python check_access.py

It makes one tiny Claude call (far less than a cent) to test the API key, and
opens the sites the web tools will need (plan step 3).
"""

import anthropic
import httpx2    # installed together with anthropic

import config

SITES = ["https://api.tavily.com", "https://api.github.com", "https://arxiv.org"]


def check_claude() -> str:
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


def check_site(url: str) -> str:
    try:
        httpx2.get(url, timeout=30)    # any answer counts, even "404": the site is reachable
        return "OK"
    except httpx2.HTTPError as error:
        return f"FAILED: {error}"


if __name__ == "__main__":
    print(f"{'Claude (' + config.AGENT_MODEL + ')':<30} {check_claude()}", flush=True)
    for site in SITES:
        print(f"{site:<30} {check_site(site)}", flush=True)

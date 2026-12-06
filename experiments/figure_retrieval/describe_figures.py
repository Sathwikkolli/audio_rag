"""
describe_figures.py  -  STEP 2: a vision LLM writes a text description of every figure.

This is the "ground the image to text" approach: once a figure is described in
words, the normal TEXT embedder (BGE) can search it, in the same vector space as
the paper text.

Descriptions are CACHED in work/descriptions.json:
    - each figure is described once, ever (re-running only does the missing ones)
    - if the run stops (rate limit, network, job time limit), just run it again

Run:
    python describe_figures.py            # describe all figures
    python describe_figures.py --limit 5  # only 5 (for a quick test)
"""

import argparse
import base64
import json
import re
import sys
import time

from groq import Groq, RateLimitError

import settings


def load_cache() -> dict:
    if settings.DESCRIPTIONS_FILE.exists():
        return json.loads(settings.DESCRIPTIONS_FILE.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict) -> None:
    # Write to a temp file first, then rename: a crash mid-write can't corrupt the cache.
    tmp = settings.DESCRIPTIONS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(settings.DESCRIPTIONS_FILE)


def describe(client: Groq, image_path) -> str:
    """Send one figure image to the vision model and return its description."""
    image_b64 = base64.b64encode(image_path.read_bytes()).decode()
    for attempt in range(6):
        try:
            response = client.chat.completions.create(
                model=settings.VLM_MODEL,
                max_completion_tokens=settings.VLM_MAX_TOKENS,
                temperature=0.0,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": settings.VLM_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    ],
                }],
            )
            text = response.choices[0].message.content or ""
            # Some reasoning models wrap their thinking in <think>...</think>; drop it.
            return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        except RateLimitError:
            wait = 15 * (attempt + 1)
            print(f"    rate limited, waiting {wait}s ...")
            time.sleep(wait)
    raise RuntimeError("Still rate limited after several retries. Re-run later; finished figures are cached.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="describe at most N new figures")
    args = parser.parse_args()

    if not settings.GROQ_API_KEY:
        sys.exit("GROQ_API_KEY is not set (put it in the repo's .env file).")
    figures = json.loads(settings.MANIFEST_FILE.read_text(encoding="utf-8"))
    cache = load_cache()
    todo = [f for f in figures if f["id"] not in cache][: args.limit]
    print(f"{len(figures)} figures, {len(cache)} already described, describing {len(todo)} now")

    client = Groq(api_key=settings.GROQ_API_KEY)
    for i, fig in enumerate(todo, start=1):
        cache[fig["id"]] = describe(client, settings.EXPERIMENT_DIR / fig["image"])
        save_cache(cache)  # save after EVERY figure, so no work is ever lost
        print(f"  [{i}/{len(todo)}] {fig['id']}: {cache[fig['id']][:90]}...")
        time.sleep(settings.VLM_PAUSE_SECONDS)

    print(f"\ndone: {len(cache)}/{len(figures)} figures described -> {settings.DESCRIPTIONS_FILE}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

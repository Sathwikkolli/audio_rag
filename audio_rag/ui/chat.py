"""
chat.py  -  talk to the research agent in the terminal

Run (needs the index: python -m audio_rag.rag.build_index, and ANTHROPIC_API_KEY in .env):
    python -m audio_rag.ui.chat

Type a question, 'new' for a fresh conversation, 'exit' to quit.
Follow-up questions work: the agent sees the whole conversation.

This file only prints. All the thinking happens in agent.py, so the web page
can later replace this file without touching the agent.
"""

import sys


def show(event: dict) -> None:
    """Print one event from Agent.ask()."""
    if event["type"] == "text":
        print(event["text"], end="", flush=True)
    elif event["type"] == "tool":
        details = ", ".join(f"{key}={value!r}" for key, value in event["input"].items())
        print(f"\n  → {event['name']}({details})", flush=True)
    elif event["type"] == "result":
        outcome = event["text"] if event["error"] else f"{len(event['text'].split()):,} words"
        print(f"    {outcome}", flush=True)
    elif event["type"] == "done":
        print(f"\n\n  (cost: ${event['cost']:.4f})\n")


def main() -> None:
    """Load the index once, then chat until the user types exit. Unlike ask.py, one Agent
    lives through the whole chat, so follow-up questions work."""
    sys.stdout.reconfigure(encoding="utf-8")

    print("Loading model and index (can take a few minutes on Great Lakes)...", flush=True)
    # Imported here so the line above is printed first: these imports are the slow part.
    import anthropic

    from audio_rag import config
    from audio_rag.rag import embedder  # noqa: F401  loads BGE now instead of during the first question
    from audio_rag.agent.agent import Agent, AgentStopped
    from audio_rag.rag.hybrid_search import HybridSearcher
    from audio_rag.rag.store import load_index

    try:
        searcher = HybridSearcher(load_index())
    except FileNotFoundError as error:
        print(error)
        return
    agent = Agent(searcher)
    print(f"Ready: {len(agent.toolbox.papers)} papers, model {config.AGENT_MODEL}.")
    print("Ask a question. 'new' starts a fresh conversation, 'exit' quits.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            break
        if question.lower() == "new":
            agent = Agent(searcher)
            print("Started a new conversation.\n")
            continue

        try:
            for event in agent.ask(question):
                show(event)
        except KeyboardInterrupt:
            print("\n[stopped]\n")
        except (AgentStopped, anthropic.APIError) as error:
            # The agent has already forgotten the failed question, so just ask again.
            print(f"\n[{type(error).__name__}: {error}]\n")

    print("Bye!")


if __name__ == "__main__":
    main()

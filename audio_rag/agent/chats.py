"""
chats.py  -  saved chats

Job:   a conversation  <->  a folder on this computer

    chats/20261228-201500-a1b2/
        chat.json     everything needed to continue: what Claude saw + what the page showed
        title.txt     the first question, for the list in the sidebar
        my_paper.pdf  PDFs attached to this chat

Two versions of the conversation are saved. "messages" is what is sent to Claude, thinking
and tool results included; it must come back exactly as it was, together with its system
prompt and tool list, or Claude's earlier reasoning is no longer valid. "shown" is what
the page displays.

To delete a chat, delete its folder. chats/ is in .gitignore: it contains text from papers.
"""

import json
import re
import shutil

from audio_rag import config
from audio_rag.agent.agent import Agent


def save(agent: Agent, shown: list[dict], title: str) -> None:
    """Called after every finished answer; overwrites the chat's earlier version."""
    folder = config.CHATS_DIR / agent.id
    folder.mkdir(parents=True, exist_ok=True)

    uploads = agent.toolbox.uploads
    for name, upload in uploads.items():
        if not (folder / f"{name}.pdf").exists():
            shutil.copyfile(upload.path, folder / f"{name}.pdf")
    if not (folder / "title.txt").exists():
        (folder / "title.txt").write_text(" ".join(title.split())[:80], encoding="utf-8")

    chat = {"system": agent.system, "tools": agent.toolbox.definitions, "uploads": list(uploads),
            "messages": agent.messages, "shown": shown}
    # Write a new file, then swap: a crash halfway can't damage the saved chat.
    new_file = folder / "chat.json.new"
    new_file.write_text(json.dumps(chat, ensure_ascii=False, default=block_to_dict), encoding="utf-8")
    new_file.replace(folder / "chat.json")


def block_to_dict(block) -> dict:
    """Claude's reply blocks are objects. This is how the anthropic library itself
    turns them back into JSON when it sends them."""
    return block.model_dump(mode="json", by_alias=True, exclude_unset=True,
                            exclude=getattr(block, "__api_exclude__", None))


def load(chat_id: str, searcher) -> tuple[Agent, list[dict]]:
    """(the agent, ready for the next question; what the page showed)"""
    folder = config.CHATS_DIR / chat_id
    if not re.fullmatch(r"[\w-]+", chat_id) or not (folder / "chat.json").exists():
        raise FileNotFoundError("This chat no longer exists.")
    chat = json.loads((folder / "chat.json").read_text(encoding="utf-8"))

    agent = Agent(searcher)
    agent.id = chat_id
    agent.system, agent.messages = chat["system"], chat["messages"]
    agent.toolbox.definitions = chat["tools"]
    for name in chat["uploads"]:
        if (folder / f"{name}.pdf").exists():
            agent.toolbox.add_upload(folder / f"{name}.pdf", name)
    return agent, chat["shown"]


def recent() -> list[tuple[str, str]]:
    """[(title, id), ...], last used first."""
    files = sorted(config.CHATS_DIR.glob("*/chat.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [((f.parent / "title.txt").read_text(encoding="utf-8"), f.parent.name) for f in files]

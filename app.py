"""
app.py  -  the research agent as a web page

Run (needs the index: python build_index.py, and a Claude key in .env):
    python app.py
then open  http://localhost:7860

Like chat.py, this file only SHOWS things: agent.py does the work and yields
events, and respond() below turns each event into something on the page.

    "tool"    -> a line that says what the agent is doing, with a spinner
    "result"  -> the spinner stops; click the line to see what came back
    "text"    -> the answer, growing word by word
    "done"    -> the cost, under the chat

The page is only reachable from this computer (127.0.0.1), and every browser tab
gets its own Agent, so its own conversation. Chats are not saved yet (plan step 4).
"""

import sys

import anthropic
import gradio as gr

import config
import embedder  # noqa: F401  loads BGE now instead of during the first question
from agent import Agent, AgentStopped
from hybrid_search import HybridSearcher
from store import load_index

PREVIEW_CHARS = 1500   # how much of a tool result the page shows; Claude always gets all of it
READY = "Ready."       # the line under the chat before the first question

# Tool results are long lines of text: wrap them. Code in an answer keeps its line breaks.
CSS = "code.language-text { white-space: pre-wrap !important; }"

EXAMPLES = [
    "Summarize AudioSeal and tell me how it differs from Timbre",
    "Which watermarks survive neural codecs like EnCodec?",
    "How do deepfake detectors perform on audio they were not trained on?",
]


def step_title(name: str, tool_input: dict) -> str:
    """What the user reads while a tool runs."""
    if name == "search_library":
        where = tool_input.get("paper") or "the library"
        return f"🔍 Searching {where}: {tool_input.get('query', '')}"
    if name == "read_paper":
        return f"📄 Reading {tool_input.get('paper', '')}"
    return f"🔧 {name}"


def preview(text: str) -> str:
    """The start of a tool result, as plain text (papers are full of symbols
    that the page would otherwise try to format)."""
    words = f"{len(text.split()):,} words"
    shown = text[:PREVIEW_CHARS].replace("```", "'''")
    return f"{words}\n```text\n{shown}{' ...' if len(text) > PREVIEW_CHARS else ''}\n```"


def respond(question: str, chat: list[dict], agent: Agent):
    """Answer one question. Every yield redraws the chat and the line under it."""
    chat = chat + [{"role": "user", "content": question}]
    yield chat, "Thinking..."

    writing = False   # is the last message a piece of the answer that is still growing?
    try:
        for event in agent.ask(question):
            if event["type"] == "text":
                if not writing:
                    chat.append({"role": "assistant", "content": ""})
                    writing = True
                chat[-1]["content"] += event["text"]
                yield chat, "Writing..."
            elif event["type"] == "tool":
                writing = False
                chat.append({"role": "assistant", "content": "",
                             "metadata": {"title": step_title(event["name"], event["input"]), "status": "pending"}})
                yield chat, "Working..."
            elif event["type"] == "result":
                chat[-1]["content"] = event["text"] if event["error"] else preview(event["text"])
                chat[-1]["metadata"]["status"] = "done"
                yield chat, "Thinking..."
            elif event["type"] == "done":
                yield chat, f"This answer cost ${event['cost']:.4f}"
    except (AgentStopped, anthropic.APIError) as error:
        # The agent has already forgotten the failed question, so asking again is safe.
        yield chat, f"⚠️ {type(error).__name__}: {error} Please ask again."


def build_page(searcher) -> gr.Blocks:
    with gr.Blocks(title="Audio Research Agent") as page:
        # A function as the start value runs once per browser tab: one Agent each.
        agent = gr.State(lambda: Agent(searcher))
        papers = len({c["paper"] for c in searcher.chunks})
        gr.Markdown(f"# Audio Research Agent\nWatermarking and speech deepfake detection · "
                    f"{papers} papers · {config.AGENT_MODEL}")
        # buttons: copy only. Gradio's default also has "share", which posts the chat publicly.
        chat = gr.Chatbot(show_label=False, height="65vh", buttons=["copy", "copy_all"],
                          placeholder="Ask about a paper, a method or a comparison.")
        status = gr.Markdown(READY)
        with gr.Row():
            box = gr.Textbox(show_label=False, placeholder="Ask a question...", scale=8, autofocus=True)
            send = gr.Button("Send", variant="primary", scale=1)
            new = gr.Button("New chat", scale=1)
        gr.Examples(EXAMPLES, box)

        # Sending: 1. move the text out of the box and lock the inputs, 2. answer, 3. unlock.
        # Locked, because one conversation can only answer one question at a time.
        question = gr.State("")
        controls = [box, send, new]

        def lock(text):
            if not text.strip():
                raise gr.Error("Type a question first.", print_exception=False)
            return text.strip(), gr.update(value="", interactive=False), gr.update(interactive=False), gr.update(interactive=False)

        def unlock():
            return [gr.update(interactive=True)] * 3

        answering = gr.on([box.submit, send.click], lock, box, [question, *controls], show_progress="hidden").success(
            respond, [question, chat, agent], [chat, status], show_progress="hidden")
        answering.then(unlock, None, controls, show_progress="hidden")

        # A new chat needs a new Agent too: clearing only the screen would leave the old
        # conversation in Claude's memory. The chat's trash icon does the same, and also
        # works while an answer is being written: it stops that answer.
        def start_over():
            return Agent(searcher), [], READY, *unlock()

        gr.on([new.click, chat.clear], start_over, None, [agent, chat, status, *controls],
              cancels=[answering], show_progress="hidden")
    return page


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build_page(HybridSearcher(load_index())).launch(
        server_name="127.0.0.1",   # this computer only
        server_port=config.APP_PORT,
        share=False,               # never create a public link
        css=CSS,
    )

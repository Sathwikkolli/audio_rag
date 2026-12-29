"""
app.py  -  the research agent as a web page

Run (needs the index: python build_index.py, and ANTHROPIC_API_KEY + TAVILY_API_KEY in .env):
    python app.py
then open  http://localhost:7860

Like chat.py, this file only SHOWS things: agent.py does the work and yields
events, and respond() below turns each event into something on the page. How the
page looks (colours, fonts, spacing) is in style.css.

    "tool"    -> a grey line that says what the agent is doing
    "result"  -> click that line to see what came back
    "text"    -> the answer, growing word by word
    "done"    -> the cost, under the question box

The page has two states. Empty: a greeting, the question box and some examples.
In a chat: the messages, with the question box at the bottom.

The page is only reachable from this computer (127.0.0.1), and every browser tab
gets its own Agent, so its own conversation. Chats are not saved yet (plan step 4).
"""

import sys
from pathlib import Path

import anthropic
import gradio as gr

import config
import embedder  # noqa: F401  loads BGE now instead of during the first question
from agent import Agent, AgentStopped
from hybrid_search import HybridSearcher
from store import load_index

PREVIEW_CHARS = 1500   # how much of a tool result the page shows; Claude always gets all of it
READY = "The agent can make mistakes. Check the cited sources."

EXAMPLES = [
    "What is the difference between AudioSeal and Timbre?",
    "Explain the AASIST model and its code",
    "Which watermarks survive neural codecs?",
]

# Inter for buttons and labels, Source Serif for the conversation.
FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
         'family=Inter:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap">')


# In a narrow window the sidebar would cover the whole page, so it starts closed there.
CLOSE_SIDEBAR_IF_NARROW = "() => { if (innerWidth < 768) document.querySelector('#sidebar .toggle-button')?.click() }"


def step_title(name: str, tool_input: dict) -> str:
    """What the user reads while a tool runs."""
    if name == "search_papers":
        return f"Searching {tool_input.get('paper') or 'papers'} · {tool_input.get('query', '')}"
    if name == "read_paper":
        return f"Reading {tool_input.get('paper', '')}"
    if name == "search_web":
        return f"Searching the web · {tool_input.get('query', '')}"
    if name == "read_web_page":
        return f"Reading {tool_input.get('url', '').split('://')[-1]}"
    return name


def preview(text: str) -> str:
    """The start of a tool result, as plain text (papers are full of symbols
    that the page would otherwise try to format)."""
    words = f"{len(text.split()):,} words"
    shown = text[:PREVIEW_CHARS].replace("```", "'''")
    return f"{words}\n```text\n{shown}{' ...' if len(text) > PREVIEW_CHARS else ''}\n```"


def respond(question: str, chat: list[dict], agent: Agent):
    """Answer one question. Every yield redraws the chat and the status line."""
    chat = chat + [{"role": "user", "content": question}]
    yield chat, "Thinking…"

    writing = False   # is the last message a piece of the answer that is still growing?
    try:
        for event in agent.ask(question):
            if event["type"] == "text":
                if not writing:
                    chat.append({"role": "assistant", "content": ""})
                    writing = True
                chat[-1]["content"] += event["text"]
                yield chat, "Writing…"
            elif event["type"] == "tool":
                writing = False
                title = step_title(event["name"], event["input"])
                chat.append({"role": "assistant", "content": "", "metadata": {"title": title, "status": "pending"}})
                yield chat, "Working…"
            elif event["type"] == "result":
                chat[-1]["content"] = event["text"] if event["error"] else preview(event["text"])
                chat[-1]["metadata"]["status"] = "done"
                yield chat, "Thinking…"
            elif event["type"] == "done":
                yield chat, f"{READY} This answer cost ${event['cost']:.4f}."
    except (AgentStopped, anthropic.APIError) as error:
        # The agent has already forgotten the failed question, so asking again is safe.
        yield chat, f"⚠️ {type(error).__name__}: {error} Please ask again."


def build_page(searcher) -> gr.Blocks:
    papers = sorted({c["paper"] for c in searcher.chunks})

    with gr.Blocks(title="Audio Research Agent", fill_height=True) as page:
        # A function as the start value runs once per browser tab: one Agent each.
        agent = gr.State(lambda: Agent(searcher))
        question = gr.State("")

        with gr.Sidebar(width=260, open=True, elem_id="sidebar"):
            gr.Markdown("Audio Research Agent", elem_id="brand")
            new = gr.Button("＋  New chat", elem_id="new-chat")
            gr.Markdown(f"Papers ({len(papers)})\n" + "\n".join(f"- {name}" for name in papers), elem_id="papers")

        with gr.Column(elem_id="main"):
            greeting = gr.Markdown("What are we researching today?", elem_id="greeting")
            # buttons: copy only. Gradio's default also has "share", which posts the chat publicly.
            chat = gr.Chatbot(show_label=False, container=False, visible=False, elem_id="chat",
                              buttons=["copy"], layout="bubble", group_consecutive_messages=True)
            with gr.Column(elem_id="composer"):
                box = gr.Textbox(show_label=False, container=False, lines=1, max_lines=8, autofocus=True,
                                 placeholder="Ask about audio research", elem_id="box")
                with gr.Row(elem_id="composer-row"):
                    gr.Markdown(config.AGENT_MODEL, elem_id="model")
                    send = gr.Button("↑", variant="primary", elem_id="send")
            with gr.Row(elem_id="examples") as examples:
                chips = [gr.Button(text, elem_classes="chip") for text in EXAMPLES]
            status = gr.Markdown(READY, elem_id="status")

        # Sending: 1. empty and lock the question box and show the chat, 2. answer, 3. unlock.
        # Locked, because one conversation can only answer one question at a time.
        started = [question, box, send, greeting, examples, chat]

        def start(text):
            if not text.strip():
                raise gr.Error("Type a question first.", print_exception=False)
            return (text.strip(), gr.update(value="", interactive=False), gr.update(interactive=False),
                    gr.update(visible=False), gr.update(visible=False), gr.update(visible=True))

        def unlock():
            return gr.update(interactive=True), gr.update(interactive=True)

        asked = [gr.on([box.submit, send.click], start, box, started, show_progress="hidden")]
        asked += [chip.click(start, chip, started, show_progress="hidden") for chip in chips]
        answering = []
        for event in asked:
            answer = event.success(respond, [question, chat, agent], [chat, status], show_progress="hidden")
            answer.then(unlock, None, [box, send], show_progress="hidden")
            answering.append(answer)

        # A new chat needs a new Agent too: clearing only the screen would leave the old
        # conversation in Claude's memory. (That is why style.css hides Gradio's own trash
        # icon.) It also works while an answer is being written: it stops that answer.
        def start_over():
            return (Agent(searcher), gr.update(value=[], visible=False), READY, gr.update(visible=True),
                    gr.update(visible=True), *unlock())

        new.click(start_over, None, [agent, chat, status, greeting, examples, box, send],
                  cancels=answering, show_progress="hidden")
        page.load(None, js=CLOSE_SIDEBAR_IF_NARROW)
    return page


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build_page(HybridSearcher(load_index())).launch(
        server_name="127.0.0.1",   # this computer only
        server_port=config.APP_PORT,
        share=False,               # never create a public link
        theme=gr.themes.Base(),    # the plainest theme: style.css does the rest
        css_paths=Path(__file__).parent / "style.css",
        head=FONTS,
        footer_links=[],
    )

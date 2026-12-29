"""
app.py  -  the research agent as a web page

Run (needs the index: python -m audio_rag.rag.build_index, and ANTHROPIC_API_KEY + TAVILY_API_KEY in .env):
    python -m audio_rag.ui.app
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
gets its own Agent, so its own conversation. Chats are saved after every answer
(chats.py) and listed in the sidebar; "+" attaches PDFs to the chat (uploads.py).
"""

import sys
from pathlib import Path

import anthropic
import gradio as gr

from audio_rag.agent import chats
from audio_rag import config
from audio_rag.rag import embedder  # noqa: F401  loads BGE now instead of during the first question
from audio_rag.agent.agent import Agent, AgentStopped
from audio_rag.rag.hybrid_search import HybridSearcher
from audio_rag.rag.store import load_index
from audio_rag.agent.uploads import UploadError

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
    attached = "".join(f"\n\n📎 {upload.name}" for upload in agent.new_uploads)
    chat = chat + [{"role": "user", "content": question + attached}]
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
                chats.save(agent, chat, title=question)
                yield chat, f"{READY} This answer cost ${event['cost']:.4f}."
    except (AgentStopped, anthropic.APIError) as error:
        # The agent has already forgotten the failed question, so asking again is safe.
        yield chat, f"⚠️ {type(error).__name__}: {error} Please ask again."


def build_page(searcher) -> gr.Blocks:
    """Build the whole page: first WHAT is on it, then WHAT HAPPENS on each click.

    How Gradio works, in short:
      - every gr.Something(...) is a component on the page; "with" puts components inside one;
      - an event line reads: button.click(function, inputs, outputs). On a click, Gradio calls
        the function with the current values of the inputs, and what the function returns
        replaces the outputs, in the same order;
      - gr.update(...) changes only a property (visible, interactive) of an output;
      - gr.State is an invisible component: a value remembered per browser tab.
    """
    papers = sorted({c["paper"] for c in searcher.chunks})

    with gr.Blocks(title="Audio Research Agent", fill_height=True) as page:
        # One Agent per browser tab. It starts empty; agent_for() makes the Agent when it is first needed.
        agent = gr.State(None)
        question = gr.State("")

        # ---- WHAT IS ON THE PAGE ----------------------------------------------
        # Left: name, new chat, saved chats, papers.
        with gr.Sidebar(width=260, open=True, elem_id="sidebar"):
            gr.Markdown("Audio Research Agent", elem_id="brand")
            new = gr.Button("＋  New chat", elem_id="new-chat")
            gr.Markdown("Recent", elem_classes="side-label")
            recents = gr.Radio(chats.recent(), show_label=False, container=False, elem_id="recents")
            gr.Markdown(f"Papers ({len(papers)})\n" + "\n".join(f"- {name}" for name in papers), elem_id="papers")

        # Middle: greeting OR conversation, then the question box, examples and status line.
        with gr.Column(elem_id="main"):
            greeting = gr.Markdown("What are we researching today?", elem_id="greeting")
            # buttons: copy only. Gradio's default also has "share", which posts the chat publicly.
            chat = gr.Chatbot(show_label=False, container=False, visible=False, elem_id="chat",
                              buttons=["copy"], layout="bubble", group_consecutive_messages=True)
            with gr.Column(elem_id="composer"):
                box = gr.Textbox(show_label=False, container=False, lines=1, max_lines=8, autofocus=True,
                                 placeholder="Ask about audio research", elem_id="box")
                attached = gr.Markdown(visible=False, elem_id="attached")
                with gr.Row(elem_id="composer-row"):
                    attach = gr.UploadButton("+", file_types=[".pdf"], file_count="multiple", elem_id="attach")
                    gr.Markdown(config.AGENT_MODEL, elem_id="model")
                    send = gr.Button("↑", variant="primary", elem_id="send")
            with gr.Row(elem_id="examples") as examples:
                chips = [gr.Button(text, elem_classes="chip") for text in EXAMPLES]
            status = gr.Markdown(READY, elem_id="status")

        # ---- WHAT HAPPENS: asking a question ----------------------------------
        # Sending: 1. empty and lock the question box and show the chat, 2. answer, 3. unlock.
        # Locked, because one conversation can only answer one question at a time.
        controls = [box, send, attach]
        started = [agent, question, *controls, attached, greeting, examples, chat]

        def agent_for(agent, shown):
            """This tab's Agent; a new one if the tab has none yet.

            If messages are on screen but there is no Agent, the server was restarted while the tab
            stayed open. A new Agent would not remember those messages, so ask to reopen the chat."""
            if agent is None and shown:
                raise gr.Error("The app was restarted. Open this chat under Recent to continue it.",
                               print_exception=False)
            return agent or Agent(searcher)

        def start(text, agent, shown):
            """Step 1: keep the question, empty and lock the box, swap the greeting for the chat."""
            if not text.strip():
                raise gr.Error("Type a question first.", print_exception=False)
            return (agent_for(agent, shown), text.strip(), gr.update(value="", interactive=False), gr.update(interactive=False),
                    gr.update(interactive=False), gr.update(visible=False), gr.update(visible=False),
                    gr.update(visible=False), gr.update(visible=True))

        def unlock():
            """Step 3: make the question box, send and attach buttons usable again."""
            return [gr.update(interactive=True)] * 3

        def list_chats(agent):
            """The sidebar list, with the open chat selected (a new chat isn't in it yet)."""
            saved = chats.recent()
            is_saved = agent is not None and agent.id in [chat_id for _, chat_id in saved]
            return gr.update(choices=saved, value=agent.id if is_saved else None)

        asked = [gr.on([box.submit, send.click], start, [box, agent, chat], started, show_progress="hidden")]
        asked += [chip.click(start, [chip, agent, chat], started, show_progress="hidden") for chip in chips]
        answering = []   # the running answers, so that "New chat" and "Recent" can stop them
        for event in asked:
            answer = event.success(respond, [question, chat, agent], [chat, status], show_progress="hidden")
            answer.then(unlock, None, controls, show_progress="hidden").then(
                list_chats, agent, recents, show_progress="hidden")
            answering.append(answer)

        # ---- WHAT HAPPENS: new chat, saved chats ------------------------------
        # A new chat needs a new Agent too: clearing only the screen would leave the old
        # conversation in Claude's memory. (That is why style.css hides Gradio's own trash
        # icon.) It also works while an answer is being written: it stops that answer.
        whole_page = [agent, chat, status, greeting, examples, attached, *controls]

        def start_over():
            """New chat: a fresh Agent and the empty start page. One value per item in whole_page."""
            return (Agent(searcher), gr.update(value=[], visible=False), READY, gr.update(visible=True),
                    gr.update(visible=True), gr.update(visible=False), *unlock())

        def open_chat(chat_id):
            """Click on a saved chat: load its Agent and show its messages. Same outputs as start_over."""
            try:
                saved_agent, shown = chats.load(chat_id, searcher)
            except FileNotFoundError as error:
                raise gr.Error(str(error), print_exception=False) from error
            return (saved_agent, gr.update(value=shown, visible=True), READY, gr.update(visible=False),
                    gr.update(visible=False), gr.update(visible=False), *unlock())

        new.click(start_over, None, whole_page, cancels=answering, show_progress="hidden").then(
            list_chats, agent, recents, show_progress="hidden")
        # "input" = the user clicked; it does not fire when list_chats changes the selection.
        recents.input(open_chat, recents, whole_page, cancels=answering, show_progress="hidden")

        # ---- WHAT HAPPENS: attaching PDFs -------------------------------------
        def attach_pdfs(files, agent, shown):
            """The "+" button: give the PDFs to this chat's Agent and show their names above the buttons.
            A PDF that can't be read gives a warning; the others are still attached."""
            agent = agent_for(agent, shown)
            for file in files:
                try:
                    agent.attach(Path(file))
                except UploadError as error:
                    gr.Warning(str(error))
            names = "  ".join(f"📎 {u.name} ({len(u.pages)} pages)" for u in agent.new_uploads)
            return agent, gr.update(value=names, visible=bool(names))

        attach.upload(attach_pdfs, [attach, agent, chat], [agent, attached], show_progress="hidden")

        # ---- WHAT HAPPENS: opening or refreshing the page ----------------------
        page.load(list_chats, agent, recents, show_progress="hidden")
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
        max_file_size="50mb",      # per attached PDF
    )

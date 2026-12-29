"""
agent.py  -  THE AGENT LOOP

Job:   a question  ->  tool calls, as many as needed  ->  an answer

The difference from ask.py: the RAG always does the same thing (one search, then
answer). Here CLAUDE decides the next step from what it has seen so far:

    question ──► Claude ──► wants a tool?  ── no ──►  answer
                   ▲              │ yes
                   │              ▼
                   └── result ── run it (tools.py)

Memory: Claude remembers nothing between API calls. self.messages is the whole
conversation (questions, answers, tool requests, tool results), and all of it is
sent every time. That is why "how robust is it?" works as a follow-up question.
The list only ever GROWS: earlier entries are never edited, because Claude's
reasoning and the prompt cache are only valid for an unchanged history.

ask() is a generator: it yields small events while it works, so the terminal
(chat.py) and later the web page can show each step live from the same code.

    {"type": "text",   "text": ...}                     a piece of the answer
    {"type": "tool",   "name": ..., "input": ...}       a tool is about to run
    {"type": "result", "name": ..., "text": ..., "error": bool}
    {"type": "done",   "cost": ...}                     finished; dollars for this question
"""

import secrets
from datetime import datetime

import anthropic

from audio_rag import config
from audio_rag.agent.prompts import build_system_prompt
from audio_rag.agent.tools import Toolbox, ToolError

# Sent after every round of tool results. The system prompt has the same rule, but it
# is thousands of words back by then: repeated here, the model follows it far more often.
ANSWER_NOTE = (
    "If you answer now: write about the subject only. Do not mention a library, which papers "
    "you have or lack, where a description comes from other than its citation, or your search."
)

LAST_STEP_NOTE = (
    "This is the last step for this question, so no more tools can be used. "
    "Answer now with what you have found. Only if that does not answer the question, say so."
)


class AgentStopped(Exception):
    """Claude ended without a usable answer (declined, or the reply was cut off)."""


class Agent:
    """One conversation. Create a new Agent to start a new chat."""

    def __init__(self, searcher, client: anthropic.Anthropic | None = None):
        """searcher: the paper library (HybridSearcher), shared by all chats.
        client: only the tests pass one, a fake Claude that costs nothing."""
        self.client = client or anthropic.Anthropic()   # reads ANTHROPIC_API_KEY
        self.toolbox = Toolbox(searcher)
        self.system = build_system_prompt(self.toolbox.papers)
        self.messages = []
        self.id = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"   # its folder name in chats/
        self.new_uploads = []   # attached, but Claude hasn't been told yet

    def attach(self, path):
        """Add a PDF to this chat. Claude hears about it with the next question."""
        upload = self.toolbox.add_upload(path)
        self.new_uploads.append(upload)
        return upload

    def _with_uploads(self, question: str) -> str:
        """The question, with a line for every newly attached PDF. The system prompt can't
        announce them: it must not change during a conversation."""
        how = "read_paper" if self.toolbox.read_uploads_in_full() else "search_papers"
        notes = [f"[The user attached a PDF, paper name {u.name!r}: {len(u.pages)} pages, {u.words:,} words. "
                 f"Use {how} to see what it says.]" for u in self.new_uploads]
        return "\n\n".join([*notes, question])

    def ask(self, question: str):
        """Answer one question. Yields events (see the top of this file)."""
        start = len(self.messages)
        self.messages.append({"role": "user", "content": self._with_uploads(question)})
        try:
            cost = yield from self._loop()
        except BaseException:
            # API error, Ctrl+C, ...: forget the unfinished question. Otherwise the
            # history could end in a tool request without a result, and the API
            # would reject every later question in this chat.
            del self.messages[start:]
            raise
        self.new_uploads = []
        yield {"type": "done", "cost": cost}

    def _loop(self):
        """Think, use tools, repeat. Yields events, returns the cost in dollars."""
        cost = 0.0
        for step in range(1, config.AGENT_MAX_STEPS + 1):
            last_step = step == config.AGENT_MAX_STEPS
            if step > 1:
                # A "system" message inside the conversation: from us, not from the user.
                note = f"{LAST_STEP_NOTE} {ANSWER_NOTE}" if last_step else ANSWER_NOTE
                self.messages.append({"role": "system", "content": note})

            # 1. Send the whole conversation; show the text while it is written.
            with self.client.messages.stream(
                model=config.AGENT_MODEL,
                max_tokens=config.AGENT_MAX_TOKENS,
                system=self.system,
                tools=self.toolbox.definitions,
                tool_choice={"type": "none" if last_step else "auto"},
                messages=self.messages,
                output_config={"effort": config.AGENT_EFFORT},
                cache_control={"type": "ephemeral"},   # cache everything sent so far
            ) as stream:
                for text in stream.text_stream:
                    yield {"type": "text", "text": text}
                response = stream.get_final_message()
            cost += price(config.AGENT_MODEL, response.usage)

            # 2. Refused or cut off: there may be half a tool request, so stop here.
            if response.stop_reason not in ("end_turn", "tool_use"):
                raise AgentStopped(f"Claude stopped early ({response.stop_reason}).")

            # 3. Remember the reply exactly as it came, thinking blocks included.
            self.messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "end_turn":
                return cost

            # 4. Run every tool Claude asked for. All results go back in ONE message.
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                yield {"type": "tool", "name": block.name, "input": block.input}
                text, failed = self._run_tool(block.name, block.input)
                yield {"type": "result", "name": block.name, "text": text, "error": failed}
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": text, "is_error": failed})
            self.messages.append({"role": "user", "content": results})

        raise AgentStopped("No answer within the step limit.")

    def _run_tool(self, name: str, tool_input: dict) -> tuple[str, bool]:
        """Returns (text for Claude, did it fail?). A failed tool must not end the
        chat: Claude gets the error message and can try something else."""
        try:
            return self.toolbox.run(name, tool_input), False
        except (ToolError, TypeError) as error:   # TypeError: missing or unknown input
            return f"Error: {error}", True


def price(model: str, usage) -> float:
    """Dollars for one API call."""
    cache_write = usage.cache_creation_input_tokens or 0
    cache_read = usage.cache_read_input_tokens or 0
    prompt_tokens = usage.input_tokens + cache_write + cache_read

    prices = config.AGENT_PRICES[model]
    if prompt_tokens > config.LONG_PROMPT_TOKENS:
        prices = config.LONG_PROMPT_PRICES.get(model, prices)

    return (usage.input_tokens * prices["input"]
            + cache_write * prices["cache_write"]
            + cache_read * prices["cache_read"]
            + usage.output_tokens * prices["output"]) / 1_000_000

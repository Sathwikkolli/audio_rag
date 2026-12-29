"""
test_agent.py  -  does the agent loop behave, without calling the real API?

A fake Claude replays scripted replies, so these tests are free, fast and always
give the same result. They check OUR code (the loop, the tools, the history),
not how good Claude's answers are: that is what the evaluation is for.

Run from the repo root:
    python -m unittest discover tests
"""

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio_rag import config  # noqa: E402
from audio_rag.agent import tools  # noqa: E402
from audio_rag.agent import web  # noqa: E402
from audio_rag.agent.agent import Agent, AgentStopped, price  # noqa: E402


def usage(input=0, output=0, write=0, read=0):
    return Obj(input_tokens=input, output_tokens=output,
               cache_creation_input_tokens=write, cache_read_input_tokens=read)


def says(text, stop="end_turn"):
    return Obj(stop_reason=stop, content=[Obj(type="text", text=text)], usage=usage(1000, 100))


def wants(*calls):
    """A reply that asks for tools: wants(("read_paper", {"paper": "audioseal"}), ...)"""
    blocks = [Obj(type="tool_use", id=f"call{i}", name=name, input=given) for i, (name, given) in enumerate(calls)]
    return Obj(stop_reason="tool_use", content=blocks, usage=usage(1000, 100))


class FakeClaude:
    """Stands in for anthropic.Anthropic(): returns the scripted replies in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = self       # so client.messages.stream(...) works

    def stream(self, **request):
        self.requests.append(copy.deepcopy(request))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        texts = [b.text for b in reply.content if b.type == "text"]
        return mock.MagicMock(__enter__=lambda _: Obj(text_stream=iter(texts), get_final_message=lambda: reply),
                              __exit__=lambda *_: False)


class FakeSearcher:
    chunks = [
        {"paper": "wavmark", "header": "Paper: WavMark | Section: Abstract"},
        {"paper": "audioseal", "header": "Paper: AudioSeal: Proactive Detection | Section: 1. Introduction"},
    ]

    def search(self, query, paper=None):
        return [{"paper": paper or "audioseal", "page": 3, "section": "3. Method", "text": f"about {query}"}]


def run(agent, question="q"):
    return list(agent.ask(question))


class AgentLoop(unittest.TestCase):
    def test_answers_directly(self):
        agent = Agent(FakeSearcher(), FakeClaude(says("hello")))
        events = run(agent)
        self.assertEqual([e["type"] for e in events], ["text", "done"])
        self.assertAlmostEqual(events[-1]["cost"], (1000 * 0.10 + 100 * 0.50) / 1e6)

    def test_runs_tools_and_returns_all_results_in_one_message(self):
        claude = FakeClaude(wants(("search_papers", {"query": "a"}),
                                  ("search_papers", {"query": "b", "paper": "wavmark"})), says("done"))
        agent = Agent(FakeSearcher(), claude)
        run(agent)
        results, note = claude.requests[1]["messages"][-2:]
        self.assertEqual((results["role"], note["role"]), ("user", "system"))
        self.assertEqual([r["tool_use_id"] for r in results["content"]], ["call0", "call1"])
        self.assertIn("[wavmark p.3]", results["content"][1]["content"])

    def test_follow_up_sends_the_whole_unchanged_conversation(self):
        claude = FakeClaude(wants(("search_papers", {"query": "a"})), says("first"), says("second"))
        agent = Agent(FakeSearcher(), claude)
        run(agent, "Explain AudioSeal")
        before = copy.deepcopy(agent.messages)
        run(agent, "How robust is it?")
        sent = claude.requests[-1]
        self.assertEqual(sent["messages"], before + [{"role": "user", "content": "How robust is it?"}])
        self.assertEqual(sent["system"], claude.requests[0]["system"])

    def test_bad_tool_requests_go_back_to_claude_as_errors(self):
        claude = FakeClaude(wants(("read_paper", {"paper": "../secret"}), ("read_paper", {}), ("fly", {})), says("sorry"))
        events = run(Agent(FakeSearcher(), claude))
        self.assertEqual([e["error"] for e in events if e["type"] == "result"], [True] * 3)
        self.assertTrue(all(r["is_error"] for r in claude.requests[1]["messages"][-2]["content"]))

    def test_last_step_must_answer(self):
        with mock.patch.object(config, "AGENT_MAX_STEPS", 2):
            claude = FakeClaude(wants(("search_papers", {"query": "a"})), says("best I can do"))
            run(Agent(FakeSearcher(), claude))
        self.assertEqual([r["tool_choice"]["type"] for r in claude.requests], ["auto", "none"])
        self.assertIn("last step", claude.requests[1]["messages"][-1]["content"])

    def test_failed_question_is_forgotten(self):
        for failure in (RuntimeError("network"), KeyboardInterrupt(), says("I ca", stop="refusal"), says("cut", stop="max_tokens")):
            claude = FakeClaude(says("first"), wants(("search_papers", {"query": "a"})), failure)
            agent = Agent(FakeSearcher(), claude)
            run(agent)
            before = copy.deepcopy(agent.messages)
            with self.assertRaises((RuntimeError, KeyboardInterrupt, AgentStopped)):
                run(agent)
            self.assertEqual(agent.messages, before)


class Tools(unittest.TestCase):
    def test_papers_have_titles_in_a_fixed_order(self):
        self.assertEqual(tools.Toolbox(FakeSearcher()).papers,
                         {"audioseal": "AudioSeal: Proactive Detection", "wavmark": "WavMark"})

    def test_read_paper_labels_every_page(self):
        pages = [{"paper": "audioseal", "page": n, "text": f"text {n}"} for n in (1, 2)]
        with mock.patch.object(tools, "load_pdf", return_value=pages), mock.patch.object(Path, "exists", return_value=True):
            text = tools.Toolbox(FakeSearcher()).read_paper("audioseal")
        self.assertEqual(text, "[audioseal p.1]\ntext 1\n\n[audioseal p.2]\ntext 2")

    def test_excerpt_over_a_page_break_cites_both_pages(self):
        self.assertEqual(tools.label({"paper": "wavmark", "page": 4, "page_end": 4}), "[wavmark p.4]")
        self.assertEqual(tools.label({"paper": "wavmark", "page": 4, "page_end": 5}), "[wavmark p.4-5]")

    def test_missing_pdf_is_explained(self):
        with mock.patch.object(Path, "exists", return_value=False), self.assertRaises(tools.ToolError):
            tools.Toolbox(FakeSearcher()).read_paper("audioseal")


class Web(unittest.TestCase):
    def tavily(self, **answers):
        """Stands in for Tavily, so the tests need no key and no internet."""
        return mock.patch.object(web.tavily, "TavilyClient", return_value=mock.Mock(**answers))

    def test_results_come_with_their_links(self):
        page = {"title": "AASIST", "url": "https://arxiv.org/abs/2110.01200", "content": "graph attention"}
        with self.tavily(**{"search.return_value": {"results": [page]}}):
            text = tools.Toolbox(FakeSearcher()).run("search_web", {"query": "aasist"})
        self.assertTrue(text.startswith("AASIST\nhttps://arxiv.org/abs/2110.01200\ngraph attention\n"))

    def test_web_problems_go_back_to_claude_as_errors(self):
        toolbox = tools.Toolbox(FakeSearcher())
        with self.tavily(**{"search.side_effect": web.errors.UsageLimitExceededError("limit"),
                            "extract.return_value": {"results": []}}):
            for name, given in (("search_web", {"query": "a"}), ("read_web_page", {"url": "https://a.b"}),
                                ("read_web_page", {"url": "file:///C:/secret"})):
                with self.assertRaises(tools.ToolError):
                    toolbox.run(name, given)

    def test_long_pages_are_cut_between_lines(self):
        self.assertEqual(web.cut("a b\n  c d", 4), "a b\n  c d")
        self.assertTrue(web.cut("a b\n  c d", 3).startswith("a b\n[The page is longer"))


class Price(unittest.TestCase):
    def test_cached_tokens_are_cheaper(self):
        self.assertAlmostEqual(price("claude-haiku-5-5", usage(1000, 0, 2000, 50_000)),
                               (1000 * 0.10 + 2000 * 0.125 + 50_000 * 0.01) / 1e6)

    def test_long_prompts_use_the_higher_price(self):
        self.assertAlmostEqual(price("claude-haiku-5-5", usage(100_001, 10)), (100_001 * 0.50 + 10 * 2.50) / 1e6)
        self.assertAlmostEqual(price("claude-sonnet-5-6", usage(100_001, 10)), (100_001 * 2 + 10 * 10) / 1e6)


if __name__ == "__main__":
    unittest.main()

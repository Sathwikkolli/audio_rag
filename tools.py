"""
tools.py  -  what the agent can DO

Job:   a tool request from Claude (name + input)  ->  text that goes back to Claude

Claude cannot search or open files itself. It can only ASK for a tool; this
file runs it. So this list is also the limit of what the agent is able to do.

    search_papers   a few matching excerpts from all papers (or one)   -> specific facts
    read_paper       the full text of one paper, page by page           -> summaries, comparisons
    search_web       links and short excerpts from the internet         -> anything not in our papers
    read_web_page    the text of one link: page, online PDF, code file  -> the details behind a link

Each tool has two parts:
    a DEFINITION   name, description, inputs. Claude reads this to decide WHEN
                   to use the tool, so the descriptions are part of the prompt.
    a METHOD       the Python code that does the work.

Text from our papers is labelled [paper p.N] and web text starts with its link, so the
answer can cite either.
"""

import config
import web
from loader import load_pdf


class ToolError(Exception):
    """A problem Claude can fix or explain, e.g. a paper name that doesn't exist."""


class Toolbox:
    """The tools, bound to one search index. Build once, at startup."""

    def __init__(self, searcher):
        self.searcher = searcher

        # {"audioseal": "AudioSeal: Proactive Detection ...", ...}, sorted so the
        # prompt is identical every time (a changed prompt can't use the cache).
        titles = {c["paper"]: title_from_header(c.get("header", "")) for c in searcher.chunks}
        self.papers = dict(sorted(titles.items()))

        self.definitions = [
            {
                "name": "search_papers",
                "description": (
                    "Search your papers and get the few excerpts that best match the query. "
                    "Use it for a specific fact (a number, a definition, one design choice) or to find "
                    "which papers discuss a topic. The excerpts are short, so they are not enough for "
                    "summarizing or comparing whole papers: use read_paper for that."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to look for. Include exact terms such as method, metric or dataset names.",
                        },
                        "paper": {
                            "type": "string",
                            "description": "Optional paper name, e.g. 'audioseal', to search only that paper.",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "read_paper",
                "description": (
                    "Read the full text of one of your papers, page by page. Use it to summarize a paper, "
                    "explain how its method works, or compare papers (call it once per paper). It returns "
                    "thousands of words, so don't use it for a single fact, and don't read a paper again "
                    "if its text is already in this conversation."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "paper": {"type": "string", "description": "Paper name, e.g. 'audioseal'."},
                    },
                    "required": ["paper"],
                },
            },
            {
                "name": "search_web",
                "description": (
                    "Search the internet. Use it for everything your own papers do not cover: other papers, models, "
                    "datasets and tools, code repositories, and recent news or research. "
                    "It returns links with short excerpts, so open the best link with read_web_page "
                    "before explaining or comparing something."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Short and specific, in the words the page itself would use.",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "read_web_page",
                "description": (
                    "Read one link in full: a web page, an online PDF, a GitHub page or a code file. Prefer original "
                    "sources: the paper itself (for arXiv use the arxiv.org/pdf/... link) or the authors' repository. "
                    "For a code file on GitHub use its raw.githubusercontent.com link."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "The full link, usually from search_web."},
                    },
                    "required": ["url"],
                },
            },
        ]

    def run(self, name: str, tool_input: dict) -> str:
        """Run one tool by name. Raises ToolError with a message Claude can act on."""
        if name == "search_papers":
            return self.search_papers(**tool_input)
        if name == "read_paper":
            return self.read_paper(**tool_input)
        if name == "search_web":
            return self.from_web(web.search, **tool_input)
        if name == "read_web_page":
            return self.from_web(web.read, **tool_input)
        raise ToolError(f"There is no tool called {name!r}.")

    def search_papers(self, query: str, paper: str | None = None) -> str:
        if paper:
            self.check_paper(paper)
        chunks = self.searcher.search(query, paper=paper or None)
        return "\n\n".join(f"{label(c)} (section: {c.get('section') or 'unknown'})\n{c['text']}" for c in chunks)

    def read_paper(self, paper: str) -> str:
        self.check_paper(paper)
        pdf_path = config.PAPERS_DIR / f"{paper}.pdf"
        if not pdf_path.exists():
            raise ToolError(f"{paper} is in the search index, but its PDF is missing. Use search_papers instead.")
        pages = load_pdf(pdf_path)
        if not pages:
            raise ToolError(f"The PDF of {paper} contains no text (it may be a scan).")
        return "\n\n".join(f"{label(p)}\n{p['text']}" for p in pages)

    def from_web(self, action, **tool_input) -> str:
        try:
            return action(**tool_input)
        except web.WebError as error:
            raise ToolError(str(error)) from error

    def check_paper(self, paper: str) -> None:
        """Only names from the library are allowed. This also means Claude can
        never use the name to open some other file, like '../secret'."""
        if paper not in self.papers:
            raise ToolError(f"You have no paper called {paper!r}, only: {', '.join(self.papers)}. Use search_web for others.")


def label(source: dict) -> str:
    """The citation label: [audioseal p.4], or [audioseal p.4-5] for an excerpt
    that runs over a page break."""
    first, last = source["page"], source.get("page_end", source["page"])
    return f"[{source['paper']} p.{first}]" if first == last else f"[{source['paper']} p.{first}-{last}]"


def title_from_header(header: str) -> str:
    """'Paper: AudioSeal: Proactive ... | Section: 3. Method'  ->  'AudioSeal: Proactive ...'"""
    return header.split(" | Section:")[0].removeprefix("Paper: ")

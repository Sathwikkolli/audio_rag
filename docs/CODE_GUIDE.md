# Code guide

How the code is organised, what happens when you ask a question, and where each feature lives.
Run every command from the repo folder.

## 1. Folders

```
audio-rag/
├── audio_rag/                 THE PROGRAM
│   ├── config.py              every setting in one place (models, limits, folders)
│   ├── ui/                    what you start yourself
│   │   ├── app.py             the web page            (style.css = its colours and layout)
│   │   ├── chat.py            the same agent in the terminal
│   │   ├── ask.py             the simple RAG in the terminal (one search, one answer)
│   │   └── check_access.py    do the API keys and the internet work?
│   ├── agent/                 the research agent
│   │   ├── agent.py           the loop: ask Claude, run the tools it wants, repeat
│   │   ├── prompts.py         the agent's instructions
│   │   ├── tools.py           the four tools Claude can use
│   │   ├── web.py             web search and page reading (Tavily)
│   │   ├── uploads.py         PDFs attached to a chat
│   │   └── chats.py           saving and reopening chats
│   ├── rag/                   the paper library
│   │   ├── build_index.py     papers → searchable index (run once, and after adding papers)
│   │   ├── loader.py          PDF → text per page
│   │   ├── embedder.py        text → vectors (BGE model)
│   │   ├── store.py           saves and searches the vectors (ChromaDB)
│   │   ├── hybrid_search.py   search by meaning + search by words, merged
│   │   └── generator.py       writes the answer for ask.py (Groq)
│   └── baseline/              the first version of the RAG; only the benchmarks use it
├── experiments/               the measurements, one folder per question
├── tests/                     tests of the agent with a fake Claude (free)
├── docs/                      this guide
├── README.md  PLAN.md  RESULTS.md      front page, plan, findings log
└── papers/  chroma_db/  chats/         your data; stays on this computer (not in Git)
```

Two rules keep this tidy: `ui` uses `agent` and `rag`, `agent` uses `rag`, and never the other way round;
and every number you might want to change is in `config.py`.

One thing to know: `build_index.py`, `hybrid_search.py` and `uploads.py` import the chunker, BM25 and RRF from
`experiments/retrieval/`. That is on purpose: the live system runs exactly the code that was measured.

## 2. What happens when you ask a question

Example: you type "Explain the AASIST model" on the page.

```
 you press ↑
   │
   ▼
 ui/app.py        start()            locks the question box, shows the chat
                  respond()          asks the agent and draws every event it sends back
   │
   ▼
 agent/agent.py   Agent.ask()        adds your question to self.messages (the chat's memory)
                  Agent._loop()      sends to Claude: instructions + tool list + all messages
   │                   ▲
   │ Claude wants      │ the tool's text goes back to Claude,
   ▼ a tool            │ and the loop repeats (at most AGENT_MAX_STEPS times)
 agent/tools.py   Toolbox.run()
                  ├─ search_papers   → rag/hybrid_search.py  (or uploads.py for an attached PDF)
                  ├─ read_paper      → rag/loader.py
                  ├─ search_web      → agent/web.py  search()
                  └─ read_web_page   → agent/web.py  read()
   │
   ▼ Claude has enough and writes the answer
 ui/app.py        respond()          shows the text while it is being written
 agent/chats.py   save()             saves the chat
 ui/app.py        unlock()           you can type again
```

The agent talks to the page through **events**: small dictionaries it `yield`s one by one.
`text` = a piece of the answer, `tool` = a tool starts, `result` = its output, `done` = finished, with the cost.
`chat.py` draws the same events in the terminal, which is why the agent knows nothing about web pages.

## 3. How a search in the papers works

```
 ONCE, to build the index
   papers/*.pdf → experiments/retrieval/preprocess.py → clean blocks (no headers, no reference lists)
               → rag/build_index.py → chunks → embedder.py (vectors) → store.py (chroma_db/)

 FOR EVERY SEARCH: rag/hybrid_search.py, HybridSearcher.search()
   question ─┬─ by meaning: embedder.py + store.py    → top 100 ─┐
             └─ by words:   BM25                      → top 100 ─┴─ RRF merges both → best TOP_K chunks
```

## 4. Where is each feature?

| Feature | File in `audio_rag/` | Function | Setting in `config.py` |
|---|---|---|---|
| Web page layout and buttons | `ui/app.py` | `build_page` | `APP_PORT` |
| Colours and fonts | `ui/style.css` | variables at the top | |
| Live steps ("Searching…") | `ui/app.py` | `respond`, `step_title` | |
| The agent loop | `agent/agent.py` | `Agent._loop` | `AGENT_MAX_STEPS`, `AGENT_EFFORT` |
| Which Claude model | | | `AGENT_MODEL` |
| Cost per question | `agent/agent.py` | `price` | |
| Memory within a chat | `agent/agent.py` | `Agent.messages` | |
| Two paragraphs, "My opinion", tone | `agent/prompts.py`, `ANSWER_NOTE` in `agent/agent.py` | `build_system_prompt` | |
| Searching your papers | `agent/tools.py` → `rag/hybrid_search.py` | `search_papers` → `HybridSearcher.search` | `TOP_K`, `USE_RERANKER` |
| Reading a whole paper | `agent/tools.py` | `read_paper` | |
| Web search | `agent/web.py` | `search` | `WEB_RESULTS` |
| Reading a web page | `agent/web.py` | `read` | `WEB_PAGE_WORDS` |
| PDF upload | `agent/uploads.py` | `Upload`; button: `attach_pdfs` in `ui/app.py` | |
| Read a PDF whole, or search it? | `agent/tools.py` | `read_uploads_in_full` | `UPLOAD_READ_WORDS` |
| Saving chats | `agent/chats.py` | `save` | `CHATS_DIR` |
| Chat list, reopening a chat | `agent/chats.py` | `recent`, `load`; click: `open_chat` in `ui/app.py` | |
| New chat | `ui/app.py` | `start_over` | |

## 5. Commands

| What | Command |
|---|---|
| Web page, at http://localhost:7860 | `python -m audio_rag.ui.app` |
| Agent in the terminal | `python -m audio_rag.ui.chat` |
| Simple RAG in the terminal | `python -m audio_rag.ui.ask` |
| Check keys and internet | `python -m audio_rag.ui.check_access` |
| Rebuild the index | `python -m audio_rag.rag.build_index` |
| Tests (free) | `python -m unittest discover tests` |

`python -m audio_rag.ui.app` means "run the file `audio_rag/ui/app.py` as part of the package". Running the file
directly (`python audio_rag/ui/app.py`) fails, because Python then can't find the other folders.

## 6. A good order to read the code

1. `config.py`: skim the settings.
2. `agent/agent.py`: the heart of the project, about 100 lines of logic.
3. `agent/tools.py`, then `agent/web.py`: what Claude can do.
4. `agent/prompts.py`: how it is told to behave.
5. `rag/hybrid_search.py`: how papers are searched.
6. `agent/uploads.py` and `agent/chats.py`.
7. `ui/app.py` last: it is mostly page layout.

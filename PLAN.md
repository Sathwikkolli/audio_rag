# Plan: a research agent for audio watermarking and deepfake detection

**Goal:** a Claude Desktop-style assistant for audio research. You ask a question; it searches the paper library,
goes to the web if a paper is missing, reads papers and code, shows each step, and answers with citations you can check.

**What it has that a general assistant doesn't:** a curated library with page-level citations and *measured* retrieval,
paper-versus-code comparison, and (later) audio tools: watermark, attack, detect, transcribe.

**Research questions:**
1. Does this agent beat the same model with only web search?
2. When is RAG better than giving the model the whole document?

## How it behaves

- **Answers:** short direct answer first, then detail with page numbers and links. A separate **My opinion** section comes last.
- **Searching:** library first. Web when a paper is missing, the question is about recent work, or code is needed.
- **Code:** gives code and numbered steps; the user runs it. Experiments: the agent writes the code and the SLURM job
  script, the user submits it, the agent explains the results.
- **Saving:** reading and searching need no approval. Adding a paper to the library needs a click. It never commits or pushes.
- **Limits:** audio topics only. No stripping watermarks from other people's audio, no cloning real voices.
  Attacks for robustness research are fine.

## Architecture

```mermaid
flowchart LR
    U[user] <--> P[page: Gradio<br/>or terminal: chat.py]
    P <--> A[agent.py<br/>the loop]
    A <--> C[Claude Haiku 5.5<br/>decides the next step]
    A --> T1[search_papers<br/>hybrid_search.py]
    A --> T2[read_paper<br/>loader.py]
    A --> T3[search_web<br/>Tavily]
    A --> T4[read_repo<br/>GitHub]
```

| Decision | Choice | Why |
|---|---|---|
| Agent loop | hand-written on the Claude API | learning goal; every step visible |
| Model | Claude Haiku 5.5, one line in `config.py` | cheapest; compared with Sonnet 5.6 in step 5 |
| Budget | $5 per month | portfolio project, no outside users |
| Where it runs | Great Lakes compute node, opened through an SSH tunnel | code travels through GitHub |
| Chat memory | `messages` list in RAM, one JSON file per chat (step 4) | the API is stateless; JSON is easy to inspect |

## Build order

- [x] **1. Agent loop** with `search_papers` and `read_paper`, in the terminal. Follow-up questions work.
- [ ] **2. RAG threshold experiment:** full text vs RAG with 5 and 20 excerpts, at 1, 3, 6 and 21 papers, ~30 questions
      (specific facts, summaries, comparisons). Measures correctness, citations, cost, time. Estimate the cost before running.
      Sets the rule for uploaded PDFs; until then: one or two papers are read in full, anything larger uses RAG.
- [x] **3. Web tools:** search and page reading with Tavily (`web.py`): web pages, online PDFs, GitHub code files.
      Tested with AudioSeal vs Timbre (the Timbre paper is not in the library). The agent switches to the web by itself.
- [ ] **4. Web page:** Gradio. Done: chat with live steps (`app.py`, localhost only). Written, not tested yet: PDF upload
      (`uploads.py`), saved chats (`chats.py`). Open: "Add to library", password.
- [ ] **5. Evaluation:** 30 questions against plain Haiku with web search, then Sonnet 5.6 on the same questions.
- [ ] **6. Portfolio:** README, screenshots, 2-minute video.

**Later:** the agent running experiments itself; watermarking, attacking, detecting and transcribing audio files.

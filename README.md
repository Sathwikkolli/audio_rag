# Audio Research RAG

A retrieval-augmented generation (RAG) system for **audio watermarking and speech-deepfake research papers**,
built from scratch in plain Python, without LangChain or LlamaIndex, so every step is visible and measurable.
It answers questions about 21 papers with **page-level citations**, and comes with an
**experiment on multimodal retrieval of scientific figures** run on the U-M Great Lakes GPU cluster.

```
You: How does AudioSeal localize the watermark in time?

Answer:
AudioSeal localizes the watermark by using a detector that produces a detection logit for every audio
sample. During joint training the generator adds an additive watermark to the input, and the detector is
trained with a localization loss so that its per-sample logits precisely indicate which portions of the
signal contain the watermark. At inference the detector's per-time-step probabilities directly reveal the
temporal location of the embedded watermark [audioseal p.2] [audioseal p.3].

Sources:
  0.016  audioseal p.2  1. Introduction
  0.016  audioseal p.1  Abstract
  0.016  audioseal p.2  1. Introduction
  0.016  audioseal p.14  C.1. Computational efficiency
  0.015  audioseal p.3  3. Method
```

(Source scores are Reciprocal Rank Fusion scores, 1/(60 + rank) summed over the dense and BM25 rankings.)

**In progress:** a [research agent](PLAN.md) on top of this library. Claude decides whether to search, read whole papers or go to the web,
follow-up questions work, and opinion is kept apart from cited facts. Try it with `python app.py` (web page) or `python chat.py`
(terminal).

## Highlights

- **End-to-end RAG pipeline, heavily commented**: PDF parsing → section-aware chunking → embeddings → vector database +
  hand-written BM25 hybrid search → grounded generation with citations. The live system runs the exact code its
  retrieval benchmark measured.
- **Grounded answers**: the LLM may only use retrieved excerpts, must cite `[paper p.N]` for each claim,
  and says *"I couldn't find that in the provided papers"* instead of guessing.
- **Vector store, two ways**: a hand-written NumPy brute-force store and **ChromaDB (HNSW)**, with
  [a check](compare_stores.py) that both return the identical top-5 on the test questions.
- **Retrieval ablation ladder**: [one change at a time](experiments/retrieval/) on 107 gold questions with verbatim
  evidence spans. Recall@5 goes from **0.56 to 0.94**: a one-line context header (+13 points) and hand-written BM25 hybrid
  search (+12) are the cheap wins, a cross-encoder reranker the expensive one (+10). Cleaning the PDF text alone changed nothing,
  and the gains hold with 60 same-topic distractor papers mixed in (0.51 → 0.90).
- **End-to-end eval** ([experiments/end_to_end/](experiments/end_to_end/)): when the evidence is retrieved, the answer
  cites it in 89% of cases and never refuses wrongly; all 10 unanswerable questions are refused. The remaining
  failures start in retrieval, and even then the model refuses more often than it guesses.
- **Multimodal experiment**: [CLIP vs SigLIP vs vision-LLM descriptions](experiments/figure_retrieval/) for retrieving
  103 scientific figures. The popular "just use CLIP" recipe is the *worst* method (Recall@5 0.50); turning each figure
  into text (caption + a vision-LLM description) is the best (**0.92**), and needs no image model at query time.
- **Measured, not assumed, costs**: the best reranker takes 30 s per question on a CPU (1.3 s on a V100), so the
  live default is hybrid search without it ([reranker cost](experiments/retrieval/README.md#what-does-the-reranker-cost-on-a-cpu)).

## Architecture

```mermaid
flowchart LR
    subgraph Indexing["Indexing (run once)"]
        A[papers/*.pdf] --> B[preprocess.py<br/>clean blocks: no headers,<br/>axis labels, references]
        B --> C[chunkers.py<br/>section-aware chunks<br/>+ paper/section header]
        C --> D[embedder.py<br/>BGE-base-en-v1.5, 768-d]
        D --> E[(store.py<br/>ChromaDB, cosine HNSW)]
    end
    subgraph Query["Query (ask.py, every question)"]
        Q[question] --> H[hybrid_search.py<br/>BGE top 100 + BM25 top 100<br/>→ RRF; optional reranker]
        E --> H
        H --> G[generator.py<br/>grounded prompt → Groq LLM]
        G --> R[answer + citations]
    end
```

| Step | File | Choice | Why |
|---|---|---|---|
| Parse | [preprocess.py](experiments/retrieval/preprocess.py) | PyMuPDF blocks in reading order, labelled paragraph / table / caption with section and page | drops running headers, axis labels and reference lists (27% of the raw words) |
| Chunk | [chunkers.py](experiments/retrieval/chunkers.py) | ~250 words, never across sections, cut at sentence ends; `Paper: <title> \| Section: <section>` header | the header alone: Recall@5 0.59 → 0.72 |
| Embed | [embedder.py](embedder.py) | `BAAI/bge-base-en-v1.5`, local | no rate limits; the query instruction prefix improves question↔passage matching |
| Store | [store.py](store.py) | ChromaDB, cosine, metadata `{paper, page, section, header}` | ID-linked records, metadata filtering |
| Search | [hybrid_search.py](hybrid_search.py) | dense + from-scratch [BM25](experiments/retrieval/bm25.py), Reciprocal Rank Fusion; optional cross-encoder | dense and BM25 miss *different* questions: 0.72 → 0.84 |
| Generate | [generator.py](generator.py) | `openai/gpt-oss-120b` on Groq, temperature 0 | system rules force grounding, citations and refusal |
| Chat | [ask.py](ask.py) | terminal loop, sources with scores | model and index load once; every answer shows its evidence |

## Engineering notes (what broke, and what it taught)

1. **API embeddings hit free-tier limits.** The first version used Voyage AI. At 10K tokens/minute, a 64-chunk batch
   (~35K tokens) could *never* succeed. Batching by **token count** instead of chunk count fixed it but took 8 minutes;
   switching to a local BGE model brought indexing to under 2 minutes.
2. **Tokens ≠ words.** BGE silently truncates after 512 tokens. Measuring showed the over-limit chunks were almost all
   **results tables and reference lists**: digits and author names explode into many tokens. Shrinking chunks barely helped,
   which pointed to pre-processing, not chunk size, as the fix.
3. **"Couldn't find it" has three causes:** the fact isn't in the corpus, retrieval missed it (e.g. the question says
   *embedder* while the paper says *generator*), or the LLM misread a chunk. The Sources list is what separates them.
4. **Same math, different search.** NumPy brute force and Chroma's HNSW compute the same cosine similarity. At this scale
   they return identical results; HNSW only matters at millions of vectors.

## Project structure

```
audio-rag/
├── config.py            all settings (models, top-k, hybrid search, reranker, ...)
├── build_index.py       indexing: clean blocks → section chunks + header → BGE → Chroma
├── embedder.py          text → vectors (BGE)
├── store.py             ChromaDB save / load / dense search
├── hybrid_search.py     dense + BM25 fused with RRF, optional reranker
├── generator.py         grounded prompt → LLM answer
├── ask.py               interactive chat (one search, one answer)
├── agent.py             the research agent's loop: Claude picks a tool, we run it, repeat
├── tools.py, prompts.py what the agent can do, and its instructions
├── web.py               web search and page reading (Tavily)
├── app.py, chat.py      talk to the agent on a web page (look: style.css), or in the terminal
├── check_access.py      tests the API key and internet access on a new machine
├── tests/               agent tests with a fake API (free, instant)
├── loader.py, chunker.py      the first version's page loader and 250/50 windows (the benchmark's baseline)
├── store_numpy.py, compare_stores.py   the original brute-force store and the NumPy-vs-Chroma check
└── experiments/
    ├── retrieval/          ablation ladder + preprocessing, chunkers and BM25 used by the live RAG
    ├── end_to_end/         does the live RAG cite the evidence, and refuse when it should?
    └── figure_retrieval/   CLIP vs SigLIP vs VLM descriptions for scientific figures
```

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env                                   # add your GROQ_API_KEY (ask.py) and ANTHROPIC_API_KEY + TAVILY_API_KEY (app.py, chat.py)
python experiments/figure_retrieval/download_papers.py # arXiv papers → papers/
python experiments/retrieval/preprocess.py             # PDFs → clean blocks (~10 min CPU)
python build_index.py                                  # chunks + embeds (~4 min CPU)
python ask.py                                          # the RAG
python app.py                                          # the research agent, at http://localhost:7860
```

PDFs are not included in the repository (they're the authors' copyrighted work). [papers.csv](experiments/figure_retrieval/papers.csv) lists the corpus.

## Roadmap

- [x] Text RAG with citations and refusal
- [x] ChromaDB vector store with metadata filtering
- [x] Figure-retrieval experiment (CLIP / SigLIP / VLM descriptions)
- [x] Pre-processing: drop reference sections, running headers, figure-label noise
- [x] Retrieval ablation: section chunks, context headers, BM25 + RRF hybrid, cross-encoder reranking
- [x] Use the best retrieval pipeline in `ask.py` (hybrid search; reranker optional after measuring its CPU cost)
- [ ] Multimodal index: figure descriptions as chunks, images passed to a vision LLM at answer time
- [ ] Audio sources: conference talks transcribed with Whisper, cited by timestamp
- [x] End-to-end eval: cited evidence + refusal on unanswerable questions

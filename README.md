# Audio Research RAG

A retrieval-augmented generation (RAG) system for **audio watermarking and speech-deepfake research papers**,
built from scratch in plain Python, without LangChain or LlamaIndex, so every step is visible and measurable.
It answers questions about 21 papers with **page-level citations**, and comes with an
**experiment on multimodal retrieval of scientific figures** run on the U-M Great Lakes GPU cluster.

```
You: How does AudioSeal localize the watermark in time?

Answer:
AudioSeal jointly trains a generator and a detector; the detector outputs a watermark
probability for every audio sample, trained with a localization loss, which enables
sample-level (≈1/16k s) localization [audioseal p.1][audioseal p.2].

Sources:
  0.779  audioseal p.2
  0.768  audioseal p.2
  0.766  audioseal p.1
```

## Highlights

- **End-to-end RAG pipeline in ~900 heavily commented lines**: PDF parsing → chunking → embeddings → vector database → grounded generation with citations.
- **Grounded answers**: the LLM may only use retrieved excerpts, must cite `[paper p.N]` for each claim,
  and says *"I couldn't find that in the provided papers"* instead of guessing.
- **Vector store, two ways**: a hand-written NumPy brute-force store and **ChromaDB (HNSW)**, with
  [a check](compare_stores.py) that both return the identical top-5 on the test questions.
- **Retrieval ablation ladder**: [one change at a time](experiments/retrieval/) on 107 gold questions with verbatim
  evidence spans. Recall@5 goes from **0.56 to 0.94**: a one-line context header (+13 points) and hand-written BM25 hybrid
  search (+12) are the cheap wins, a cross-encoder reranker the expensive one (+10). Cleaning the PDF text alone changed nothing,
  and the gains hold with 60 same-topic distractor papers mixed in (0.51 → 0.90).
- **Multimodal experiment**: [CLIP vs SigLIP vs vision-LLM descriptions](experiments/figure_retrieval/) for retrieving
  103 scientific figures. It tests whether the popular "just use CLIP" recipe holds for research figures.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing["Indexing (build_index.py, run once)"]
        A[papers/*.pdf] --> B[loader.py<br/>PyMuPDF text per page]
        B --> C[chunker.py<br/>250-word windows, 50 overlap]
        C --> D[embedder.py<br/>BGE-base-en-v1.5, 768-d]
        D --> E[(store.py<br/>ChromaDB, cosine HNSW)]
    end
    subgraph Query["Query (ask.py, every question)"]
        Q[question] --> QE[embedder.py<br/>BGE + query instruction]
        QE --> S[store.py<br/>top-5 + optional paper filter]
        E --> S
        S --> G[generator.py<br/>grounded prompt → Groq LLM]
        G --> R[answer + citations]
    end
```

| Step | File | Choice | Why |
|---|---|---|---|
| Load | [loader.py](loader.py) | PyMuPDF, one record per page | page numbers travel with the text all the way to the citation |
| Chunk | [chunker.py](chunker.py) | 250 words, 50 overlap, never across pages | fits BGE's 512-token limit; one page per chunk keeps citations exact |
| Embed | [embedder.py](embedder.py) | `BAAI/bge-base-en-v1.5`, local | no rate limits; the query instruction prefix improves question↔passage matching |
| Store | [store.py](store.py) | ChromaDB, cosine, metadata `{paper, page}` | ID-linked records, metadata filtering, incremental updates |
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
├── config.py            all settings (chunk size, models, top-k, ...)
├── loader.py            step 1  PDF → pages
├── chunker.py           step 2  pages → overlapping chunks
├── embedder.py          steps 3+5  text → vectors (BGE)
├── store.py             steps 4+6  ChromaDB save / load / search
├── store_numpy.py       the original brute-force store (kept for comparison)
├── generator.py         steps 7+8  grounded prompt → LLM answer
├── build_index.py       runs the indexing phase
├── ask.py               interactive chat
├── compare_stores.py    NumPy vs Chroma: same results?
└── experiments/
    └── figure_retrieval/   CLIP vs SigLIP vs VLM descriptions for scientific figures
```

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env                                   # add your GROQ_API_KEY
python experiments/figure_retrieval/download_papers.py # arXiv papers → papers/
python build_index.py                                  # embeds every chunk (CPU is fine; GPU is faster)
python ask.py
```

PDFs are not included in the repository (they're the authors' copyrighted work). [papers.csv](experiments/figure_retrieval/papers.csv) lists the corpus.

## Roadmap

- [x] Text RAG with citations and refusal
- [x] ChromaDB vector store with metadata filtering
- [x] Figure-retrieval experiment (CLIP / SigLIP / VLM descriptions)
- [x] Pre-processing: drop reference sections, running headers, figure-label noise
- [x] Retrieval ablation: section chunks, context headers, BM25 + RRF hybrid, cross-encoder reranking
- [ ] Use the best retrieval pipeline in `ask.py`
- [ ] Multimodal index: figure descriptions as chunks, images passed to a vision LLM at answer time
- [ ] Audio sources: conference talks transcribed with Whisper, cited by timestamp
- [ ] Evaluation set for end-to-end answer quality

# End-to-end eval of the live RAG

Setup: `{"llm": "openai/gpt-oss-120b", "reasoning_effort": "low", "temperature": 0.0, "top_k": 5, "retrieval": "hybrid (BGE + BM25, RRF)", "index_chunks": 869}`

Answered so far: 101/117 questions.

## Answerable questions

| style | n | cited evidence | retrieval miss | false refusal | uncited | evidence retrieved (R@5) |
|---|---|---|---|---|---|---|
| paraphrase | 75 | 53/75 (71%) | 16/75 (21%) | 0/75 (0%) | 6/75 (8%) | 59/75 (79%) |
| keyword | 16 | 13/16 (81%) | 1/16 (6%) | 0/16 (0%) | 2/16 (12%) | 15/16 (94%) |
| all | 91 | 66/91 (73%) | 17/91 (19%) | 0/91 (0%) | 8/91 (9%) | 74/91 (81%) |

When the evidence was retrieved, the answer cited it in 66/74 (89%) of cases.

## Unanswerable questions

Refused correctly: 10/10 (100%). Answered anyway: none.

## Citations and cost

- Citations parsed: 92; to a label that was never retrieved: 1.
- Answers with no citation and no refusal: 0.
- Tokens per question: 1698 prompt + 122 completion.
- Retrieval time per question (median): 0.10 s.

Failures by id: retrieval miss: q02, q09, q10, q11, q14, q19, q23, q25, q32, q38, q50, q52, q55, q57, q69, q75, k11; false refusal: -; uncited: q01, q08, q20, q28, q33, q43, k02, k05

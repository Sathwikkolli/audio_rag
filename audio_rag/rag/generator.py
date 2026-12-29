"""
generator.py  -  STEP 7 (AUGMENT: build the prompt) and STEP 8 (GENERATE: ask the LLM)

Job:   question + retrieved chunks  ->  an answer with citations

This is where the "AG" of RAG happens:
    R  Retrieval    - done already (store.search gave us the top chunks)
    A  Augmented    - we ADD those chunks to the prompt          <- build_messages()
    G  Generation   - the LLM writes the answer from them        <- generate()

The LLM itself knows nothing about your PDFs. Everything it knows about them
comes from the chunks we paste into the prompt. So the prompt has two jobs:
    1. GIVE the model the right text  (the retrieved chunks)
    2. CONSTRAIN the model to use ONLY that text, and to cite it

Run this file directly for a demo (needs the index: python -m audio_rag.rag.build_index):
    python -m audio_rag.rag.generator
"""

from groq import Groq

from audio_rag import config

# Create the API client ONCE and reuse it.
client = Groq(api_key=config.GROQ_API_KEY)


# The SYSTEM message sets the rules. The model treats it as higher priority
# than the user message. Each rule is there to prevent a specific failure:
SYSTEM_PROMPT = """You answer questions about audio research papers.

Rules:
1. Use ONLY the information in the provided context excerpts. Do not use outside knowledge.
2. After every claim, cite the excerpt it came from, like [audioseal p.4].
3. If the context does not contain the answer, say exactly:
   "I couldn't find that in the provided papers."
4. Be concise and precise. Prefer the papers' own terminology."""
#   rule 1 -> stops the model answering from memory (which may be wrong or outdated)
#   rule 2 -> makes every claim checkable: you can open the PDF at that page
#   rule 3 -> gives the model an "exit" instead of making something up (hallucinating)


def format_context(chunks: list[dict]) -> str:
    """Turn the retrieved chunks into one block of text for the prompt.

    Each chunk gets a label with its paper and page, so the model can cite it,
    plus its section (if known), so the model knows what the text is about:

        [audioseal p.2] (section: 1. Introduction)
        AudioSeal, a method for localized speech watermarking. It jointly ...

        [audioseal p.7] (section: 5.2. Robustness)
        ...
    """
    blocks = []
    for chunk in chunks:
        label = f"[{chunk['paper']} p.{chunk['page']}]"
        if chunk.get("section"):
            label += f" (section: {chunk['section']})"
        blocks.append(f"{label}\n{chunk['text']}")
    return "\n\n".join(blocks)  # blank line between excerpts


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    """STEP 7 (AUGMENT): combine rules + context + question into chat messages.

    Chat models take a list of messages, each with a "role":
        "system" -> the rules
        "user"   -> what the user sends (here: the context AND the question)
    """
    user_message = (
        "Context excerpts from the papers:\n\n"
        f"{format_context(chunks)}\n\n"
        "---\n"
        f"Question: {question}"
    )
    # The question goes LAST, right before the model starts writing, so it is
    # the freshest thing in the model's "mind".
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


def complete(question: str, chunks: list[dict]):
    """STEP 8 (GENERATE): send the prompt to the LLM on Groq; return the full response.

    The response also carries .usage (tokens used), which the end-to-end eval records.
    """
    return client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=build_messages(question, chunks),
        temperature=config.LLM_TEMPERATURE,
        reasoning_effort=config.LLM_REASONING_EFFORT,
    )


def generate(question: str, chunks: list[dict]) -> str:
    """STEP 8 (GENERATE): ask the LLM and return only its answer text."""
    response = complete(question, chunks)
    # The API can return several alternative answers ("choices"); we asked for
    # one, so take choices[0]. Its .message.content is the answer text.
    return response.choices[0].message.content


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    from audio_rag.rag.hybrid_search import HybridSearcher
    from audio_rag.rag.store import load_index

    searcher = HybridSearcher(load_index())

    for question in [
        "How does AudioSeal localize the watermark in time?",       # answer IS in the papers
        "Which GPU was used to train the 1998 perceptual masking scheme?",  # answer is NOT
    ]:
        top_chunks = searcher.search(question)
        messages = build_messages(question, top_chunks)

        print("=" * 70)
        print(f"QUESTION: {question}")
        print(f"retrieved: {[c['id'] for c in top_chunks]}")
        print(f"prompt size: ~{len(messages[1]['content'].split())} words")
        print("-" * 70)
        print(generate(question, top_chunks))
        print()

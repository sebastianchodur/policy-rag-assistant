"""
RAG assistant over internal policies.

1. embeds the question locally
2. ranks the chunks by meaning (pgvector, cosine similarity) and by keywords
   (BM25) and joins both rankings
3. removes personal data from the chunks and from the question (anonymization)
4. Claude answers only from those sources and cites them, e.g. [SM-04 §2]
5. checks that every cited section was among the sources

Run:  uv run rag.py "Kto schvaľuje nákup za 3000 €?"
"""

import os
import re
import sys

import anthropic

from common import anonymize, connect, embed
from keywords import bm25, fuse

MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
TOP_K = 4
CANDIDATES = 20    # how many chunks each ranking contributes

SYSTEM = (
    "Si interný asistent modelovej výrobnej firmy. Odpovedáš po slovensky, stručne a vecne, "
    "IBA na základe dodaných úryvkov zo smerníc. Za každé tvrdenie daj citáciu v tvare "
    "[SM-04 §2]. Ak odpoveď v úryvkoch nie je, napíš presne: "
    "\"V smerniciach som odpoveď nenašiel.\" a nič si nedomýšľaj. "
    "Značky ako [E-MAIL] alebo [TELEFÓN] sú odstránené osobné údaje, neopravuj ich."
)

_client = None


def search(question: str, k: int = TOP_K) -> list[dict]:
    qvec = embed([question])[0]
    with connect() as conn:
        rows = conn.execute(
            """SELECT doc_id, doc_title, section, content, 1 - (embedding <=> %s) AS score
               FROM doc_chunks ORDER BY id""",
            (qvec,),
        ).fetchall()
    chunks = [dict(zip(["doc_id", "doc_title", "section", "content", "score"], r)) for r in rows]
    words = bm25(question, [f"{c['doc_id']} {c['doc_title']} {c['section']} {c['content']}" for c in chunks])
    everything = range(len(chunks))
    by_meaning = sorted(everything, key=lambda i: -chunks[i]["score"])[:CANDIDATES]
    by_words = sorted((i for i in everything if words[i] > 0), key=lambda i: -words[i])[:CANDIDATES]
    return [chunks[i] for i in fuse(by_meaning, by_words)[:k]]


def build_prompt(question: str, hits: list[dict]) -> tuple[str, int]:
    """Everything that is sent to the LLM, without personal data. Returns the text and the number of replacements."""
    question, removed = anonymize(question)
    context = []
    for h in hits:
        text, n = anonymize(h["content"])
        removed += n
        num = h["section"].split(" ")[0]          # "§2"
        context.append(f"<zdroj citacia=\"[{h['doc_id']} {num}]\">\n{h['doc_title']} – {h['section']}\n{text}\n</zdroj>")
    return "Úryvky zo smerníc:\n\n" + "\n\n".join(context) + f"\n\nOtázka: {question}", removed


def citations(answer: str) -> set[tuple[str, str]]:
    """Cited sections, also from a joint citation such as [SM-04 §2, §3]."""
    found = set()
    for doc, sections in re.findall(r"(SM-\d+)((?:[\s,a]*§\s?\d+)+)", answer):
        found |= {(doc, f"§{n}") for n in re.findall(r"§\s?(\d+)", sections)}
    return found


def ask(question: str) -> dict:
    global _client
    _client = _client or anthropic.Anthropic()
    hits = search(question)
    prompt, removed = build_prompt(question, hits)
    response = _client.messages.create(
        model=MODEL,
        max_tokens=3000,                  # includes the model's thinking; 600 cut some answers off
        output_config={"effort": "low"},
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = "".join(b.text for b in response.content if b.type == "text")
    given = {(h["doc_id"], h["section"].split(" ")[0]) for h in hits}
    return {"answer": answer, "sources": hits, "anonymized": removed,
            "cut_off": response.stop_reason == "max_tokens",
            "wrong_citations": sorted(" ".join(c) for c in citations(answer) - given)}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Kto schvaľuje nákup za 3000 €?"
    result = ask(q)
    print(result["answer"])
    print("\nZdroje:")
    for s in result["sources"]:
        print(f"  {s['doc_id']} {s['section']}  (podobnosť {s['score']:.2f})")
    print(f"Anonymizovaných údajov: {result['anonymized']}")
    if result["wrong_citations"]:
        print(f"Pozor, citované sekcie neboli medzi zdrojmi: {', '.join(result['wrong_citations'])}")

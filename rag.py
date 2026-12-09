"""
RAG assistant over internal policies.

1. embeds the question locally
2. finds the most similar chunks in pgvector (cosine similarity)
3. removes personal data from the chunks (anonymization)
4. Claude answers only from those sources and cites them, e.g. [SM-04 §2]

Run:  uv run rag.py "Kto schvaľuje nákup za 3000 €?"
"""

import os
import sys

import anthropic

from common import anonymize, connect, embed

MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
TOP_K = 4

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
               FROM doc_chunks ORDER BY embedding <=> %s LIMIT %s""",
            (qvec, qvec, k),
        ).fetchall()
    return [dict(zip(["doc_id", "doc_title", "section", "content", "score"], r)) for r in rows]


def ask(question: str) -> dict:
    global _client
    _client = _client or anthropic.Anthropic()
    hits = search(question)

    context, removed = [], 0
    for h in hits:
        text, n = anonymize(h["content"])
        removed += n
        num = h["section"].split(" ")[0]          # "§2"
        context.append(f"<zdroj citacia=\"[{h['doc_id']} {num}]\">\n{h['doc_title']} – {h['section']}\n{text}\n</zdroj>")

    response = _client.messages.create(
        model=MODEL,
        max_tokens=600,
        system=SYSTEM,
        messages=[{"role": "user", "content": "Úryvky zo smerníc:\n\n" + "\n\n".join(context) + f"\n\nOtázka: {question}"}],
    )
    answer = "".join(b.text for b in response.content if b.type == "text")
    return {"answer": answer, "sources": hits, "anonymized": removed}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Kto schvaľuje nákup za 3000 €?"
    result = ask(q)
    print(result["answer"])
    print("\nZdroje:")
    for s in result["sources"]:
        print(f"  {s['doc_id']} {s['section']}  (podobnosť {s['score']:.2f})")
    print(f"Anonymizovaných údajov: {result['anonymized']}")

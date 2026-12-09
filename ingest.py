"""
Ingest: policies -> chunks -> local embeddings -> pgvector.

Each section (## heading) of a policy is one chunk; long sections are split by
paragraph with one paragraph of overlap. Every chunk gets a header such as
"SM-04 Schvaľovanie nákupu – §2 Limity..." so the embedding knows its source.

Run:  uv run ingest.py
"""

import re
from pathlib import Path

from common import connect, embed

MAX_CHARS = 1200   # dlhšie sekcie delíme
OVERLAP = 1        # koľko posledných odsekov sa prenesie do ďalšieho chunku


def split_long(text: str) -> list[str]:
    paras = [p for p in text.split("\n\n") if p.strip()]
    chunks, current = [], []
    for p in paras:
        if current and len("\n\n".join(current + [p])) > MAX_CHARS:
            chunks.append("\n\n".join(current))
            current = current[-OVERLAP:]
        current.append(p)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def parse(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    title_line = text.splitlines()[0].lstrip("# ").strip()          # "SM-04 Schvaľovanie nákupu"
    doc_id, doc_title = title_line.split(" ", 1)
    chunks = []
    for match in re.finditer(r"^## (\d+)\. (.+?)\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S):
        num, heading, body = match.group(1), match.group(2).strip(), match.group(3).strip()
        section = f"§{num} {heading}"
        for part in split_long(body):
            chunks.append({"doc_id": doc_id, "doc_title": doc_title, "section": section, "content": part})
    return chunks


def main():
    chunks = [c for f in sorted(Path("smernice").glob("*.md")) for c in parse(f)]
    texts = [f"{c['doc_id']} {c['doc_title']} – {c['section']}\n{c['content']}" for c in chunks]
    vectors = embed(texts)

    with connect(register=False) as conn:
        conn.execute(Path("sql/schema.sql").read_text(encoding="utf-8"))
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO doc_chunks (doc_id, doc_title, section, content, embedding) VALUES (%s, %s, %s, %s, %s)",
                [(c["doc_id"], c["doc_title"], c["section"], c["content"], v) for c, v in zip(chunks, vectors)],
            )
    docs = len({c["doc_id"] for c in chunks})
    print(f"Hotovo: {docs} smerníc -> {len(chunks)} chunkov uložených v pgvector (rozmer {len(vectors[0])}).")


if __name__ == "__main__":
    main()

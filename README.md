# Policy RAG Assistant

A chat assistant that answers questions about a manufacturing company's internal policies, using retrieval-augmented generation (RAG). It answers only from the policies, cites the exact section, and removes personal data before anything is sent to the LLM.

The 10 policies are synthetic (health and safety, goods receipt, supplier complaints, purchase approval, chemicals storage, CNC maintenance, quality control, working time, business travel, personal data and AI). Two of them contain fictional contact details to show the anonymization.

![Chat](docs/chat.png)

The answer replaces the phone numbers with `[TELEFÓN]` and cites the sections. The "Použité zdroje" (sources) panel shows the original text from the local database; only the anonymized version was sent to Claude, as the note at the bottom says.

## How it works

```
policies (Markdown) -> chunks by section -> local embeddings -> PostgreSQL + pgvector
question -> embedding -> 4 most similar chunks -> anonymization -> Claude -> answer with citations
```

- **Chunking** by policy section: 10 policies give 44 chunks. Each chunk carries the policy ID and section title, so the answer can cite `[SM-04 §2]`.
- **Embeddings run locally** with fastembed (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions, supports Slovak). The documents never leave the machine for indexing and it costs nothing.
- **Vector search** in pgvector with an HNSW index and cosine distance.
- **Anonymization** before the LLM call: e-mails, phone numbers, IBANs and Slovak birth numbers are replaced with placeholders such as `[TELEFÓN]`.
- **Grounded answers**: Claude Haiku 5.5 answers only from the retrieved text, cites every claim, and says "V smerniciach som odpoveď nenašiel." (not found in the policies) when the sources do not contain the answer.

## Retrieval quality

`eval_retrieval.py` asks 22 questions worded differently from the policies and checks whether the correct section is retrieved:

| Metric | Result |
|---|---|
| Hit@1 (correct section ranked first) | 16 / 22 (73 %) |
| Hit@3 (correct section in top 3) | 19 / 22 (86 %) |

The three misses are short, general questions (payment terms, using ChatGPT for a contract, deadline for recording an injury). When retrieval misses, the assistant says it did not find the answer instead of guessing.

Example answer:

> Q: Kto rieši reklamácie a aký má telefón? (Who handles complaints and what is their phone number?)
>
> A: Reklamácie voči dodávateľom koordinuje Jana Modelová, nákupná referentka. Telefónne číslo je v úryvku uvedené ako [TELEFÓN] [SM-03 §4]. ...

## Stack

- Python 3.13, [uv](https://docs.astral.sh/uv/)
- PostgreSQL 17 with pgvector in Docker (port 5433)
- fastembed for local embeddings
- Anthropic API (Claude Haiku 5.5)
- Streamlit for the chat interface

## Project structure

```
smernice/            10 synthetic policies (Markdown)
sql/schema.sql       chunk table with a vector(384) column and HNSW index
common.py            DB connection, embedding model, anonymization
ingest.py            chunking + embeddings -> pgvector
rag.py               search + anonymization + cited answer (CLI)
app.py               Streamlit chat
eval_retrieval.py    Hit@1 / Hit@3 on 22 test questions
```

## Running it

```bash
uv sync
cp .env.example .env            # Anthropic API key and DB credentials
docker compose up -d
uv run ingest.py                # first run downloads the embedding model (~220 MB)
uv run eval_retrieval.py
uv run rag.py "Kto schvaľuje nákup za 3000 €?"
uv run streamlit run app.py
```

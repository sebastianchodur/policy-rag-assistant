# Policy RAG Assistant

A chat assistant that answers questions about a manufacturing company's internal policies, using retrieval-augmented generation (RAG). It answers only from the policies, cites the exact section, and replaces e-mails, phone numbers, IBANs and birth numbers in both the question and the sources before they are sent to the LLM.

The 10 policies are synthetic (health and safety, goods receipt, supplier complaints, purchase approval, chemicals storage, CNC maintenance, quality control, working time, business travel, personal data and AI). Two of them contain fictional contact details to show the anonymization.

![Chat](docs/chat.png)

The answer replaces the phone numbers with `[TELEFÓN]` and cites the sections. The "Použité zdroje" (sources) panel shows the original text from the local database; only the anonymized version was sent to Claude, as the note at the bottom says.

## How it works

```
policies (Markdown) -> chunks by section -> local embeddings -> PostgreSQL + pgvector
question -> ranking by meaning (embeddings) + by keywords (BM25) -> 4 best chunks
         -> anonymization of question and chunks -> Claude -> answer -> citation check
```

- **Chunking** by policy section: 10 policies give 44 chunks. Each chunk carries the policy ID and section title, so the answer can cite `[SM-04 §2]`.
- **Embeddings run locally** with fastembed (`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions, supports Slovak). The documents never leave the machine for indexing and it costs nothing.
- **Hybrid search**: cosine similarity in pgvector finds sections with a similar meaning, BM25 ([`keywords.py`](keywords.py)) finds sections with the same rare words. Words are compared without accents and by their first 5 letters, because Slovak changes word endings. The two rankings are joined with reciprocal rank fusion. With 44 chunks every chunk is compared; the HNSW index in the schema would matter only for a much larger collection.
- **Anonymization** before the LLM call: e-mails, phone numbers, IBANs and Slovak birth numbers are replaced with placeholders such as `[TELEFÓN]`, in the retrieved text and in the user's question. Names are not removed, because they have no fixed pattern.
- **Grounded answers**: Claude Haiku 5.5 answers only from the retrieved text, cites every claim, and says "V smerniciach som odpoveď nenašiel." (not found in the policies) when the sources do not contain the answer.
- **Citation check**: code compares the cited sections with the sources that were sent; the chat shows a warning if they do not match.

## Results

### Retrieval quality

`eval_retrieval.py` asks 2 x 22 questions worded differently from the policies and checks whether the correct section is retrieved. Hit@4 matters most, because 4 sections are sent to Claude.

| Search | Set | Hit@1 | Hit@3 | Hit@4 |
|---|---|---|---|---|
| Embeddings only (first version) | 1 | 16 / 22 | 19 / 22 | 20 / 22 |
| Embeddings only (first version) | 2 | 19 / 22 | 21 / 22 | 21 / 22 |
| Embeddings + keywords | 1 | 18 / 22 | 21 / 22 | 22 / 22 |
| Embeddings + keywords | 2 | 18 / 22 | 20 / 22 | 22 / 22 |

The first version missed questions such as "Môžem dať zmluvu do ChatGPT?" (may I put a contract into ChatGPT), although the policy contains the word "zmluvy". Keyword search finds exactly these. Set 2 was written before the change, to see whether it helps beyond the questions that prompted it: there it finds one more section in the top 4, but ranks one fewer first and one fewer in the top 3. Both sets were then used to compare the variants, so a fresh set would be needed for an unbiased estimate.

### Answer quality

`eval_answers.py` runs the whole assistant with Claude Haiku 5.5 on 20 questions, in two runs with the same result:

| Check | Result |
|---|---|
| Answer contains the correct fact | 15 / 15 |
| Answer cites the correct section | 15 / 15 |
| Says the answer is not in the policies when it is not | 5 / 5 |
| Answers citing a section that was not among the sources | 0 / 20 |
| Answers cut off by the token limit | 0 / 20 |

The cut-off check was added after a browser test: with a limit of 600 tokens, which also covers the model's thinking, one answer ended in the middle of a word although it passed the other checks.

Example answer:

> Q: Kto rieši reklamácie a aký má telefón? (Who handles complaints and what is their phone number?)
>
> A: Reklamácie voči dodávateľom koordinuje Jana Modelová, nákupná referentka. Telefónne číslo je v úryvku uvedené ako [TELEFÓN] [SM-03 §4]. ...

## Running it

```bash
uv sync
cp .env.example .env            # Anthropic API key and DB credentials
docker compose up -d
uv run ingest.py                # first run downloads the embedding model (~220 MB)
uv run pytest                   # no database or API key needed
uv run eval_retrieval.py        # free, no LLM calls
uv run eval_answers.py          # 20 questions through Claude
uv run rag.py "Kto schvaľuje nákup za 3000 €?"
uv run streamlit run app.py
```

## Project structure

```
smernice/            10 synthetic policies (Markdown)
sql/schema.sql       chunk table with a vector(384) column and HNSW index
common.py            DB connection, embedding model, anonymization
ingest.py            chunking + embeddings -> pgvector
keywords.py          BM25 keyword search and rank fusion
rag.py               hybrid search + anonymization + cited answer (CLI)
app.py               Streamlit chat
eval_retrieval.py    Hit@1 / Hit@3 / Hit@4 on 44 test questions
eval_answers.py      facts, citations and refusals on 20 questions (uses the API)
tests/               18 tests: anonymization, prompt, citations, keywords
```

## Stack

Python 3.13, uv, PostgreSQL 17 with pgvector in Docker (port 5433), fastembed for local embeddings, Anthropic API (Claude Haiku 5.5), Streamlit, pytest.

## Related projects

Part of a series of automation projects for a manufacturing company, all with fictional data or test websites:

- [invoice-data-pipeline](https://github.com/sebastianchodur/invoice-data-pipeline): reads PDF invoices with an LLM, validates them and loads them into PostgreSQL with a dashboard
- [price-monitor-agent](https://github.com/sebastianchodur/price-monitor-agent): a browser agent that checks prices in online shops every day
- [lead-research-agents](https://github.com/sebastianchodur/lead-research-agents): three agents that read company websites and pick suitable customers
- [offer-generator](https://github.com/sebastianchodur/offer-generator): turns a customer's request into a priced offer that a salesperson approves

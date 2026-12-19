# AuroraStay Hotels — Policy Assistant (RAG Proof of Concept)

Internal question-answering over AuroraStay's guest-policy documents. Staff type a natural-language
question; the service retrieves the relevant policy passages, generates an answer grounded only in
those passages, and shows the sources so the answer can be verified before it reaches a guest.

## Why it exists

AuroraStay handles ~1,200 guest queries a week across 18 properties. Roughly 40% need facts from more
than one policy document, take 8–12 minutes to assemble by hand, and carry a 15–20% error rate. With
45% annual staff turnover, the knowledge needed to answer them keeps walking out of the door.

The POC's success criterion is **not** speed. It is the share of queries answered reliably with no
manual lookup, and — equally important — the reliability with which the system refuses to answer when
the documents do not cover the question.

## Architecture

```
Streamlit UI  ──HTTP──▶  Flask API  ──▶  ChromaDB (persisted, cosine)
 :8501                     :5000          BAAI/bge-small-en-v1.5 embeddings
                             │
                             └──────────▶  gpt-4o-mini (grounded generation, JSON-constrained)
```

| Component | Choice |
|---|---|
| Parsing | PyMuPDF, section-aware, tables re-emitted as markdown |
| Chunking | section-bounded recursive split, 900 chars / 150 overlap, provenance header per chunk |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-dim, CPU, asymmetric query prefix) |
| Vector store | ChromaDB persistent client, cosine distance, 86 chunks |
| Generation | `gpt-4o-mini`, temperature 0, closed-book prompt, declares `coverage` |
| Guardrail | escalate when `coverage == none` or best cosine similarity < 0.45 |

## Measured quality

Twenty benchmark queries (10 development + 10 held-out test), scored with DeepEval using `gpt-4o`
as judge. See `RESULTS.md` for the full table.

## Running it

```bash
export OPENAI_API_KEY=...        # and OPENAI_BASE_URL if you use a gateway
docker compose up --build
# UI  http://localhost:8501
# API http://localhost:5000/health
```

Run the services without Docker:

```bash
cd backend  && pip install -r requirements.txt && python app.py
cd frontend && pip install -r requirements.txt && BACKEND_URL=http://localhost:5000 streamlit run app.py
```

## API

```bash
curl -s localhost:5000/health
curl -s localhost:5000/query -H 'content-type: application/json' \
  -d '{"question":"What is the pet fee at ASH-CHI Loop?","top_k":6}' | jq
```

`POST /query` returns `answer`, `coverage` (`full`/`partial`/`none`), `escalate`,
`best_similarity`, `latency_ms` and every retrieved `source` with its citation, page, cosine
similarity and a `used` flag showing whether the model cited it.

## Repository layout

```
backend/   Flask API, RAG engine, serialised Chroma index, Dockerfile
frontend/  Streamlit UI, Dockerfile
```

## Scope and limits

* Internal use only. Answers are drafting aid for staff, not guest-facing copy.
* The property matrices in the policy PDFs are training references covering 6 of 18 properties;
  the live property profile remains the system of record.
* The index must be rebuilt whenever a policy PDF changes — the service will not notice an edit.

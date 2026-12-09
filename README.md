# HyDE RAG

Upload documents, ask a question, and see the top 3 hypotheses with confidence scores.
Uses Hypothetical Document Embeddings (HyDE) with Claude Sonnet 5.5 via OpenRouter.

## Run

```bash
pip install -r requirements.txt
cp .env.example .env        # then set OPENROUTER_API_KEY
PORT=8010 ./run.sh          # open http://localhost:8010
```

## How it works

1. **Upload** `.txt`, `.md` or `.pdf` files; they are chunked and indexed with TF-IDF (in memory).
2. **Ask** a question; the LLM writes 5 hypothetical answer passages.
3. Each hypothesis is matched against the chunks. Confidence = 0.5 × retrieval support + 0.5 × the model's own confidence.
4. The **Top 3 Hypotheses** tab shows the ranked results, evidence chunks and a grounded answer.

## Layout

- `app/main.py` – FastAPI routes
- `app/hyde.py` – HyDE pipeline (hypotheses, scoring, answer)
- `app/store.py` – document store and retrieval
- `app/llm.py` – OpenRouter client
- `static/index.html` – UI
- `samples/` – test PDF and example queries

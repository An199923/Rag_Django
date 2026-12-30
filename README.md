<<<<<<< HEAD
# RAG Study (Django + PostgreSQL/pgvector)

Experimental platform for the proposal: LLM-only vs RAG, chunk sizes 250/500/750/1000 tokens, Top-K 1/3/5/10.
Needs only: PostgreSQL with pgvector, a Hugging Face embedding model (runs locally), and a Gemini API key.

## 1. PostgreSQL with pgvector
Your compose uses `postgres:16`, which has no pgvector. Use `pgvector/pgvector:pg16` instead (same major version).
Back up first. The server is offline, so pull the image on a machine with internet:
    docker pull pgvector/pgvector:pg16
    docker save -o pgvector-pg16.tar pgvector/pgvector:pg16
    scp pgvector-pg16.tar user@SERVER:/tmp/        # server: podman load -i /tmp/pgvector-pg16.tar
Change `POSTGRES_IMAGE` in the server .env, then `podman compose up -d postgres`.
Create a separate database (keeps Open WebUI's data untouched):
    podman exec -it ai-postgres psql -U YOUR_USER -c "CREATE DATABASE rag_research;"

## 2. Models
**LLM = Gemini API.** Create a key in Google AI Studio and set in `.env`:
    LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
    LLM_API_KEY=<your key>      LLM_MODEL=<exact model name from AI Studio>
- Pin one exact model name for the whole study and never change it midway (Google updates "latest" aliases). Each run stores `llm_model`.
- Gemini models "think". Thinking tokens can use up `MAX_OUTPUT_TOKENS` and cut answers short, so keep `LLM_REASONING_EFFORT=low` and `MAX_OUTPUT_TOKENS=1024`. Use the same values for every condition.
- Temperature 0 is not fully deterministic on Gemini; use `--reps 3` and report the spread.
- Your document chunks and questions are sent to Google. Check the data-use terms of your API tier (free tiers may allow Google to use submitted data) before uploading anything private.
- Rate limits (HTTP 429) are retried automatically with waiting. A large run may still be slow on a free key.

**Embeddings = Hugging Face model running inside this app** (`EMBED_BACKEND=local`, uses sentence-transformers).
- Default: `Qwen/Qwen3-Embedding-0.6B` (1024 dimensions, long input). The model downloads once on first use.
- The model must accept at least your largest chunk (1,000 tokens + margin). Many small models stop at 256-512 tokens and would silently cut chunks. The app refuses such a model with a clear error. Long-input options: Qwen3-Embedding, BAAI/bge-m3, nomic-ai/nomic-embed-text-v1.5.
- `EMBED_DIM` must equal the model's vector size (bge-m3 1024, nomic 768). Set it BEFORE the first `migrate`. If you change models later: delete `kb/migrations/0002_initial.py`, drop and recreate the database, run `makemigrations` and `migrate`, then re-ingest. Never mix two embedding models in one experiment.
- Chunk sizes are counted with this model's own tokenizer, so a "500-token" chunk really fits the model.
- If the download fails with CERTIFICATE_VERIFY_FAILED (the same network issue that broke pip), download the model folder on another network, put it on disk, and set `EMBEDDING_MODEL` to that folder path.
- `EMBED_BACKEND=infinity` still works if you want your Infinity server instead.

## 2b. Run (PowerShell; only the Postgres tunnel is needed now)
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt          # sentence-transformers pulls PyTorch (large download)
    copy .env.example .env                   # fill in
    python manage.py migrate                 # also runs CREATE EXTENSION vector
    python manage.py createsuperuser
    python manage.py runserver 8010
Open http://localhost:8010 (log in with the superuser).

## 3. Experiment workflow
    python manage.py ingest docs\a.pdf docs\b.pdf         # or upload on the Documents page
    python manage.py load_questions questions.csv          # or add in admin; columns: question,reference_answer
    python manage.py run_experiments --batch pilot1 --reps 1
    python manage.py judge_runs --batch pilot1             # automated scores
    # add human scores (correctness_human, chunk_labels...) in /admin/kb/experimentrun/
    python manage.py export_runs --batch pilot1 --out pilot1.csv

`--design factorial` runs all 16 size x Top-K combinations instead of one-factor-at-a-time.

## Method notes
- Same system prompt, temperature (0), seed and max tokens in both modes; the user message differs only by the context block.
- Chunk sizes are measured in tokens of the Qwen3 tokenizer. The app refuses to start ingestion without it.
- Embeddings: local Hugging Face model, vectors normalised, same model for ingestion and queries.
- Retrieval = exact cosine search (no ANN index), so no approximation error. Add an HNSW index only if it gets slow.
- retrieval_ms includes embedding the question; generation_ms is the Gemini call (includes network time); total_ms is both.
- LLM-judge scores use the same Gemini model that answers (self-preference bias). Compare with the human columns.
- For LLM-only runs, faithfulness is checked against the reference answer + default-config retrieved chunks.
=======
# Rag_Django
This project is about the knowledge base(postgres and pgvector) rag integration and implementation of chatbot using django
>>>>>>> 20d1fb353235865eda6a197fea7e44f590a14d85

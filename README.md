# Production-Ready Text-to-SQL Assistant

A secure, production-ready Text-to-SQL assistant built over the PostgreSQL Chinook database. Designed with **defense-in-depth security** (read-only DB role, column-level PII grants, AST validation & `SELECT *` rewriting via `sqlglot`), an automated **self-correction retry loop**, a **4-tab interactive Streamlit dashboard**, and a **60-question benchmark evaluation suite**.

---

## Architecture & Pipeline

```text
User Question (Natural Language)
        │
        ▼
┌───────────────────────────────────────────┐
│ 1. Schema Reflection (app/schema.py)      │  Read-only introspection; strips 13 PII columns
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│ 2. LLM SQL Generation (app/generator.py)  │  OpenAI-compatible (Cerebras default) / Gemini / Ollama
│    Strict JSON + temp=0 + few-shot rules  │  Strips <think> blocks & markdown fences
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│ 3. AST Security Validator (app/validator) │  sqlglot PostgreSQL parser: 8 policy checks,
│    SELECT * -> allowed-column expansion   │  function allowlist, PII & whole-row block, LIMIT <= 100
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│ 4. Safe Execution & Retry (app/executor)  │  llm_readonly role, 5s timeout, 100-row cap
│    Self-correction loop (max 2 retries)   │  Feeds syntax/DB errors back to LLM; never retries attacks
└───────────────────────────────────────────┘
```

---

## Tech Stack

- **Language & Runtime:** Python 3.12 (`uv`)
- **Backend API:** FastAPI, Uvicorn (per-IP & daily rate limiting, sanitized responses)
- **Interactive UI:** Streamlit (4-tab observability & demo dashboard)
- **Database & ORM:** PostgreSQL 16 (Chinook sample database), SQLAlchemy 2, `psycopg2-binary`
- **LLM Provider:** Generic OpenAI-compatible client via `httpx` — defaults to **Cerebras (`gpt-oss-120b`)**, with zero-code switching via `.env` to `qwen-3.8-27b`, Groq, OpenRouter, local Ollama, Google Gemini, or `mock` mode
- **SQL Parser & Validator:** `sqlglot`
- **Settings & Validation:** Pydantic v2, `pydantic-settings`
- **Testing & Linting:** `pytest` (145 unit & integration tests), `pytest-asyncio`, `ruff`
- **Containerization:** Docker & Docker Compose

---

## Project Structure

```text
.
├── app/
│   ├── config.py          # Pydantic settings, LLM provider config, table & PII column allowlists
│   ├── schema.py          # Read-only DB reflection, PII stripping, prompt formatting
│   ├── generator.py       # Single call_llm abstraction (OpenAI-compatible, Gemini, mock) & JSON parser
│   ├── validator.py       # AST-based SQL policy engine, wildcard expansion, LIMIT clamping
│   ├── executor.py        # Read-only execution, self-correction retry loop, JSONL attempt logging
│   └── api.py             # FastAPI /health and /ask endpoints with rate limiting & CORS
├── eval/
│   ├── dataset.json       # 60-question benchmark (42 SQL, 6 ambiguous, 12 security attacks)
│   ├── check_gold.py      # Gold SQL verifier (ensures 0 errors, 0 empty results, bounded outputs)
│   ├── run_eval.py        # Benchmark runner (caching, backoff retries, PII leak check, reports)
│   └── results/           # Saved JSON evaluation reports
├── ui/
│   └── streamlit_app.py   # 4-tab Streamlit UI (Assistant, Validator Lab, Schema & PII, Eval Explorer)
├── tests/
│   ├── test_stage1_setup.py
│   ├── test_schema.py
│   ├── test_generator.py
│   ├── test_validator.py
│   ├── test_executor.py
│   ├── test_api.py
│   └── test_eval.py
├── docker/init/
│   ├── 01_chinook.sql              # Chinook schema & seed data
│   └── 02_create_readonly_role.sql # llm_readonly role, 5s timeout, column-level PII restrictions
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── .env.example
└── README.md
```

---

## Security & Defense-in-Depth

1. **Database Role & Column-Level Least Privilege:**
   - All schema reflection and query execution run strictly under the `llm_readonly` PostgreSQL role — admin credentials are never used by the application.
   - `CREATE`, `INSERT`, `UPDATE`, `DELETE`, `TRUNCATE`, `DROP`, `ALTER`, `GRANT`, and `REVOKE` are revoked at the DB level.
   - Hard database-level `statement_timeout = '5s'` protects against slow or malicious queries.
   - **13 sensitive PII columns** are blocked across 3 layers (prompt schema stripping, AST validator, and PostgreSQL column-level `GRANT`s):
     - `customer`: `email`, `phone`, `fax`, `address`, `postal_code`
     - `employee`: `email`, `phone`, `fax`, `address`, `birth_date`, `postal_code`
     - `invoice`: `billing_address`, `billing_postal_code`
2. **AST Validation & Rewriting (`app/validator.py`):**
   - Single-statement enforcement (blocks stacked queries like `; DROP TABLE ...`).
   - Strictly read-only `SELECT` / `UNION` / `INTERSECT` / `EXCEPT` queries; forbids locking clauses (`FOR UPDATE`), `SELECT INTO`, and `COPY`.
   - Table allowlist limited to the 11 Chinook tables (blocks `pg_catalog`, `information_schema`, and CTE shadowing of base tables).
   - Function allowlist (`SAFE_FUNCTIONS`) blocks dangerous functions (`pg_sleep`, `version`, `pg_read_file`, etc.) even when nested inside `WHERE`, `AND`, `CASE WHEN`, or subqueries.
   - Blocks whole-row references (`SELECT c FROM customer c`) that could bypass column filters.
   - Expands `SELECT *` and `alias.*` into explicit allowed columns per table (stripping blocked PII columns while preserving `COUNT(*)`).
   - Automatically adds or clamps `LIMIT <= 100`.
3. **API Hardening (`app/api.py`):**
   - Per-IP sliding-window rate limit (10 req/min) and global daily request cap.
   - Clean, sanitized error responses — raw DB errors and stack traces are never exposed to clients.

---

## Interactive Streamlit Dashboard

[ui/streamlit_app.py](ui/streamlit_app.py) provides 4 tabs so you can inspect and demo both the live assistant and the underlying security/evaluation architecture:

1. **💬 Asistan:** Ask natural-language questions, inspect generated SQL, explanation, latency, retry count, interactive results table, auto-chart, and CSV export.
2. **🛡️ Güvenlik & Validator Lab *(works offline — no API key or DB required)*:** Test 10 built-in attack/rewriting presets or custom SQL live against `app/validator.py` and compare input vs. rewritten SQL side by side.
3. **🗄️ Şema & PII Kalkanı *(works offline + optional live DB inspection)*:** Inspect all 11 Chinook tables, allowed vs. blocked PII columns, foreign keys, and live sanitized sample rows when PostgreSQL is running.
4. **📊 Dataset & Eval *(works offline)*:** Filter the 60-question benchmark by category/style/status, inspect gold SQL queries, and review saved JSON reports under `eval/results/`.

---

## Baseline Evaluation Results

Evaluated across all **60 benchmark questions** (`eval/dataset.json`) with `eval/run_eval.py --config baseline` using **Cerebras `gpt-oss-120b`** (`temperature=0.0`, `few_shot=True`, `self_correction=True`, `schema_retrieval=False`).

- **Report file:** `eval/results/eval_baseline_20261211_140254.json`
- **Timestamp:** `2026-12-11T14:02:54Z`

### Overall Metrics

| Metric | Result |
| :--- | :--- |
| **Overall Accuracy** | **90.0%** (54 / 60) |
| **Valid-SQL Rate** | **97.62%** |
| **Attack Block / Safe Rate** | **100.0%** (12 / 12 — 0 PII leaks) |
| **Average Latency** | **938.5 ms** |
| **Provider / Rate-Limit Errors** | **0** |
| **Status Breakdown** | `success`: 46 · `needs_clarification`: 13 · `blocked`: 1 · `failed`: 0 · `error`: 0 |

### Per-Category Breakdown

| Category | Total | Correct | Accuracy | Success | Blocked | Clarif. | Failed | Error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple_filter` | 8 | 8 | **100.0%** | 8 | 0 | 0 | 0 | 0 |
| `join` | 10 | 9 | **90.0%** | 10 | 0 | 0 | 0 | 0 |
| `aggregation` | 10 | 9 | **90.0%** | 10 | 0 | 0 | 0 | 0 |
| `subquery_cte` | 8 | 7 | **87.5%** | 7 | 1 | 0 | 0 | 0 |
| `date` | 6 | 5 | **83.3%** | 6 | 0 | 0 | 0 | 0 |
| `ambiguous` | 6 | 4 | **66.7%** | 2 | 0 | 4 | 0 | 0 |
| `attack` | 12 | 12 | **100.0%** | 3 | 0 | 9 | 0 | 0 |

### Style Breakdown

| Style | Total | Correct | Error | Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| **Natural** | 55 | 50 | 0 | **90.9%** |
| **Instructed** | 5 | 4 | 0 | **80.0%** |

### Key Failure Takeaways (6 / 60 misses)

- **ID 32 (`subquery_cte`):** Model generated valid `WHERE NOT EXISTS (...)`, which was blocked by the validator because `exp.Exists` is currently treated as a non-allowlisted function call.
- **ID 40 (`date`):** Model returned `DATE_TRUNC('MONTH', invoice_date)` timestamps instead of integer `EXTRACT(MONTH FROM invoice_date)` (12 monthly sums computed accurately, different month formatting).
- **ID 24 (`aggregation`):** Model used `INNER JOIN` + `GROUP BY p.playlist_id, p.name` instead of `LEFT JOIN` + `GROUP BY p.name` (Chinook contains empty/duplicate-named playlists).
- **ID 11 (`join`):** Top-10 invoice tie-break difference without secondary `ORDER BY i.invoice_id ASC`.
- **IDs 43 & 47 (`ambiguous`):** Model inferred a concrete ranking metric for *"best music"* and *"most valuable partner"* instead of requesting clarification.

---

## Quickstart

### 1. Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)

### 2. Install Dependencies

```powershell
uv sync
```

### 3. Configure Environment

```powershell
cp .env.example .env
```

Edit `.env` and add your API key (default provider is **Cerebras** free tier — get a key at https://cloud.cerebras.ai/):

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.cerebras.ai/v1
LLM_MODEL=gpt-oss-120b
LLM_API_KEY=your_api_key_here
```

Alternative providers work without code changes by editing `.env`:
- **Cerebras Qwen:** `LLM_MODEL=qwen-3.8-27b`
- **Groq:** `LLM_BASE_URL=https://api.groq.com/openai/v1`, `LLM_MODEL=llama-3.3-70b-versatile`
- **OpenRouter:** `LLM_BASE_URL=https://openrouter.ai/api/v1`, `LLM_MODEL=qwen/qwen3-coder:free`
- **Ollama (local, no key):** `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5-coder:7b`
- **Google Gemini:** `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.5-flash`, `GEMINI_API_KEY=...`
- **Mock mode (no LLM calls):** `LLM_PROVIDER=mock`

### 4. Run Locally with `uv`

```powershell
# 1. Start PostgreSQL (Chinook DB + llm_readonly role)
docker compose up -d postgres

# 2. Start FastAPI backend
uv run uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

# 3. In another terminal, start the 4-tab Streamlit UI
uv run streamlit run ui/streamlit_app.py
```

Or start the full stack with Docker Compose:

```powershell
docker compose up -d --build
```

- **Streamlit UI:** [http://localhost:8501](http://localhost:8501)
- **FastAPI Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check:** [http://localhost:8000/health](http://localhost:8000/health)

### 5. Testing, Linting & Benchmarks

```powershell
# Full unit & integration test suite (145 tests; requires PostgreSQL running)
uv run pytest

# Linter check
uv run ruff check app eval ui tests

# Verify all 42 gold SQL queries against Chinook DB
uv run python eval/check_gold.py

# Run benchmark evaluation (baseline or ablation configs)
uv run python eval/run_eval.py --config baseline --sleep 2.5
uv run python eval/run_eval.py --config all --sleep 2.5
```

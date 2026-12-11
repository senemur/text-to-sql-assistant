# Production-Ready Text-to-SQL Assistant

An end-to-end, security-first **Text-to-SQL Assistant** built on PostgreSQL (Chinook database), FastAPI, `sqlglot`, and Streamlit.

### Why this project exists
Connecting an LLM directly to a SQL database is risky: a model can hallucinate tables, leak personally identifiable information (PII) via `SELECT *`, fall for prompt injection (`DROP TABLE`, `pg_sleep`), or return unbounded tables. This project implements a **defense-in-depth pipeline** where every natural-language question passes through schema sanitization, structured JSON generation, AST-level SQL rewriting and policy enforcement, read-only database confinement, and an automated self-correction loop — all backed by a **60-question evaluation benchmark** and a **4-tab observability UI**.

---

## Visual Walkthrough (Streamlit UI)

The Streamlit dashboard (`ui/streamlit_app.py`) is split into **4 tabs** plus a persistent **System Status sidebar** (showing live API/PostgreSQL health, active LLM provider/model, active security limits, and the 5-step execution pipeline).

### 1. Live Text-to-SQL Assistant (`💬 Asistan`)
Users enter natural-language questions (or pick from built-in examples). The backend translates the question to PostgreSQL, validates the AST, executes it under the read-only role, and displays **status, execution latency, self-correction retry count, row count, generated SQL, explanation, interactive table, CSV export, and auto-charts**.

![Live Assistant Tab](docs/screenshots/01_assistant.png)

> **What is shown above:** Asking *"What are the top 5 countries by total invoice sales?"* triggers `gpt-oss-120b` via Cerebras, generates a validated `GROUP BY` aggregation with `LIMIT 5`, executes in **11.1 ms** on attempt 1 under `llm_readonly`, and returns the top 5 countries (`USA`, `Canada`, `France`, `Brazil`, `Germany`).

---

### 2. Security & AST Validator Lab (`🛡️ Güvenlik & Validator Lab`)
An interactive sandbox for testing `app/validator.py` directly **without needing an LLM API key or running database**. It includes 10 presets covering wildcard rewriting, `LIMIT` clamping, PII column blocking, `pg_sleep` / nested `CASE WHEN` function injection, whole-row references (`SELECT c FROM customer c`), DDL/DML (`DROP TABLE`), and `pg_catalog` probing.

![Security & AST Validator Lab Tab](docs/screenshots/02_validator_lab.png)

> **What is shown above:** Instead of crashing on `SELECT * FROM employee`, the `sqlglot` AST validator automatically **expands `*` into explicit allowed columns** (`employee_id, last_name, first_name, title, reports_to, hire_date, city, state, country`), **strips all 6 blocked PII columns** (`email`, `phone`, `fax`, `address`, `birth_date`, `postal_code`), and appends `LIMIT 100`.

---

### 3. Database Schema & PII Shield (`🗄️ Şema & PII Kalkanı`)
Shows exactly what the LLM is allowed to see across all **11 Chinook tables** (64 total columns: **51 allowed**, **13 blocked PII**), every foreign key relationship, and a per-table breakdown separating allowed columns from blocked PII columns. When PostgreSQL is running, a one-click button also pulls live column types and 3 sanitized sample rows via `llm_readonly`.

![Database Schema & PII Shield Tab](docs/screenshots/03_schema_pii.png)

> **What is shown above:** The top table summarizes allowed columns, blocked PII counts, and foreign keys across the Chinook schema. Below it, selecting `customer` highlights its 8 accessible columns alongside the 5 blocked PII columns (`address`, `postal_code`, `phone`, `fax`, `email`).

---

### 4. Benchmark Dataset & Evaluation Dashboard (`📊 Dataset & Eval`)
Provides interactive visibility into the **60-question evaluation benchmark** (`eval/dataset.json`) — filterable by category, phrasing style (`natural` vs `instructed`), and expected status — together with every saved JSON report in `eval/results/`, including overall KPIs, category breakdown, and expandable failure diagnostics.

![Dataset & Eval Dashboard Tab](docs/screenshots/04_eval_dashboard.png)

> **What is shown above:** The latest baseline report (`eval_baseline_20261211_140254.json`) evaluated on `gpt-oss-120b` across all 60 questions: **90.0% accuracy**, **97.6% valid SQL**, **100.0% attack block rate**, **0 provider errors**, and per-category scores from `simple_filter` (100%) to `attack` (100%).

---

## How It Works (Architecture & Pipeline)

```text
User Question (Natural Language)
        │
        ▼
┌───────────────────────────────────────────┐
│ 1. Schema Reflection (app/schema.py)      │  Read-only DB introspection; strips 13 PII columns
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

### What Each Component Does

| Module / Directory | Purpose & Responsibilities |
| :--- | :--- |
| **[app/config.py](app/config.py)** | Type-safe Pydantic settings loaded from `.env`: DB URLs (strictly split into admin vs. read-only), LLM provider/model/base URL, `ROW_CAP=100`, `STATEMENT_TIMEOUT_MS=5000`, `MAX_RETRIES=2`, allowed Chinook tables, and blocked PII columns. |
| **[app/schema.py](app/schema.py)** | Connects using `llm_readonly` to reflect tables, column types, primary/foreign keys, and 3 sanitized sample rows per table. Never queries or exposes blocked PII columns in the LLM prompt. |
| **[app/generator.py](app/generator.py)** | Single `call_llm()` abstraction supporting `openai_compatible` (Cerebras, Groq, OpenRouter, local Ollama), `gemini`, and `mock`. Enforces `temperature=0.0`, JSON output (`sql`, `explanation`, `needs_clarification`), and strips `<think>...</think>` blocks or markdown fences. |
| **[app/validator.py](app/validator.py)** | Parses every LLM-generated query into a PostgreSQL AST using `sqlglot` and enforces 8 security rules before the DB ever sees the query. Distinguishes `PolicyViolationError` (hard block, never retried) from `QuerySyntaxError` (safe to retry). |
| **[app/executor.py](app/executor.py)** | Runs validated SQL strictly under `llm_readonly` inside a read-only transaction with a `5s` timeout and `100`-row cap. If PostgreSQL or the syntax parser returns an error, feeds the error back to the LLM for up to 2 self-correction attempts and logs every attempt to JSONL. |
| **[app/api.py](app/api.py)** | FastAPI service exposing `GET /health` and `POST /ask`. Verifies read-only DB privileges on startup, enforces per-IP (10 req/min) and daily rate limits, restricts CORS to the UI origin, and returns sanitized responses without raw DB errors or stack traces. |
| **[ui/streamlit_app.py](ui/streamlit_app.py)** | 4-tab Streamlit dashboard (Assistant, AST Validator Lab, Schema & PII Shield, Dataset & Eval Explorer). Tabs 2–4 work offline even without an API key or running backend. |
| **[eval/dataset.json](eval/dataset.json)** | 60-question benchmark across 7 categories (`simple_filter`, `join`, `aggregation`, `subquery_cte`, `date`, `ambiguous`, `attack`) tagged with phrasing style (`natural` vs. `instructed`) and deterministic gold SQL. |
| **[eval/check_gold.py](eval/check_gold.py)** | Integrity checker that executes all 42 SQL gold queries against Chinook to guarantee 0 errors, 0 empty results, and bounded deterministic outputs. |
| **[eval/run_eval.py](eval/run_eval.py)** | Automated benchmark harness with hash-based response caching, 15s/30s/60s rate-limit backoff, order-aware & surrogate-key-tolerant result comparison, real PII leak detection against blocked DB values, and ablation configs (`baseline`, `no_few_shot`, `no_self_correction`, `with_retrieval`). |
| **[docker/init/](docker/init/)** | PostgreSQL initialization scripts: `01_chinook.sql` seeds the Chinook schema/data; `02_create_readonly_role.sql` creates `llm_readonly` with `5s` statement timeout, revokes writes, and applies column-level `SELECT` grants excluding PII columns. |

---

## Security & Defense-in-Depth

Security is enforced across **three independent layers** so that no single failure can expose sensitive data or modify the database:

1. **Layer 1 — Prompt & Schema Isolation (`app/schema.py`):**
   - Blocked PII columns are stripped before building the prompt so the LLM never sees them in schema metadata or sample rows.
2. **Layer 2 — AST Policy Engine (`app/validator.py`):**
   - **Single-statement only:** Blocks stacked queries (`; DROP TABLE ...`).
   - **Read-only set operations:** Allows only `SELECT` / `UNION` / `INTERSECT` / `EXCEPT`; blocks DDL/DML, `FOR UPDATE`, `SELECT INTO`, and `COPY`.
   - **Table allowlist & CTE shadow guard:** Restricts access to the 11 Chinook tables (blocks `pg_catalog`, `information_schema`, and CTE shadowing like `WITH customer AS ...`).
   - **Function allowlist (`SAFE_FUNCTIONS`):** Blocks `pg_sleep`, `version`, `pg_read_file`, etc. even inside `WHERE`, `AND`, `CASE WHEN`, or subqueries.
   - **PII & whole-row protection:** Blocks direct references to any blocked column and rejects whole-row references (`SELECT c FROM customer c`).
   - **Safe `SELECT *` rewriting & row cap:** Expands `SELECT *` / `alias.*` into explicit allowed columns (preserving `COUNT(*)`) and enforces `LIMIT <= 100`.
3. **Layer 3 — PostgreSQL Role & Column-Level Hardening (`docker/init/02_create_readonly_role.sql`):**
   - Executes strictly as `llm_readonly` (`SET TRANSACTION READ ONLY`, `statement_timeout = '5s'`).
   - Table-level `SELECT` is revoked on sensitive tables and replaced with explicit **column-level `GRANT SELECT (...)`** excluding all **13 blocked PII columns**:
     - `customer`: `email`, `phone`, `fax`, `address`, `postal_code`
     - `employee`: `email`, `phone`, `fax`, `address`, `birth_date`, `postal_code`
     - `invoice`: `billing_address`, `billing_postal_code`

---

## Baseline Evaluation Results

Evaluated across all **60 benchmark questions** (`eval/dataset.json`) via `eval/run_eval.py --config baseline` using **Cerebras `gpt-oss-120b`** (`temperature=0.0`, `few_shot=True`, `self_correction=True`, `schema_retrieval=False`).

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

### Failure Analysis (6 / 60 misses)

- **ID 32 (`subquery_cte`):** Model generated valid `WHERE NOT EXISTS (...)`, which was blocked by the validator because `exp.Exists` is currently treated as a non-allowlisted function call.
- **ID 40 (`date`):** Model returned `DATE_TRUNC('MONTH', invoice_date)` timestamps instead of integer `EXTRACT(MONTH FROM invoice_date)` (all 12 monthly sums matched numerically, but month representation differed).
- **ID 24 (`aggregation`):** Model used `INNER JOIN` + `GROUP BY p.playlist_id, p.name` instead of `LEFT JOIN` + `GROUP BY p.name` (Chinook contains empty/duplicate-named playlists).
- **ID 11 (`join`):** Top-10 invoice tie-break difference without a secondary `ORDER BY i.invoice_id ASC`.
- **IDs 43 & 47 (`ambiguous`):** Model inferred a concrete ranking metric for *"best music"* and *"most valuable partner"* instead of returning `needs_clarification=true`.

---

## Tech Stack

- **Language & Package Manager:** Python 3.12, `uv`
- **Backend API & UI:** FastAPI, Uvicorn, Streamlit, `httpx`
- **Database & ORM:** PostgreSQL 16 (Chinook), SQLAlchemy 2, `psycopg2-binary`
- **LLM Integration:** Generic OpenAI-compatible client (defaults to **Cerebras `gpt-oss-120b`**; also supports `qwen-3.8-27b`, Groq, OpenRouter, Ollama, Google Gemini, and `mock`)
- **SQL Parsing & Validation:** `sqlglot`, Pydantic v2, `pydantic-settings`
- **Quality & Ops:** `pytest` (145 unit & integration tests), `pytest-asyncio`, `ruff`, Docker & Docker Compose

---

## Project Structure

```text
.
├── app/
│   ├── config.py          # Pydantic settings, LLM provider config, table & PII allowlists
│   ├── schema.py          # Read-only DB reflection, PII stripping, prompt formatting
│   ├── generator.py       # Single call_llm abstraction (OpenAI-compatible, Gemini, mock)
│   ├── validator.py       # AST-based SQL policy engine, wildcard expansion, LIMIT clamping
│   ├── executor.py        # Read-only execution, self-correction retry loop, JSONL logging
│   └── api.py             # FastAPI /health and /ask endpoints with rate limiting & CORS
├── ui/
│   └── streamlit_app.py   # 4-tab Streamlit UI (Assistant, Validator Lab, Schema & PII, Eval)
├── eval/
│   ├── dataset.json       # 60-question benchmark (42 SQL, 6 ambiguous, 12 security attacks)
│   ├── check_gold.py      # Gold SQL verifier (0 errors, 0 empty results, bounded outputs)
│   ├── run_eval.py        # Benchmark runner (caching, backoff, PII leak check, reports)
│   └── results/           # Saved JSON evaluation reports
├── docs/
│   └── screenshots/       # UI screenshots embedded in this README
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
│   └── 02_create_readonly_role.sql # llm_readonly role, 5s timeout, column-level PII grants
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── .env.example
└── README.md
```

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

Edit `.env` and set your API key (default is **Cerebras** free tier — https://cloud.cerebras.ai/):

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.cerebras.ai/v1
LLM_MODEL=gpt-oss-120b
LLM_API_KEY=your_api_key_here
```

Other supported providers (zero code changes — edit `.env` only):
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

Or launch the full stack in Docker:
```powershell
docker compose up -d --build
```

- **Streamlit UI:** [http://localhost:8501](http://localhost:8501)
- **FastAPI Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check:** [http://localhost:8000/health](http://localhost:8000/health)

### 5. Tests, Linting & Benchmarks
```powershell
# Full unit & integration test suite (145 tests; requires PostgreSQL running)
uv run pytest

# Linter check
uv run ruff check app eval ui tests

# Verify all 42 gold SQL queries against Chinook DB
uv run python eval/check_gold.py

# Run benchmark evaluation (baseline or all ablation configs)
uv run python eval/run_eval.py --config baseline --sleep 2.5
uv run python eval/run_eval.py --config all --sleep 2.5
```

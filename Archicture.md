# Project Architecture — KLH Multilingual Course & Campus Policy Copilot

A Windows-native AI course and campus policy assistant powered by **Ollama (`llama3.2:latest` & `qwen3:4b`)**, **MongoDB (`campus_copilot`)**, **MCP Campus Connectors**, **FastAPI**, and **React**.

---

## 1. System Architecture

```text
  +-------------------------------------------------------------------+
  |  1. FRONTEND (Web App in Browser)          http://localhost:5173  |
  |  React + Tailwind UI (frontend/src/App.tsx)                       |
  |  - Switch Models (llama3.2:latest / qwen3:4b) & Languages live    |
  |  - Nested Course Tree: All / Multi-Folder / None (Links / Web)    |
  |  - Upload Files, View Citations, Revise Q&As, Summarize Full Chat |
  +---------------------------------+---------------------------------+
                                    |
                                    |  HTTP / JSON (model, courses, skip_rag)
                                    v
  +-------------------------------------------------------------------+
  |  2. BACKEND SERVER (FastAPI)               http://127.0.0.1:8080  |
  |  Main Gateway (backend/app/main.py)                               |
  |                                                                   |
  |  Step A -> Safety Check (safety.py)                               |
  |            Blocks prompt attacks & hides personal info (PII)      |
  |                                                                   |
  |  Step B -> Language & Intent Router (router.py)                   |
  |            Detects EN/TE/HI/TA/KN/ML/Code-Mixed & intent          |
  +------+--------------------+---------------------+-----------------+
         |                    |                     |                 |
         v                    v                     v                 v
  +-------------+   +--------------------+   +------------+   +---------------+
  | Python Tools|   | MongoDB Database   |   | Course RAG |   | MCP Connectors|
  | academic_   |   | 127.0.0.1:27017    |   | retriever  |   | campus_       |
  | tools.py    |   | DB: campus_copilot |   | .py        |   | connectors.py |
  |             |   |                    |   |            |   |               |
  | Exact CGPA, |   | Checks qa_history  |   | 30 files / |   | klh.edu.in    |
  | Attendance, |   | (scoped by model!) |   | 225 chunks |   | acmklh.com    |
  | Exam math   |   | >=72% match fast!  |   | (strict    |   | newerp.klu    |
  +------+------+   +---------+----------+   |  checkbox  |   +-------+-------+
         |                    ^              |  scoping)  |           |
         | saves              | saves + logs +-----+------+           |
         +------------------->|                    |                  |
                              |                    v                  v
                   +----------+---------------------------------------+
                   |  3. OLLAMA AI (Local LLM)        127.0.0.1:11434 |
                   |  Models: llama3.2:latest | qwen3:4b (client.py)  |
                   |                                                  |
                   |  - Prompt v2: Simple, focused, no Q repetition   |
                   |  - Strips <think>/</think> & echoed questions    |
                   |  - Dynamic full token capacity + citations       |
                   +--------------------------------------------------+
```

---

## 2. How Ollama (`llama3.2:latest` & `qwen3:4b`) Is Connected

- **Endpoint & Config:** Configured in `.env` (`OLLAMA_BASE_URL=http://127.0.0.1:11434/v1`, `DEFAULT_LLM_MODEL=llama3.2:latest`, `OLLAMA_NUM_CTX=4096`; `.env.example` / `client.py` default `OLLAMA_NUM_CTX=16384`).
- **Proxy Bypass:** Local `127.0.0.1` / `localhost` requests bypass system `HTTP_PROXY`/`HTTPS_PROXY` automatically (`urllib.request.ProxyHandler({})` and lazy `httpx.Client(trust_env=False)` so `httpx` remains optional for CI).
- **Live Model Switching:** `GET /api/v1/models` reports installed models; `ChatRequest.model` routes every chat/summary call to the selected model.
- **Auto-Start & Pre-Warm:** `scripts/dev.mjs` starts `ollama serve` silently if offline, and `warm_ollama_model_background()` pre-loads the default model into RAM (`keep_alive: "30m"`).
- **Reasoning Cleanup & Question Guard:** `_strip_think_tags()` strips `<think>...</think>`, standalone closing `</think>`, and unclosed Qwen3 reasoning preambles; `_clean_answer_text()` strips any echoed student question line.

---

## 3. How Live MCP Campus Connectors Work (`backend/app/mcp/`)

- **Registry:** `campus_connectors.py` exposes `list_mcp_tools()`, `call_mcp_tool()`, `detect_mcp_tool()`, and `search_all_mcp_sources()` using Python stdlib only (`urllib` + `html.parser`) with a 5-minute TTL cache.
- **REST Endpoints:** `GET /api/v1/mcp/tools` and `POST /api/v1/mcp/call` (count surfaced in `/health` as `mcp_connectors`).
- **Connected Sites:**
  1. `fetch_academic_calendars` → `https://klh.edu.in/academic-calendars/` (filters: `year`, `semester`, `program`).
  2. `fetch_campus_events` → `https://www.acmklh.com/events.html` + live parser for `https://www.acmklh.com/assets/data.js` (52 real events; checks `upcoming`, `ongoing`, and `past` by default plus `event_type`, `year`, and `keywords`).
  3. `fetch_klu_erp_portal` → `https://newerp.kluniversity.in/` (topics: `timetable`, `sports`, `attendance`, `results`, `fees`, `exam`; never bypasses login/CAPTCHA).

---

## 4. How MongoDB (`campus_copilot`) Is Connected

- **Connection:** Configured in `.env` (`MONGODB_URI=mongodb://127.0.0.1:27017`, `MONGODB_DB=campus_copilot`) via **PyMongo** with pooled/reused clients and automatic in-memory fallback if offline.
- **6 Collections Used:**
  - `qa_history` (`qa_store.py`): Saved Q&As, citations, `llm_model`, `rating`, and `reuse_count`; powers the **Revise** tab and **model-isolated** `>= 0.72` similar-question cache.
  - `query_logs` (`qa_store.py`): Complete audit trail of every incoming question.
  - `documents` (`ingest.py`): Metadata for all 30 indexed course files (pruned automatically when stale/duplicated).
  - `pages` (`ingest.py`): Extracted raw text per PDF page, Word doc, slide, or Excel sheet (130 pages).
  - `llm_traces` (`client.py`): Per-call token counts, latency, and daily cost tracking.
  - `feedback` (`main.py`): Thumbs-up (`+1`) and thumbs-down (`-1`) ratings linked by `trace_id`.

---

## 5. Complete Project Folder Structure

*(Excludes auto-generated `node_modules/`, `.venv/`, `.git/`, `__pycache__/`, `.pytest_cache/`, and `dist/`.)*

```text
campus-policy-copilot/
├── .env                                              # Active local config (Ollama, NUM_CTX, MongoDB, thresholds)
├── .env.example                                      # Shareable template for .env
├── .gitignore                                        # Blocks secrets, env files, local index, caches & build output
├── Archicture.md                                     # System architecture and complete folder tree (this file)
├── explaining.md                                     # Folder-by-folder explanation of every file
├── README.md                                         # Quick-start instructions and capabilities overview
├── package.json                                      # Root npm scripts (install, dev, start, test, build, ingest)
├── package-lock.json                                 # Root npm lockfile
├── pyrightconfig.json                                # Pyright/Pylance .venv and backend path config
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml                                 # GitHub Actions CI (pytest + frontend build on Windows)
│
├── backend/
│   ├── pyproject.toml                                # Python project & pytest settings
│   ├── requirements.txt                              # Minimal runtime & test Python dependencies (13 packages)
│   ├── app/
│   │   ├── __init__.py                               # Marks backend/app as a Python package
│   │   ├── config.py                                 # Loads .env settings into Pydantic Settings
│   │   ├── main.py                                   # FastAPI server, middleware, MCP routes & chat pipeline
│   │   ├── db/
│   │   │   ├── __init__.py                           # Marks db as a Python package
│   │   │   └── qa_store.py                           # MongoDB Q&A memory, query logs & model-isolated cache
│   │   ├── guardrails/
│   │   │   ├── __init__.py                           # Marks guardrails as a Python package
│   │   │   └── safety.py                             # Prompt-injection filter, PII redactor & citation validator
│   │   ├── llm/
│   │   │   ├── __init__.py                           # Marks llm as a Python package
│   │   │   ├── client.py                             # OpenAI-SDK Ollama/cloud client (env NUM_CTX) & llm_traces
│   │   │   └── router.py                             # Language detector, intent router & translation helper
│   │   ├── mcp/
│   │   │   ├── __init__.py                           # Exports MCP tool registry & fallback search
│   │   │   └── campus_connectors.py                  # Live filtered connectors (KLH Calendars, ACM Events, ERP)
│   │   ├── rag/
│   │   │   ├── __init__.py                           # Marks rag as a Python package
│   │   │   ├── ingest.py                             # Multi-format parser, relative doc_id, pruning & Mongo sync
│   │   │   └── retriever.py                          # Multi-course IDF-BM25 & exhaustive all-files retriever
│   │   └── tools/
│   │       ├── __init__.py                           # Marks tools as a Python package
│   │       └── academic_tools.py                     # Deterministic CGPA, attendance & exam calculators
│   ├── prompts/
│   │   └── rag_policy_v1.yaml                        # Active model-agnostic v2 grounded Q&A prompt
│   └── tests/
│       ├── __init__.py                               # Marks tests as a Python package
│       ├── test_api.py                               # 16 FastAPI, MCP, model-switch, cache & tree-scoping tests
│       ├── test_judge.py                             # 6 academic tool, language & rubric tests
│       ├── test_retrieval.py                         # 5 Hit Rate@5, MRR, trap & parser tests
│       └── test_security.py                          # 7 adversarial injection, PII & schema tests
│
├── data/
│   ├── golden_set.json                               # 52 multilingual evaluation items (used by test_retrieval.py)
│   ├── knowledge_base.json                           # Persisted local search index (30 files, 225 chunks)
│   └── raw_pdfs/
│       ├── AOOP course/                              # 4 files (handout PDF + Sessions 1–3)
│       ├── CIS course/                               # 10 files (Practical 1.1–1.3, Exp 2–7, Skill Exp-4)
│       ├── CNNP course/                              # 5 files (handout PDF + CN-Skill-1 to CN-Skill-4)
│       └── GEN AI course/                            # 11 files (GALE PDF + Week1–Week10)
│
├── frontend/
│   ├── index.html                                    # Dark-mode HTML host page
│   ├── package.json                                  # React 18, Vite 5, Tailwind CSS, lucide-react
│   ├── package-lock.json                             # Frontend npm lockfile
│   ├── postcss.config.js                             # PostCSS config (Tailwind + Autoprefixer)
│   ├── tailwind.config.js                            # Tailwind CSS scan paths & theme config
│   ├── tsconfig.json                                 # Strict TypeScript compiler config
│   ├── vite.config.ts                                # Vite dev server config (:5173)
│   └── src/
│       ├── App.tsx                                   # Chat UI, live model switcher, nested folder tree & MCP chat
│       ├── index.css                                 # Tailwind CSS base/components/utilities
│       ├── main.tsx                                  # React DOM entrypoint
│       └── vite-env.d.ts                             # Vite env TypeScript types
│
└── scripts/
    ├── dev.mjs                                       # Unified live launcher (reads BACKEND_PORT from .env)
    └── setup.mjs                                     # Automated dependency installer (npm install)
```

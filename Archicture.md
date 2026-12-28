# Project Architecture — KLH Multilingual Course & Campus Policy Copilot

A **Windows-native** and **cloud-deployable** AI course, coding-lab reviewer, and campus policy copilot powered by **OpenRouter**, **Google Gemini (Interactions API)**, **Ollama (`llama3.2:latest` & `qwen3:4b`)**, optional **Groq / OpenAI**, **MongoDB (`campus_copilot`)**, **MCP Campus Connectors**, **FastAPI**, and **React + Vite**.

---

## 1. System Architecture

```text
  +------------------------------------------------------------------------+
  |  1. FRONTEND (React + TypeScript + Tailwind)    http://localhost:5173  |
  |  frontend/src/App.tsx                                                  |
  |  - Live Model Switcher (OpenRouter / Gemini / Ollama / Groq / OpenAI)  |
  |  - Sidebar Modes: All Courses | Multi-Folder | None (Web) | Normal Chat|
  |  - Recursive Folder Tree (30 files / 331 chunks), Upload, Revise Tab   |
  +-----------------------------------+------------------------------------+
                                      |
                                      |  HTTP/JSON + SSE (/api/v1/chat/stream)
                                      v
  +------------------------------------------------------------------------+
  |  2. BACKEND GATEWAY (FastAPI)                   http://127.0.0.1:8080  |
  |  backend/app/main.py                                                   |
  |                                                                        |
  |  Security Middleware: CORS_ORIGINS, Budget Kill-Switch,                |
  |                       ADMIN_API_KEY & RATE_LIMIT_PER_MIN               |
  |                                                                        |
  |  Step A -> Guardrails (safety.py): Blocks prompt injection, hides PII  |
  |  Step B -> Language & Intent Router (router.py): EN/TE/HI/TA/KN/ML     |
  |  Step C -> Prompt Profile Selector (10 YAML templates in MongoDB)      |
  |  Step D -> 16K Rollover Token Pool (_TokenRolloverPool)                |
  +------+--------------------+---------------------+----------------------+
         |                    |                     |                   |
         v                    v                     v                   v
  +-------------+   +--------------------+   +-------------+   +---------------+
  | Python Tools|   | MongoDB Database   |   | Course RAG  |   | MCP Connectors|
  | academic_   |   | DB: campus_copilot |   | retriever + |   | campus_       |
  | tools.py    |   |                    |   | linter.py   |   | connectors.py |
  |             |   | 8 collections:     |   |             |   |               |
  | Exact CGPA, |   | qa_history, chunks,|   | 30 files /  |   | klh.edu.in    |
  | Attendance, |   | documents, pages,  |   | 331 chunks  |   | acmklh.com    |
  | Exam math   |   | query_logs, traces,|   | + 1s watcher|   | newerp.klu    |
  +------+------+   | feedback, prompts  |   | + static    |   +-------+-------+
         |          +---------+----------+   |   bug linter|           |
         +------------------->|              +------+------+           |
                              |                     |                  |
                              |                     v                  v
                +-------------+------------------------------------------+
                |  3. UNIFIED MULTI-PROVIDER LLM LAYER (client.py)       |
                |                                                        |
                |  - OpenRouter: GLM 5.3 Free, Nemotron 3.5 Lightning    |
                |                Free, Llama 3.3 70B Free, Gemini Helium,|
                |                ~google/gemini-flash-latest, 4-Hydrogen |
                |  - Google Gemini: gemini-helium (Interactions API),    |
                |                   gemini-2.0-flash                     |
                |  - Local Ollama: llama3.2:latest, qwen3:4b (16K ctx)   |
                |  - Optional Cloud: Groq (llama-3.3-70b), OpenAI        |
                +--------------------------------------------------------+
```

---

## 2. How Questions, Prompt Profiles & Deployment Work

### Request Flow (Asking → Answering)
1. **Guardrails (`safety.py`):** Blocks prompt-injection attacks and redacts PII (emails, phones, 12-digit IDs).
2. **Normal Chat / Casual Greeting (`_CASUAL_CHAT_RE` / `normal_chat=true`):** Skips RAG, cache, and MCP completely for natural personal-assistant replies with today's date and active model context.
3. **Deterministic Tools (`academic_tools.py`):** Computes exact CGPA, attendance eligibility/margins, and exam schedules when numbers or course codes are given.
4. **Model-Isolated Cache (`qa_store.py`):** Reuses verified (`rating != -1`) answers with `>= 72%` similarity scoped to the exact same `llm_model`.
5. **RAG Retrieval + Static Linter (`retriever.py` + `linter.py`):**
   - Multi-course checkboxes distribute fallback chunks evenly round-robin across every selected course.
   - Single-file (`doc_id`) broad queries return up to 8 chunks sorted sequentially by `(page, chunk_id)`.
   - Multi-file / code / review queries automatically run `run_static_linter()` (catching duplicate `def` methods, `pip install` typos, hyphen/underscore mismatches, pricing key drift, and placeholder credentials) and pass `MANIFEST_FILES` + `LINTER_FINDINGS` to the LLM.
6. **10 Specialized Prompt Profiles (`backend/prompts/`):**
   - `rag_policy`, `summary`, `explainer`, `comparison`, `mcp_web`, `exam_prep`, `code_lab`, `policy_rules`, `quick_fact`, and `systems_review`.
   - Verified routing accuracy: **9/10 exact matches** on the representative benchmark (with the 5-word `"Tell me about quantum computing"` sensibly routing to `quick_fact`).
7. **16,000-Token Rollover Pool (`_TokenRolloverPool`):**
   - Every model gets a `max_tokens` ceiling up to `16,000` per prompt (never forced to spend all 16K).
   - Unused tokens roll over to the next prompt pool; when exhausted, the pool cleanly resets to `16,000`.
8. **Streaming (`POST /api/v1/chat/stream`):** Server-Sent Events stream `meta`, token-by-token `token`, and `done` payloads.

### External Deployment Architecture
- **Database:** MongoDB Atlas (`M0` free tier) via `MONGODB_URI=mongodb+srv://...` and `MONGODB_DB=campus_copilot`.
- **Backend:** Docker container (`backend/Dockerfile`) deployed to **Render** (`render.yaml`), **Cloud Run**, or **Railway**, running `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}`.
  - Hardened with env-driven `CORS_ORIGINS`, `ADMIN_API_KEY` (`X-API-Key` or `Authorization: Bearer`), and sliding-window IP `RATE_LIMIT_PER_MIN` on all write/admin endpoints.
- **Frontend:** Static Vite build (`npm run build` → `dist/`) deployed to **Vercel** (`frontend/vercel.json`), **Netlify** (`frontend/netlify.toml`), or Cloudflare Pages with `VITE_API_BASE_URL` pointing to the backend HTTPS URL.
- **Inference:** Cloud APIs (**OpenRouter**, **Gemini**, **Groq**, **OpenAI**) respond in `< 2–7s` without needing a local GPU; local **Ollama** remains selectable on private GPU VMs or dev machines.

---

## 3. Model Comparison & Test Results

- **Automated Test Suite (`pytest backend/tests -v`):** **43/43 passed** (`6.68s`) covering API, RAG retrieval, `Hit Rate@5` / `MRR`, abstention traps, security (15/15 adversarial injections blocked), deterministic calculators, MCP connectors, Gemini Helium Interactions API, OpenRouter routing, Groq models & automatic `429` failover, Normal Chat, 16K rollover pool, adaptive patterns store, deterministic linter, and `POST /api/v1/review`.
- **Frontend Production Build (`npm --prefix frontend run build`):** Passed cleanly (`tsc && vite build`).
- **Observed Model Behavior:**
  - `openrouter/nvidia/nemotron-3.5-lightning:free`: Fast cloud replies (`~6.8s` for `"hi"`); reasoning model, fixed via `reasoning: {"effort": "low"}` + 16K rollover ceiling.
  - `openrouter/z-ai/glm-5.3:free` & `openrouter/meta-llama/llama-3.3-70b-instruct:free`: Free cloud OpenRouter models registered with `$0.00` cost tracking.
  - `gemini/gemini-helium`: Uses official `google-genai` `client.interactions.create` (`thinking_level=low`); requires billing enabled on Google AI Studio (or use `openrouter/google/gemini-helium`).
  - `ollama/llama3.2:latest`: Local CPU baseline (`~9 tok/s`, clean direct output).
  - `ollama/qwen3:4b`: Deeper local reasoning (`~5.6 tok/s`, `<think>` tags cleaned automatically).

---

## 4. MongoDB Collections (`campus_copilot`)

- `documents` (30 indexed files)
- `pages` (130 extracted pages/sheets)
- `chunks` (331 searchable chunks, synced by 1-second background watcher)
- `qa_history` (model-isolated Q&A cache + Revise tab)
- `query_logs` (complete audit trail)
- `llm_traces` (per-call tokens, latency, cost)
- `feedback` (`+1` / `-1` ratings)
- `prompt_profiles` (10 YAML templates with live usage/rating stats)

---

## 5. Complete Project Folder Structure

*(Excludes auto-generated `node_modules/`, `.venv/`, `.git/`, `__pycache__/`, `.pytest_cache/`, and `dist/`.)*

```text
campus-policy-copilot/
├── .env                                              # Active local config (API keys, provider, MongoDB, NUM_CTX)
├── .env.example                                      # Shareable env template (including prod security vars)
├── .gitignore                                        # Blocks .env, secrets, local index, caches & build output
├── Archicture.md                                     # System architecture, evaluation & tree (this file)
├── explaining.md                                     # File-by-file explanation of every module
├── README.md                                         # Quick-start & complete Windows run guide
├── render.yaml                                       # Render backend Docker blueprint
├── package.json                                      # Root npm scripts (install, dev, start, test, build, ingest)
├── package-lock.json                                 # Root npm lockfile
├── pyrightconfig.json                                # Pyright/Pylance .venv and backend path config
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml                                 # GitHub Actions CI (pytest + frontend build on Windows)
│
├── backend/
│   ├── Dockerfile                                    # Production Python 3.12-slim container image
│   ├── .dockerignore                                 # Excludes venv, tests, caches & .env from Docker image
│   ├── pyproject.toml                                # Python project & pytest settings
│   ├── requirements.txt                              # Runtime & test dependencies (includes google-genai)
│   ├── app/
│   │   ├── __init__.py                               # Marks backend/app as a Python package
│   │   ├── config.py                                 # Pydantic Settings (.env, keys, CORS, auth, rate limit)
│   │   ├── main.py                                   # FastAPI server, auth/rate limit, 16K pool, review & SSE
│   │   ├── db/
│   │   │   ├── __init__.py                           # Marks db as a Python package
│   │   │   └── qa_store.py                           # MongoDB Q&A memory, query logs & model-isolated cache
│   │   ├── guardrails/
│   │   │   ├── __init__.py                           # Marks guardrails as a Python package
│   │   │   └── safety.py                             # Prompt-injection filter, PII redactor & citation validator
│   │   ├── llm/
│   │   │   ├── __init__.py                           # Marks llm as a Python package
│   │   │   ├── client.py                             # OpenRouter, Gemini Interactions, Ollama, Groq, OpenAI client
│   │   │   └── router.py                             # Language detector, intent router & translation helper
│   │   ├── mcp/
│   │   │   ├── __init__.py                           # Exports MCP tool registry & fallback search
│   │   │   └── campus_connectors.py                  # Live filtered connectors (KLH Calendars, ACM Events, ERP)
│   │   ├── rag/
│   │   │   ├── __init__.py                           # Marks rag as a Python package
│   │   │   ├── adaptive_store.py                     # Saves & reuses learned answering processes + prompt hints
│   │   │   ├── ingest.py                             # Multi-format parser, doc_id hash, pruning & chunks sync
│   │   │   ├── linter.py                             # Deterministic static bug/typo/drift pre-checker
│   │   │   └── retriever.py                          # Multi-course IDF-BM25, query expansion & sequential ordering
│   │   └── tools/
│   │       ├── __init__.py                           # Marks tools as a Python package
│   │       └── academic_tools.py                     # Deterministic CGPA, attendance & exam calculators
│   ├── prompts/
│   │   ├── adaptive_patterns.json                    # Learned answering processes & prompt hints (auto-updated)
│   │   ├── rag_code_lab.yaml                         # Code/AWS/CLI/lab walkthrough profile
│   │   ├── rag_comparison.yaml                       # Side-by-side comparison profile
│   │   ├── rag_exam_prep.yaml                        # Viva/MCQ/exam revision profile
│   │   ├── rag_explainer.yaml                        # Beginner step-by-step explainer profile
│   │   ├── rag_mcp_web.yaml                          # Live MCP campus website filter profile
│   │   ├── rag_policy_rules.yaml                     # Strict rules/eligibility/policy profile
│   │   ├── rag_policy_v1.yaml                        # General grounded Q&A profile
│   │   ├── rag_quick_fact.yaml                       # Ultra-concise fact lookup profile
│   │   ├── rag_summary.yaml                          # Summary & exhaustive catalog profile
│   │   └── rag_systems_review.yaml                   # Senior AI systems reviewer (table + breakdown + bugs)
│   └── tests/
│       ├── __init__.py                               # Marks tests as a Python package
│       ├── test_api.py                               # 23 API, auth, rate-limit, Gemini, OpenRouter, pool & review tests
│       ├── test_judge.py                             # 6 academic tool, language & rubric tests
│       ├── test_retrieval.py                         # 5 Hit Rate@5, MRR, trap & parser tests
│       └── test_security.py                          # 7 adversarial injection, PII & schema tests
│
├── data/
│   ├── golden_set.json                               # 52 multilingual evaluation items
│   ├── knowledge_base.json                           # Persisted local search index (30 files, 331 chunks)
│   └── raw_pdfs/
│       ├── AOOP course/                              # 4 files (handout PDF + Sessions 1–3)
│       ├── CIS course/                               # 10 files (Practical 1.1–1.3, Exp 2–7, Skill Exp-4)
│       ├── CNNP course/                              # 5 files (handout PDF + CN-Skill-1 to CN-Skill-4)
│       └── GEN AI course/                            # 11 files (GALE PDF + Week1–Week10)
│
├── frontend/
│   ├── index.html                                    # Dark-mode HTML host page
│   ├── netlify.toml                                  # Netlify build & SPA redirect config
│   ├── vercel.json                                   # Vercel Vite SPA rewrite config
│   ├── package.json                                  # React 18, Vite 5, Tailwind CSS, lucide-react
│   ├── package-lock.json                             # Frontend npm lockfile
│   ├── postcss.config.js                             # PostCSS config (Tailwind + Autoprefixer)
│   ├── tailwind.config.js                            # Tailwind CSS scan paths & theme config
│   ├── tsconfig.json                                 # Strict TypeScript compiler config
│   ├── vite.config.ts                                # Vite dev server config (:5173)
│   └── src/
│       ├── App.tsx                                   # Chat UI, model switcher, Normal Chat, folder tree & MCP
│       ├── index.css                                 # Tailwind CSS base/components/utilities
│       ├── main.tsx                                  # React DOM entrypoint
│       └── vite-env.d.ts                             # Vite env TypeScript types
│
└── scripts/
    ├── dev.mjs                                       # Unified live launcher (reads BACKEND_PORT from .env)
    └── setup.mjs                                     # Automated dependency installer (npm install)
```

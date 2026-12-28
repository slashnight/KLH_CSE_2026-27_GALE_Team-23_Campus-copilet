# Complete File-by-File Explanation (`explaining.md`)

This guide explains **what every folder and every file** in `campus-policy-copilot` does and **its exact purpose**.

*(Auto-generated directories like `node_modules/`, `.venv/`, `.git/`, `__pycache__/`, `.pytest_cache/`, and `dist/` are excluded.)*

---

## 1. Root Folder (`campus-policy-copilot/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `.env` | Active local config: `DEFAULT_LLM_PROVIDER` (`openrouter`), `DEFAULT_LLM_MODEL` (`meta-llama/llama-3.3-70b-instruct:free`), `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `GEMINI_THINKING_LEVEL`, `OLLAMA_BASE_URL`, `OLLAMA_NUM_CTX`, `MONGODB_URI`, `MONGODB_DB`, and budget caps. |
| `.env.example` | Shareable template of `.env` including production hardening variables (`CORS_ORIGINS`, `ADMIN_API_KEY`, `RATE_LIMIT_PER_MIN`). |
| `.gitignore` | Blocks `.env`, API keys/certificates, `data/knowledge_base.json`, logs, `.venv/`, `node_modules/`, `dist/`, and temp files from Git. |
| `Archicture.md` | System architecture diagram, request flow, deployment architecture, model test results, and clean full folder tree. |
| `explaining.md` | This document — explains every folder and file in the repository. |
| `README.md` | Front-door overview, prerequisites, complete Windows PowerShell run guide, and feature summary. |
| `render.yaml` | Render backend Docker blueprint with `/health` check and secret env var placeholders. |
| `package.json` | Root npm scripts: `install` (`postinstall`), `dev`, `start`, `test`, `build`, and `ingest`. |
| `package-lock.json` | Root npm lockfile. |
| `pyrightconfig.json` | Configures Pyright/Pylance to resolve imports from `.venv` and `backend/`. |

---

## 2. CI/CD & Automation (`.github/` and `scripts/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `.github/workflows/ci-cd.yml` | GitHub Actions workflow running `pytest` and `npm run build` on `windows-latest`. |
| `scripts/setup.mjs` | Creates `.env` from `.env.example` if missing, installs `frontend/` packages, creates `.venv`, and installs `backend/requirements.txt`. |
| `scripts/dev.mjs` | Reads `BACKEND_PORT` from `.env`, starts Ollama if offline, checks MongoDB, launches FastAPI (`:8080`) and Vite (`:5173`). |

---

## 3. Backend Root (`backend/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `backend/Dockerfile` | Production Python 3.12-slim Docker image running `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}`. |
| `backend/.dockerignore` | Excludes `.venv/`, tests, caches, and `.env` from Docker build context. |
| `backend/pyproject.toml` | Python metadata and `pytest` settings (`pythonpath = ["."]`, `testpaths = ["tests"]`). |
| `backend/requirements.txt` | Python dependencies including `fastapi`, `uvicorn`, `openai`, `google-genai`, `PyMuPDF`, `python-docx`, `openpyxl`, `pymongo`, `pyyaml`, and `pytest`. |

---

## 4. Backend Application (`backend/app/`)

### Core Gateway & Config
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/config.py` | Cached Pydantic `Settings` loading `.env` keys (`gemini_api_key`, `openrouter_api_key`, `gemini_thinking_level`, `cors_origins`, `admin_api_key`, `rate_limit_per_min`, MongoDB, Ollama). |
| `backend/app/main.py` | FastAPI server: root `/` status, `/health`, `/api/v1/models`, `/api/v1/chat`, `/api/v1/chat/stream` (SSE next-token streaming), `/api/v1/review` (4-part structured review), `/api/v1/prompts`, `/api/v1/tokens` (16K rollover pool), `/api/v1/mcp/*`, `/api/v1/courses`, `/api/v1/documents`, `/api/v1/ingest`, `/api/v1/ingest-folder`, `/api/v1/rescan`, `/api/v1/history`, and `/api/v1/feedback`. Includes `Normal Chat` mode, smart `_parse_provider_model()`, admin API-key auth, IP rate limiting, and 1-second background chunk watcher. |

### Database (`backend/app/db/`)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/db/qa_store.py` | `MongoQAStore`: stores `qa_history` and `query_logs`, performs model-isolated `>= 0.72` similarity matching, skips `retrieval_only_mode` errors, and falls back to memory when MongoDB is offline. |

### Guardrails (`backend/app/guardrails/`)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/guardrails/safety.py` | Blocks prompt-injection attacks (`detect_prompt_injection`), redacts PII (`redact_pii`), and validates structured citations (`PolicyAnswerSchema`). |

### LLM Layer (`backend/app/llm/`)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/llm/client.py` | `UnifiedLLMClient` supporting **OpenRouter** (`glm-5.3:free`, `nemotron-3.5-lightning:free`, `llama-3.3-70b-instruct:free`, `gemini-helium`, `~google/gemini-flash-latest`, `gemini-4-hydrogen`), **Google Gemini Interactions API** (`client.interactions.create` with `thinking_level`), **Ollama** (`llama3.2:latest`, `qwen3:4b` with env `OLLAMA_NUM_CTX`), **Groq**, and **OpenAI**, plus `AuditLogger` (`llm_traces`). |
| `backend/app/llm/router.py` | Detects languages (`en`, `te`, `hi`, `ta`, `kn`, `ml`, `code_mixed`), classifies intent (`rag_lookup`, `tool_call`, `abstain`), and translates non-ASCII queries. |

### MCP Campus Connectors (`backend/app/mcp/`)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/mcp/__init__.py` | Exports MCP registry and fallback search helpers. |
| `backend/app/mcp/campus_connectors.py` | Stdlib-only live connectors with 5-minute TTL cache: **KLH Academic Calendars** (`klh.edu.in/academic-calendars/`), **ACM KLH Events** (`acmklh.com/assets/data.js`, 52 events across `past`, `ongoing`, `upcoming`), and **KL University ERP** (`newerp.kluniversity.in/`, login-gated). |

### RAG & Static Linter (`backend/app/rag/`)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/rag/adaptive_store.py` | Persistent `AdaptivePatternStore` saving newly learned answering processes and prompt hints to `adaptive_patterns.json` and MongoDB `adaptive_patterns` for reuse by all models. |
| `backend/app/rag/ingest.py` | Multi-format document parser (`.pdf`, `.doc`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.txt`, `.md`, `.json`), relative `doc_id` hashing, `prune_missing()`, and MongoDB `documents`/`pages`/`chunks` sync. |
| `backend/app/rag/linter.py` | Deterministic static pre-checker catching duplicate `def` methods, `pip install` typos, hyphen/underscore mismatches, `PRICING` model ID drift, and placeholder credentials, plus `audit_manifest_coverage()`. |
| `backend/app/rag/retriever.py` | Course-aware IDF-BM25 retriever with strict multi-course checkbox scoping (even round-robin fallback across checked courses), sequential reading order for broad single-file (`doc_id`) queries, and exhaustive all-files coverage. |

### Deterministic Tools (`backend/app/tools/`)
| File | What It Does & Purpose |
| :--- | :--- |
| `backend/app/tools/academic_tools.py` | Exact Python math for `calculate_cgpa_target`, `check_attendance_eligibility`, and `get_exam_schedule`. |

---

## 5. Prompts & Tests (`backend/prompts/` and `backend/tests/`)

- **10 Specialized YAML Prompt Profiles + `adaptive_patterns.json` (`backend/prompts/`):** `rag_policy_v1.yaml`, `rag_summary.yaml`, `rag_explainer.yaml`, `rag_comparison.yaml`, `rag_mcp_web.yaml`, `rag_exam_prep.yaml`, `rag_code_lab.yaml`, `rag_policy_rules.yaml`, `rag_quick_fact.yaml`, `rag_systems_review.yaml` (synced into MongoDB `prompt_profiles`), plus `adaptive_patterns.json` storing learned answering processes and prompt hints.
- **4 Test Modules (`backend/tests/` — 43 tests passing):**
  - `test_api.py` (25 tests): endpoints, auth, rate limiting, Gemini Helium Interactions API, OpenRouter `:free` routing, Groq models & automatic `429` failover, Normal Chat, 16K rollover pool, adaptive patterns store, deterministic linter, and `POST /api/v1/review`.
  - `test_judge.py` (6 tests): calculators, NL extraction, rubric calibration.
  - `test_retrieval.py` (5 tests): `Hit Rate@5`, `MRR`, traps, metadata filters, multi-format parsers.
  - `test_security.py` (7 tests): 15 adversarial prompts, PII redaction, citation validation.

---

## 6. Frontend & Deployment Configs (`frontend/`)

| File | What It Does & Purpose |
| :--- | :--- |
| `frontend/vercel.json` | Vercel SPA rewrite configuration (`npm run build` → `dist`). |
| `frontend/netlify.toml` | Netlify build and SPA redirect configuration. |
| `frontend/src/App.tsx` | Full chat workspace: live model selector dropdown (OpenRouter, Gemini, Ollama, Groq, OpenAI), language selector, **Courses** sidebar with **All Courses**, **None (Links / Web)**, **Normal Chat**, multi-folder checkboxes, recursive expandable file tree, **Revise (MongoDB)** tab, Upload/Folder indexing, citations, `Read → Thought → Verified` trace, and feedback buttons. |
| `frontend/src/main.tsx`, `index.css`, `vite-env.d.ts` | React entrypoint, Tailwind styles, and Vite TS types. |

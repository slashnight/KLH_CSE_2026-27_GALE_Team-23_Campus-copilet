# KLH Multilingual Course & Campus Policy Copilot

A **Windows-native** and **cloud-deployable** AI course, coding-lab reviewer, and campus policy copilot powered by **OpenRouter**, **Google Gemini (Interactions API)**, **Ollama (`llama3.2:latest` & `qwen3:4b`)**, optional **Groq / OpenAI**, **MongoDB (`campus_copilot`)**, **MCP Campus Connectors**, **FastAPI**, and **React + Vite** (TypeScript + Tailwind CSS).

Students can browse, check/uncheck, or upload course materials (`.pdf`, `.doc`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.txt`, `.md`, `.json`) under `data/raw_pdfs/<Course>/`, chat freely in **Normal Chat** mode, query live campus websites (`klh.edu.in`, `acmklh.com`, `newerp.kluniversity.in`), and ask questions in **English, Telugu, Hindi, Tamil, Kannada, Malayalam, or Tenglish/Hinglish** with clickable source citations.

---

## Run Backend & Frontend (Highlighted Quick Start)

> **Run all commands from the project root folder (`campus-policy-copilot/`).**
> The single shared Python virtual environment is at **`.venv/` in the project root** (there is no separate `.venv` inside `backend/`).

### 1. Start the Backend API Server (Terminal 1)
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8080
```
*(Uses `python -m uvicorn` instead of `uvicorn.exe` to avoid Windows `uv` trampoline errors.)*

Check these URLs in your browser:
- **Status JSON:** `http://127.0.0.1:8080/`
- **Health Check:** `http://127.0.0.1:8080/health`
- **All Available Models:** `http://127.0.0.1:8080/api/v1/models`
- **16K Rollover Token Pool:** `http://127.0.0.1:8080/api/v1/tokens`
- **Interactive API Docs:** `http://127.0.0.1:8080/docs`

### 2. Start the Frontend Chat UI (Terminal 2)
Open a **second PowerShell terminal** in the project root and run:
```powershell
npm --prefix frontend run dev
```
Then open **`http://localhost:5173`** in your browser.

---

## First-Time Laptop Setup

1. **Install prerequisites:** **Node.js 20+** and **Python 3.12+** (plus optional **MongoDB Community Server** on `127.0.0.1:27017` and **Ollama for Windows**).
2. **Install dependencies:**
   ```powershell
   npm install
   uv pip install --python .\.venv\Scripts\python.exe google-genai
   ```
3. **Create `.env` (copy from `.env.example` if missing) and add your API key(s):**
   ```env
   DEFAULT_LLM_PROVIDER=openrouter
   DEFAULT_LLM_MODEL=meta-llama/llama-3.3-70b-instruct:free

   # Add whichever provider key(s) you want to use (no quotes)
   OPENROUTER_API_KEY=sk-or-v1-your_key_here
   GEMINI_API_KEY=your_gemini_key_here
   GEMINI_THINKING_LEVEL=low
   GROQ_API_KEY=
   OPENAI_API_KEY=

   # Optional Local Ollama
   OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
   OLLAMA_NUM_CTX=16384

   # MongoDB (optional — falls back to in-memory if offline)
   MONGODB_URI=mongodb://127.0.0.1:27017
   MONGODB_DB=campus_copilot
   ```
4. All the open places to run AI models paid/free

1. OpenRouter (https://openrouter.ai/api/v1 via OPENROUTER_API_KEY):
  **`openrouter/z-ai/glm-5.3:free (Free)`**
  **`openrouter/nvidia/nemotron-3.5-lightning:free (Free)`**  
  **`openrouter/meta-llama/llama-3.3-70b-instruct:free (Paid)`**  
  **`openrouter/google/gemini-helium (paid)`**
  **`openrouter/~google/gemini-flash-latest (paid)`**
  **`openrouter/google/gemini-4-hydrogen (paid)`**

2. Google Gemini (GEMINI_API_KEY from google AI stdio):
  **`gemini/gemini-helium (via google-genai client.interactions.create)`**
  **`gemini/gemini-2.0-flash (via https://generativelanguage.googleapis.com/v1beta/openai/)`**

3. Local Ollama (http://127.0.0.1:11434/v1, offline & free):
  **`llama3.2:latest(install)`**       install ollama then install*`ollama pull llama3.2:latest`*
  **`qwen3:4b(install using ollama)`** install using*`ollama pull qwen3:4b`*
---

## All Connected Models & Where They Are Pulled From

| Dropdown Model ID | Provider | Pulled From / Endpoint | Auth / Cost | Routing Rule (`_parse_provider_model`) |
| :--- | :--- | :--- | :--- | :--- |
| **`openrouter/z-ai/glm-5.3:free`** | OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` (`$0.00` free) | `openrouter/*` or `vendor/model` or `*:free` → `openrouter` |
| **`openrouter/nvidia/nemotron-3.5-lightning:free`** | OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` (`$0.00` free) | Reasoning model (`effort: "low"` + 16K rollover ceiling) |
| **`openrouter/meta-llama/llama-3.3-70b-instruct:free`** *(default)* | OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` (`$0.00` free) | `vendor/model` or `*:free` → `openrouter` |
| **`openrouter/google/gemini-helium`** | OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` (paid credits) | `openrouter/*` → `openrouter` |
| **`openrouter/~google/gemini-flash-latest`** | OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` (paid credits) | Dynamic alias for newest Gemini Flash |
| **`openrouter/google/gemini-4-hydrogen`** | OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` (paid credits) | `openrouter/*` → `openrouter` |
| **`gemini/gemini-helium`** | Google Gemini | `google-genai` `client.interactions.create` | `GEMINI_API_KEY` *(requires billing on AI Studio)* | `gemini/*` or `gemini*` → `gemini` (`thinking_level=low`) |
| **`gemini/gemini-2.0-flash`** | Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | `GEMINI_API_KEY` | `gemini/*` → `gemini` |
| **`llama3.2:latest`** | Local Ollama | `http://127.0.0.1:11434/v1` | Local (`$0.00`, offline) | `:` tag or `llama3.2*` (without `/`) → `ollama` |
| **`qwen3:4b`** | Local Ollama | `http://127.0.0.1:11434/v1` | Local (`$0.00`, offline) | `:` tag or `qwen*` (without `/`) → `ollama` (`<think>` stripped) |
| **`groq/llama-3.3-70b-versatile`** *(auto-listed)* | Groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` *(free tier, `< 2s`)* | `groq/*` or bare name → `groq` (also primary failover on `429`) |
| **`groq/llama-3.1-8b-instant`** *(auto-listed)* | Groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` *(free tier, `< 1s`)* | Ultra-fast Groq fallback |
| **`groq/meta-llama/llama-4-scout-17b-16e-instruct`** *(auto-listed)* | Groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` *(free tier)* | `groq/*` → `groq` |
| **`openai/gpt-4o-mini`** *(auto-listed)* | OpenAI | `https://api.openai.com/v1` | `OPENAI_API_KEY` *(shown when key set)* | `openai/*` or `gpt-*` → `openai` |

---

## Commands to Test Every Model & Routing

### 1. Run Full Automated Test Suite (43 Tests)
```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```

### 2. Test Gemini Helium Interactions API Specifically
```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/test_api.py -k helium -v
```

### 3. Verify Provider Routing & Available Models (Offline Check)
```powershell
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend'); from app import main as m; [print(r, '->', m._parse_provider_model(r)) for r in ['openrouter/z-ai/glm-5.3:free','nvidia/nemotron-3.5-lightning:free','meta-llama/llama-3.3-70b-instruct:free','openrouter/google/gemini-helium','gemini/gemini-helium','llama3.2:latest','qwen3:4b']]"
```

### 4. Live-Test Every Connected Model With `"hi"` (Requires Running Backend)
```powershell
$models = (Invoke-RestMethod http://127.0.0.1:8080/api/v1/models).models | ForEach-Object { $_.name }
foreach ($m in $models) {
  $body = @{ query = "hi"; normal_chat = $true; model = $m; bypass_cache = $true } | ConvertTo-Json
  $r = Invoke-RestMethod -Uri http://127.0.0.1:8080/api/v1/chat -Method POST -ContentType "application/json" -Body $body
  Write-Host ("{0,-52} {1,-5} {2,7}ms" -f $m, $(if (-not $r.retrieval_only_mode) {"OK"} else {"FAIL"}), $r.latency_ms)
}
```

### 5. Add New Raw Files & Re-Index Chunks
Put any `.pdf`, `.doc`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.txt`, `.md`, or `.json` files inside `data/raw_pdfs/<CourseName>/`, then run:
```powershell
npm run ingest
```
*(Or index any custom folder from anywhere on your PC:)*
```powershell
$env:PYTHONPATH="backend"; .\.venv\Scripts\python.exe -m app.rag.ingest --docs-dir "C:\path\to\your\folder" --course "MyCourse"
```
This splits every file into `180`-word overlapping chunks, saves them to `data/knowledge_base.json` + MongoDB (`campus_copilot.chunks`), and makes them searchable immediately. While the backend is running, the **1-second background watcher** also auto-indexes files dropped into `data/raw_pdfs/` (or click **Rescan** in the UI).

### 6. Build Frontend Production Bundle
```powershell
npm --prefix frontend run build
```

---

## Optional: Docker Commands (Cloud / Container Testing)

> Docker is **not required** for normal local development on Windows                                     (use the `uvicorn` + `npm --prefix frontend run dev` commands above).
> If you want to run Docker locally, install **Docker Desktop for Windows** first and verify with     `docker --version`.
> When deploying to **Render** (`render.yaml`), **Railway**, or **Cloud Run**, the platform builds  `backend/Dockerfile` automatically from GitHub.

| Command | What It Does |
| :--- | :--- |
| **`docker --version`**      | Checks whether Docker Desktop is installed and available in your terminal. |
| **`docker build -t campus-copilot backend`** | Builds a self-contained backend container image named `campus-copilot` from `backend/Dockerfile` (Python 3.12, `requirements.txt`, `app/`, and `prompts/`). |
| **`docker run -d --name campus-api --env-file .env -p 8080:8080 campus-copilot`** | Starts the container in the background (`-d`), names it `campus-api`, loads your `.env` variables, and maps port `8080` on your PC to port `8080` inside the container. *(Stop your local `uvicorn` first so port `8080` is free.)* |
| **`docker ps`** | Lists running containers — confirm `campus-api` shows status `Up ...`. |
| **`docker logs -f campus-api`** | Streams live backend logs from the container to check for startup or API errors (`Ctrl+C` exits the log viewer without stopping the container). |
| **`docker stop campus-api`** | Stops the running `campus-api` container cleanly. |
| **`docker rm campus-api`** | Removes the stopped container (required before rebuilding/re-running with the same `--name campus-api`). |

**Quick Update Workflow After Editing Backend Code:**
```powershell
docker stop campus-api
docker rm campus-api
docker build -t campus-copilot backend
docker run -d --name campus-api --env-file .env -p 8080:8080 campus-copilot
```

**Verify the Running Container:**
```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
Invoke-RestMethod http://127.0.0.1:8080/api/v1/models
```
*(If connecting from inside Docker to local MongoDB/Ollama running on your Windows host, use `host.docker.internal` instead of `127.0.0.1`.)*

---

## Key Capabilities
- **Normal Chat Mode:** Dedicated **Normal Chat** checkbox in the sidebar skips folders/RAG, cache, and MCP websites for instant personal AI chat (with live date and active model context).
- **16,000-Token Rollover Pool:** Every model gets up to a `16,000`-token ceiling per prompt (`max_tokens`); unused tokens roll over to the next prompt pool (`GET /api/v1/tokens`) and cleanly reset when exhausted.
- **10 Specialized RAG Prompt Profiles + Adaptive Learning Store + Deterministic Linter:** Automatically selects from `rag_policy`, `summary`, `explainer`, `comparison`, `mcp_web`, `exam_prep`, `code_lab`, `policy_rules`, `quick_fact`, and `systems_review`. Newly learned answering processes and prompt hints are saved in `backend/prompts/adaptive_patterns.json` (and MongoDB `adaptive_patterns`) via thumbs-up feedback or `POST /api/v1/adaptive-prompts` and reused automatically by all models. Multi-file/code queries also run `backend/app/rag/linter.py` (`POST /api/v1/review`).
- **Automatic `429` Cloud Failover:** If a chosen cloud model hits a rate limit (`429`) or temporary error, the backend automatically retries the next configured free model (`Groq → OpenRouter free pool`) and logs the switch in `thinking_steps`.
- **Live MCP Campus Connectors (`backend/app/mcp/`):**
  - **KLH Academic Calendars** (`https://klh.edu.in/academic-calendars/`)
  - **ACM KLH Events** (`https://www.acmklh.com/events.html` + `assets/data.js`, 52 events across `past`, `ongoing`, `upcoming`)
  - **KL University ERP** (`https://newerp.kluniversity.in/`, honestly login-gated)
- **Nested Course Folder Tree & Live Chunk Watcher:** Multi-course checkboxes (even round-robin fallback across checked courses), sequential reading order for broad single-file (`doc_id`) queries, `30` files / `331` chunks synced every second into MongoDB `campus_copilot.chunks`.
- **Production Hardening:** Env-driven `CORS_ORIGINS`, two-tier `ADMIN_API_KEY` + `CLIENT_API_KEY` (`X-API-Key` / `Authorization: Bearer`), sliding-window IP `RATE_LIMIT_PER_MIN`, `/docs` disabled in `APP_ENV=production`, security headers, `backend/Dockerfile`, `render.yaml`, `frontend/vercel.json`, and `frontend/netlify.toml`.

---

## Project Documentation
- **[Archicture.md](./Archicture.md):** Visual system architecture diagram, request pipeline, deployment architecture, model test results, and clean full folder tree.
- **[explaining.md](./explaining.md):** Folder-by-folder explanation of every file in the repository and its purpose.
- **[PROJECT_EVAL_AND_DEPLOYMENT.md](./PROJECT_EVAL_AND_DEPLOYMENT.md):** Detailed per-model token usage, routing verification, prompt-selection logic, data flow, and external deployment guide.

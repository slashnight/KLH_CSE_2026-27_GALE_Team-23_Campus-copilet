# Complete Models, Speed, Routing & Pipeline Review Guide

A human-friendly, end-to-end review of **every AI model**, **provider/router capacity**, **answer speed**, **URL reading**, **data flow**, and **prompt/pipeline selection** inside **`campus-policy-copilot`**.

> **Honesty Note:** Latency figures marked *(measured)* come directly from your local MongoDB `llm_traces` and screenshots. Entries marked *(provider spec)* come from official Groq / OpenRouter / Google AI Studio limits and should be re-checked with the live test script at the bottom of this file.

---

## 1. Quick Verdict — Which Models Are Best to Use Right Now?

| Goal | Best Model to Pick | Why |
| :--- | :--- | :--- |
| **Best Overall Daily Driver (Fast & Free)** | **`groq/openai/gpt-oss-120b`** | ~500 tok/s, strong reasoning & coding, free tier (`10 RPM / 100 RPD`) |
| **Fastest Replies (`< 1–2s`)** | **`groq/openai/gpt-oss-20b`** | ~1,000 tok/s — ideal for Normal Chat, quick facts, and URL questions |
| **Best Huge-Context Coding / Multi-File Review** | **`openrouter/z-ai/glm-5.3:free`** or **`openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`** | 1M context window, strong multi-file debugging & architecture analysis |
| **Best Free Multimodal / Screenshot Model** | **`groq/qwen/qwen3.8-27b`** or **`openrouter/nvidia/nemotron-3.5-super-vl:free`** | Multimodal open-weight models suited for labs & diagrams |
| **Best Zero-Configuration Free Backup** | **`openrouter/openrouter/free`** | Automatically picks whichever free OpenRouter model is online right now |
| **Best Offline / Unlimited (No `429` Ever)** | **`ollama/llama3.2:latest`** | Runs 100% locally with zero rate limits (`~9 tok/s` on CPU) |
| **Best Local Reasoning (If You Don't Mind Waiting)** | **`ollama/qwen3:4b`** | Stronger local reasoning & multilingual (`~5.6 tok/s` on CPU; `<think>` auto-cleaned) |

---

## 2. All Connected Models — Capacity, Speed, Reasoning & Strengths

Every model shares your backend's **`16,000`-token rollover pool** (`max_tokens <= 16,000`, carrying unused tokens forward to the next prompt).

### A. Groq Free Tier (`GROQ_API_KEY` — `https://api.groq.com/openai/v1`)
> *Note: Groq retired `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` from free/self-serve accounts on Aug 16, 2026. Your backend is already updated to Groq's active free models below.*

| Model ID | Rate Limit *(spec)* | Speed *(spec)* | Reasoning | Strong At |
| :--- | :--- | :--- | :--- | :--- |
| **`groq/openai/gpt-oss-120b`** | `10 RPM / 100 RPD` (`8K TPM / 200K TPD`) | **~500 tok/s** | ⭐⭐⭐⭐⭐ | Complex Q&A, coding, multi-file systems review, RAG synthesis |
| **`groq/openai/gpt-oss-20b`** | `10 RPM / 100 RPD` (`8K TPM / 200K TPD`) | **~1,000 tok/s** | ⭐⭐⭐⭐ | Instant Normal Chat, quick facts, fast URL summaries |
| **`groq/qwen/qwen3.8-27b`** | `10 RPM / 100 RPD` (`8K TPM / 200K TPD`) | Very fast | ⭐⭐⭐⭐ | Tool-calling, multilingual answers, multimodal labs |
| **`groq/openai/gpt-oss-safeguard-20b`** | `10 RPM / 100 RPD` (`8K TPM / 200K TPD`) | Very fast | ⭐⭐⭐ | Policy/safety-strict questions and rule checking |

### B. OpenRouter Free & Gemini Tier (`OPENROUTER_API_KEY` — `https://openrouter.ai/api/v1`)
> *Free `:free` models share `20 RPM` and `50 RPD` (`1,000 RPD` permanently after a one-time `$10` lifetime credit purchase).*

| Model ID | Context *(spec)* | Cost | Reasoning | Strong At |
| :--- | :--- | :--- | :--- | :--- |
| **`openrouter/openrouter/free`** | Varies | `$0.00` | Auto | Auto-picks a live free model — great failover safety net |
| **`openrouter/z-ai/glm-5.3:free`** | `1M` | `$0.00` | ⭐⭐⭐⭐⭐ | Heavy coding, lab reviews, structured tables (can hit `429` during peaks) |
| **`openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`** | `1M` | `$0.00` | ⭐⭐⭐⭐⭐ | Deep architecture reasoning & large multi-file synthesis |
| **`openrouter/nvidia/nemotron-3.5-super-vl:free`** | `1M` | `$0.00` | ⭐⭐⭐⭐ | Multimodal reasoning & diagram/lab understanding |
| **`openrouter/nvidia/nemotron-3.5-lightning:free`** | High | `$0.00` | ⭐⭐⭐⭐ | Measured: avg **`8.65s`** (`950 in + 478 out`, `effort: "low"`) |
| **`openrouter/meta-llama/llama-3.3-70b-instruct:free`** | High | `$0.00` | ⭐⭐⭐⭐ | Clean, direct answers without heavy hidden thinking overhead |
| **`openrouter/google/gemini-helium`** | High | Paid credits | ⭐⭐⭐⭐⭐ | Gemini Helium via OpenRouter (no Google AI Studio billing needed) |
| **`openrouter/~google/gemini-flash-latest`** | High | Paid credits | ⭐⭐⭐⭐ | Dynamic alias always pointing to newest Gemini Flash |
| **`openrouter/google/gemini-4-hydrogen`** | High | Paid credits | ⭐⭐⭐⭐⭐ | High-throughput coding & agentic workflows |

### C. Google AI Studio Direct (`GEMINI_API_KEY`)
| Model ID | Transport | Status / Notes |
| :--- | :--- | :--- |
| **`gemini/gemini-helium`** | `google-genai` `client.interactions.create` (`thinking_level=low/medium`) | Verified SDK routing; your current key returned **`403`** (project needs billing enabled on AI Studio) |
| **`gemini/gemini-3.8-flash`** | OpenAI-compatible Gemini API | Listed as AI Studio free-tier Flash (if project allows free tier) |
| **`gemini/gemini-3.5-flash-lite`** | OpenAI-compatible Gemini API | Lightweight fast AI Studio free-tier option |
| **`gemini/gemini-4-hydrogen`** | OpenAI-compatible Gemini API | High-efficiency workhorse model |
| **`gemini/gemini-2.0-flash`** | OpenAI-compatible Gemini API | Fast direct Gemini Flash endpoint |

### D. Local Ollama (`http://127.0.0.1:11434/v1`, 100% Offline)
| Model ID | Rate Limit | Measured Avg Tokens (`llm_traces`) | Measured Avg Latency (CPU) | Strong At |
| :--- | :--- | :--- | :--- | :--- |
| **`ollama/llama3.2:latest`** | **Unlimited** | `975 in + 315 out = 1,291 tok` (37 calls) | **`100.7s`** (~9 tok/s; `46.1s` MCP) | Clean, direct offline answers; never hits `429` |
| **`ollama/qwen3:4b`** | **Unlimited** | `711 in + 581 out = 1,292 tok` (14 calls) | **`178.8s`** (~5.6 tok/s; up to `206s`) | Stronger offline reasoning & multilingual; `<think>` auto-stripped |

### E. Optional Direct OpenAI (`OPENAI_API_KEY`)
- **`openai/gpt-4o-mini`** — Auto-listed whenever `OPENAI_API_KEY` is configured (`< 3s` cloud speed).

---

## 3. Which Router Handles the Most Requests?

1. **Local Ollama** → **Unlimited** requests/day (limited only by your laptop's CPU/RAM).
2. **Groq Free Tier** → **~400 requests/day** combined across your 4 free models (`100 RPD` each, `10 RPM` each). Best **reliability + speed** for zero dollars.
3. **OpenRouter Free Tier** → **`50 RPD`** on new accounts (`20 RPM`), jumping to **`1,000 RPD`** permanently after a one-time `$10` credit purchase.
4. **Automatic `429` Failover (Built Into `main.py`):**
   If your selected cloud model hits **`429`**, returns empty output, or goes down temporarily, the backend automatically tries up to **4 backup free models** in order:
   ```text
   groq/openai/gpt-oss-120b
     -> groq/openai/gpt-oss-20b
     -> groq/qwen/qwen3.8-27b
     -> openrouter/openrouter/free
     -> openrouter/meta-llama/llama-3.3-70b-instruct:free
     -> openrouter/nvidia/nemotron-3.5-lightning:free
   ```
   The switch is logged transparently in `thinking_steps`.

---

## 4. Which Models Can Open a URL, Read It, and Filter the Page?

**ALL of your models can read your URLs** — because the model does **not** fetch the web directly. Your Python **MCP Connector** (`backend/app/mcp/campus_connectors.py`) does the fetching, cleaning, and filtering first:

1. **Fetch & Cache (5-minute TTL):** Downloads the page using Python stdlib (`urllib` + `html.parser`), stripping `<nav>`, `<header>`, and `<footer>` noise.
2. **Parallel Fallback (`ThreadPoolExecutor(max_workers=3)`):** Checks `acmklh.com` (parses the real `assets/data.js` database with **52 events** across `past`, `ongoing`, and `upcoming`), `klh.edu.in/academic-calendars/`, and `newerp.kluniversity.in/` **in parallel**.
3. **Smart Filters (`extract_mcp_filters`):** Filters by `year`, `semester`, `program`, `event_type`, `timeframe`, `topics`, and keywords — never dumps the entire webpage into the answer.
4. **Security & Auth Honesty:** Blocks SSRF/private IPs on custom URLs and **never** bypasses login/CAPTCHA on `newerp.kluniversity.in`.

**Best models to pair with URLs:** `groq/openai/gpt-oss-20b` (`< 2s`), `groq/openai/gpt-oss-120b` (`< 3s`), `openrouter/meta-llama/llama-3.3-70b-instruct:free` (`~3–5s`), or `openrouter/~google/gemini-flash-latest`.

---

## 5. How Long Does Each Task Take? (Expected Speed)

| Task Type | Deterministic / Cache | Cloud (Groq / OpenRouter) | Local Ollama (CPU) |
| :--- | :---: | :---: | :---: |
| **CGPA / Attendance / Exam Math** | **`< 5ms`** (`0` tok) | — | — |
| **Similar Question Cache Hit (`>= 72%`)** | **`< 50ms`** (`0` tok) | — | — |
| **Normal Chat (`"hi"`, general Q&A)** | — | **`1–7s`** | `15–45s` |
| **URL / MCP Campus Lookup** | — | **`2–10s`** *(with 5-min cache)* | `45–200s` |
| **Single Course File (`doc_id`, up to 8 chunks)** | — | **`2–8s`** | `60–150s` |
| **Coding / Lab Walkthrough** | — | **`2–10s`** | `60–180s` |
| **Complete Folder / Systems Review (up to 25 files)** | — | **`5–20s`** | `180–240s+` |

---

## 6. How Data Flows Through the Entire Project

```mermaid
flowchart TD
    A["1. Student asks in React UI (localhost:5173)<br/>query + model + language + courses / doc_id / normal_chat"] --> B["2. FastAPI Gateway (main.py :8080)<br/>CORS + Rate Limit + API Key Auth + Security Headers"]
    B --> C["3. Safety Guardrail (safety.py)<br/>Blocks prompt injection (15/15 CI + 4/4 spot check) & redacts PII"]
    C --> D["4. Language & Intent Router (router.py)<br/>Detects EN/TE/HI/TA/KN/ML/Code-Mixed + Intent"]
    D --> E{"5. Route Decision"}
    E -- "Normal Chat / Greeting" --> F["general_llm (Skip RAG, Cache & MCP)<br/>Injects live date + active model"]
    E -- "Attendance / CGPA / Exam #'s" --> G["academic_tools.py<br/>Exact Python Math (0 LLM tokens)"]
    E -- ">= 72% match, same model" --> H["MongoDB qa_history Cache<br/>Instant Replay (0 LLM tokens)"]
    E -- "URL / Campus keywords" --> I["mcp/campus_connectors.py<br/>Parallel fetch + filter + 5-min cache"]
    E -- "Course / File / Folder" --> J["retriever.py (30 files / 331 chunks)<br/>IDF-BM25 + synonyms + bigram + round-robin"]
    J --> K["linter.py (Static Bug Pre-Checker)<br/>Duplicate defs, pip typos, naming, pricing drift"]
    F --> L["6. select_prompt_profile() + adaptive_patterns.json<br/>Picks 1 of 10 YAML Templates + Learned Hint"]
    I --> L
    K --> L
    L --> M["7. _TokenRolloverPool (<= 16,000 tokens)<br/>Adaptive thinking_level ('low' / 'medium')"]
    M --> N["8. UnifiedLLMClient + Auto 429 Failover<br/>Groq -> OpenRouter -> Gemini -> Ollama"]
    N --> O["9. Cleanup & Verification<br/>_strip_think_tags + _clean_answer_text + Citations + Confidence (0-1)"]
    O --> P["10. Save to MongoDB + Roll Over Unused Tokens<br/>qa_history, query_logs, llm_traces, prompt_profiles, adaptive_patterns"]
```

---

## 7. How Your Question Selects the Right RAG Pipeline & Answer Format

The backend checks triggers in **strict priority order** (first match wins) and loads the exact matching template from `backend/prompts/`:

| Priority | Prompt Profile | When It Triggers | Output Format Decided |
| :---: | :--- | :--- | :--- |
| **1** | `mcp_web` | Campus URL / event / calendar / ERP question | Filtered direct facts + matching URLs (no raw HTML dump) |
| **2** | `systems_review` | Review / audit / bugs / walkthrough **OR** automatically on multi-file / exhaustive folder queries | **Summary Table → File-by-File Breakdown → Bugs, Typos & Caveats** (merged with `LINTER_FINDINGS`) |
| **3** | `comparison` | `compare`, `contrast`, `vs`, `difference`, `pros and cons` | Structured side-by-side comparison |
| **4** | `exam_prep` | `viva`, `mcq`, `quiz`, `important questions`, `revision` | Practice Q&As / MCQs / revision bullets |
| **5** | `code_lab` | `code`, `algorithm`, `aws cli`, `ec2`, `s3`, `lambda`, `experiment N` | Step-by-step commands, code & explanation |
| **6** | `policy_rules` | `rule`, `regulation`, `eligibility`, `condonation`, `credits`, `attendance` | Exact rule/threshold + cited source |
| **7** | `summary` | `summarize`, `overview`, `syllabus`, `list all`, catalog queries | Concise numbered overview covering all items |
| **8** | `explainer` | Follow-ups, examples, `explain`, `how does`, `beginner`, `simple words` | Plain-English intuition → step-by-step → example |
| **9** | `quick_fact` | Short `<= 5`-word non-followup question | Direct 1–3 sentence answer |
| **10** | `rag_policy` | Default fallback | Grounded, beginner-friendly cited answer |

**Plus:** Whenever an answer gets a **thumbs-up (`+1`)**, its winning structure and keywords are saved to **`backend/prompts/adaptive_patterns.json`** (and MongoDB `adaptive_patterns`) and automatically injected into future prompts across **all** models!

---

## 8. Verification & One-Paste Live Model Tester

- **Automated Tests:** `.\.venv\Scripts\python.exe -m pytest backend/tests -v` → **43 / 43 passed**
- **Frontend Build:** `npm --prefix frontend run build` → **succeeded**
- **Docker / Cloud Readiness:** `backend/Dockerfile` mirrors repo layout (`/app/backend/...`), `ingest.py` hydrates directly from MongoDB Atlas and skips disk pruning in `APP_ENV=production`, and `render.yaml` includes all provider keys.

To **live-test every single model** on your laptop right now (with backend running on `:8080`):
```powershell
$models = (Invoke-RestMethod http://127.0.0.1:8080/api/v1/models).models | ForEach-Object { $_.name }
foreach ($m in $models) {
  $body = @{ query = "hi"; normal_chat = $true; model = $m; bypass_cache = $true } | ConvertTo-Json
  $r = Invoke-RestMethod -Uri http://127.0.0.1:8080/api/v1/chat -Method POST -ContentType "application/json" -Body $body
  Write-Host ("{0,-50} -> {1,-40} {2,6}ms  {3}" -f $m, $r.llm_model, $r.latency_ms, $(if (-not $r.retrieval_only_mode) {"OK"} else {"FAIL"}))
}
```

# KLH Multilingual Course & Campus Policy Copilot

A **100% Windows-native** Multilingual Course & Campus Policy Copilot powered by **Ollama (`llama3.2:latest` & `qwen3:4b`)**, **MongoDB (`campus_copilot`)**, **MCP Campus Connectors**, **FastAPI**, and **React + Vite** (TypeScript + Tailwind CSS).

Students can browse, check/uncheck, or upload course materials (`.pdf`, `.doc`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.txt`, `.md`, `.json`) under `data/raw_pdfs/<Course>/`, query live campus websites (`klh.edu.in`, `acmklh.com`, `newerp.kluniversity.in`), and ask questions in **English, Telugu, Hindi, Tamil, Kannada, Malayalam, or Tenglish/Hinglish** with clickable source citations.

---

## Prerequisites (Windows)
1. **Node.js 20+** and **Python 3.12+**
2. **Ollama for Windows** with `llama3.2:latest` (and optionally `qwen3:4b`) pulled:
   ```powershell
   ollama pull llama3.2:latest
   ollama pull qwen3:4b
   ```
3. **MongoDB Community Server** on `mongodb://127.0.0.1:27017` *(optional: automatically falls back to in-memory storage if offline)*

---

## Quick Start

```powershell
npm install       # Creates .env, installs frontend packages + Python .venv dependencies
npm run dev       # Auto-starts Ollama + FastAPI (:8080) + React UI (:5173)
```

- **Web App:** `http://localhost:5173`
- **API Docs:** `http://127.0.0.1:8080/docs`

### Additional Commands
```powershell
npm start         # Alias for npm run dev
npm test          # Run all 34 automated pytest tests
npm run build     # Type-check (tsc) and build the React frontend
npm run ingest    # Re-index all course folders inside data/raw_pdfs/
```

---

## Key Capabilities
- **Dual Local Ollama Models (`llama3.2:latest` ↔ `qwen3:4b`):** Live model selector dropdown in the header (`GET /api/v1/models`), strict per-model answering (model-isolated MongoDB cache), live model status/token meter, automatic `<think>`/`</think>` reasoning cleanup, and configurable context size via `OLLAMA_NUM_CTX` (`4096` in local `.env` for faster CPU responses; `16384` default in `.env.example` / `client.py`).
- **Live MCP Campus Connectors (`backend/app/mcp/`):**
  - **KLH Academic Calendars** (`https://klh.edu.in/academic-calendars/`): filters calendar PDF links & content by `year`, `semester`, and `program`.
  - **ACM KLH Events** (`https://www.acmklh.com/events.html` + live `assets/data.js` parser): filters 52+ real events across **past, ongoing, and upcoming** timeframes, `event_type`, `year`, and keywords.
  - **KL University ERP** (`https://newerp.kluniversity.in/`): covers `timetable`, `sports`, `attendance`, `results`, `fees`, and `exam` topics (honestly notes login/CAPTCHA requirement without bypassing auth).
  - Automatic live-website fallback whenever local course documents don't match, plus **None (Links / Web)** mode (`skip_rag`) in the sidebar.
- **Nested Course Folder Tree & Multi-Select Checkboxes:** Check **All Courses**, **None (Links / Web)**, or any combination of individual courses (`AOOP course`, `CIS course`, `CNNP course`, `GEN AI course`), and expand every nested subfolder all the way down to individual files (`30` documents, `225` chunks).
- **Focused, Simple, High-Capacity Answers (`rag_policy_v1.yaml` v2):** Reads the full question, answers strictly what is asked in simple beginner-friendly language, never repeats the question or dumps full webpages, deduplicates citations, and uses full dynamic output token budgets (`900–2,048` tok EN / `1,400–3,200` tok non-EN).
- **MongoDB Q&A Memory & Cache (`campus_copilot`):** Saves every Q&A (`qa_history`), query event (`query_logs`), document/page text, LLM trace, and rating; reuses verified similar answers (`>= 72%` match, strictly scoped to the same model) in `< 1s`.
- **Deterministic Academic Calculators:** Exact Python math for CGPA targets, attendance eligibility/margins, and exam schedules (`academic_tools.py`).
- **Security Guardrails:** Prompt-injection blocking, PII redaction (email, phone, 12-digit IDs), citation validation, and daily spend kill-switch (`safety.py`).

---

## Project Documentation
- **[Archicture.md](./Archicture.md):** Visual system architecture diagram, Ollama, MongoDB & MCP connection flow, and complete folder/file tree.
- **[explaining.md](./explaining.md):** Folder-by-folder explanation of every file in the repository and its purpose.

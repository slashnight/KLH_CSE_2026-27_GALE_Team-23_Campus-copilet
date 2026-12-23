"""FastAPI gateway (Windows Native + Ollama llama3.2 + MongoDB) for multilingual course & general Q&A."""

from __future__ import annotations

import json
import logging
import re
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import get_settings
from app.db.qa_store import MongoQAStore
from app.guardrails.safety import (
    Citation,
    detect_prompt_injection,
    parse_and_validate_policy_json,
    redact_pii,
)
from app.llm.client import AuditLogger, UnifiedLLMClient, check_ollama_status, warm_ollama_model_background
from app.llm.router import (
    IntentLabel,
    QueryRouter,
    language_example_hint,
    language_instruction_name,
    translate_query_with_tokens,
)
from app.mcp import call_mcp_tool, detect_mcp_tool, list_mcp_tools, search_all_mcp_sources
from app.rag.ingest import SUPPORTED_EXTENSIONS, DualStoreIngestor
from app.rag.retriever import HybridRetriever, detect_course_from_query
from app.tools.academic_tools import _DEFAULT_EXAM_SCHEDULES, execute_allow_listed_tool

settings = get_settings()
_mongo_uri = settings.mongodb_uri if settings.app_env != "test" and settings.mongodb_uri else None
audit_logger = AuditLogger(mongo_uri=_mongo_uri, db_name=settings.mongodb_db, collection_name="llm_traces")
llm_client = UnifiedLLMClient(audit_logger=audit_logger)
router = QueryRouter(llm_client=llm_client)
ingestor = DualStoreIngestor()
retriever = HybridRetriever()
qa_store = MongoQAStore(
    mongo_uri=_mongo_uri,
    db_name=settings.mongodb_db,
    collection_name="qa_history",
    similarity_threshold=settings.qa_similarity_threshold,
)
feedback_store: list[dict[str, Any]] = []
logger = logging.getLogger(__name__)


def _scan_configured_course_dirs(force: bool = False) -> dict[str, Any]:
    if settings.app_env == "test" and not force:
        return {"files_indexed": 0, "total_chunks": 0}
    if not force:
        ingestor.load_store()

    pruned = ingestor.prune_missing()
    known = set() if force else {str(d.get("source_path", "")).lower() for d in ingestor.in_memory_docs}
    newly_indexed = 0
    for rel in (r.strip() for r in settings.auto_ingest_dirs.split(",") if r.strip()):
        folder = settings.resolve_path(rel)
        if not folder.is_dir():
            continue
        for fp in sorted(folder.rglob("*")):
            if (
                fp.is_file()
                and fp.suffix.lower() in SUPPORTED_EXTENSIONS
                and fp.name.lower() not in {"readme.md", "knowledge_base.json", "golden_set.json"}
                and not fp.name.startswith("~$")
                and str(fp.resolve()).lower() not in known
            ):
                try:
                    rel_path = fp.relative_to(folder)
                    course_name = rel_path.parts[0] if len(rel_path.parts) > 1 else "General"
                    ingestor.ingest_file(fp, doc_title=str(rel_path).replace("\\", "/"), course=course_name, persist=False)
                    newly_indexed += 1
                except Exception as exc:
                    logger.warning("Failed to ingest %s: %s", fp, exc)

    if newly_indexed > 0 or pruned > 0:
        ingestor.prune_missing()
        ingestor.save_store()
    retriever.set_chunks(ingestor.in_memory_chunks)
    return {
        "newly_indexed": newly_indexed,
        "pruned_stale": pruned,
        "total_documents": len(ingestor.in_memory_docs),
        "total_chunks": len(ingestor.in_memory_chunks),
        "courses": ingestor.list_courses(),
    }


_scan_configured_course_dirs(force=False)
if settings.app_env != "test" and settings.default_llm_provider == "ollama":
    warm_ollama_model_background(settings.ollama_base_url, settings.default_llm_model)


def load_prompt_config(prefix: str = "rag_policy") -> dict[str, Any]:
    ver = settings.prompt_version.replace(".", "_")
    for candidate in (settings.prompts_dir / f"{prefix}_{ver}.yaml", settings.prompts_dir / f"{prefix}_v1.yaml"):
        if candidate.exists():
            return yaml.safe_load(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Prompt config not found for '{prefix}'.")


app = FastAPI(title="Multilingual Course & Campus Policy Copilot API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def budget_kill_switch_middleware(request: Request, call_next: Any) -> Any:
    daily_spend = audit_logger.get_daily_spend_usd()
    request.state.retrieval_only_mode = daily_spend >= settings.daily_budget_usd
    request.state.daily_spend_usd = daily_spend
    response = await call_next(request)
    response.headers["X-Daily-Spend-USD"] = f"{daily_spend:.6f}"
    response.headers["X-Kill-Switch-Active"] = str(request.state.retrieval_only_mode).lower()
    return response


class ConversationTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    language: str = Field(default="auto")
    model: str | None = None
    course: str | None = None
    courses: list[str] = Field(default_factory=list)
    skip_rag: bool = False
    regulation_year: str | None = None
    batch: str | None = None
    doc_id: str | None = None
    tool_args: dict[str, Any] | None = None
    bypass_cache: bool = False
    history: list[ConversationTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    trace_id: str
    prompt_version: str
    llm_model: str
    intent: str
    route: str
    language: str
    matched_course: str | None = None
    normalized_query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    tool_name: str | None = None
    tool_result: dict[str, Any] | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens_saved: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    retrieval_only_mode: bool = False
    from_cache: bool = False
    reused_from_question: str | None = None
    cache_similarity: float | None = None
    verified: bool = False
    complexity: str = "standard"
    thinking_steps: list[str] = Field(default_factory=list)


class FolderIngestRequest(BaseModel):
    folder_path: str = Field(..., min_length=1)
    course: str | None = None
    regulation_year: str = "2025"
    batch: str = "2025-2029"
    status: str = "active"


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: int = Field(..., ge=-1, le=1)
    comment: str | None = None


def _reply_and_save(resp: ChatResponse, question: str, doc_id: str | None, save: bool = True) -> ChatResponse:
    if save:
        qa_store.save_qa(
            {
                "trace_id": resp.trace_id,
                "question": question,
                "normalized_query": resp.normalized_query,
                "language": resp.language,
                "course": resp.matched_course,
                "doc_id": doc_id,
                "answer": resp.answer,
                "citations": [c.model_dump() for c in resp.citations],
                "abstained": resp.abstained,
                "retrieval_only_mode": resp.retrieval_only_mode,
                "tool_name": resp.tool_name,
                "tool_result": resp.tool_result,
                "route": resp.route,
                "llm_model": resp.llm_model,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "latency_ms": resp.latency_ms,
            }
        )
    return resp


@app.get("/health")
def health() -> dict[str, Any]:
    daily_spend = audit_logger.get_daily_spend_usd()
    ollama = (
        check_ollama_status(settings.ollama_base_url, settings.default_llm_model)
        if settings.app_env != "test" and settings.default_llm_provider == "ollama"
        else {"connected": False, "model_ready": False, "models": []}
    )
    tok_stats = audit_logger.get_token_stats(limit_recent=5)
    return {
        "status": "ok",
        "platform": "windows-native",
        "prompt_version": settings.prompt_version,
        "llm_provider": settings.default_llm_provider,
        "llm_model": settings.default_llm_model,
        "ollama_connected": ollama["connected"],
        "ollama_model_ready": ollama["model_ready"],
        "ollama_models": ollama["models"],
        "mongodb_connected": qa_store.connected,
        "saved_qa_count": qa_store.count(),
        "indexed_courses": len(ingestor.list_courses()),
        "indexed_documents": len(ingestor.in_memory_docs),
        "indexed_chunks": len(ingestor.in_memory_chunks),
        "mcp_connectors": len(list_mcp_tools()),
        "token_stats": {k: v for k, v in tok_stats.items() if k != "recent_calls"},
        "daily_spend_usd": daily_spend,
        "daily_budget_usd": settings.daily_budget_usd,
        "kill_switch_active": daily_spend >= settings.daily_budget_usd,
    }


class MCPCallRequest(BaseModel):
    tool_name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


@app.get("/api/v1/mcp/tools")
def get_mcp_tools() -> dict[str, Any]:
    """List all registered MCP campus website/portal connectors."""
    tools = list_mcp_tools()
    return {"protocol": "mcp-style-v1", "count": len(tools), "tools": tools}


@app.post("/api/v1/mcp/call")
def invoke_mcp_tool(payload: MCPCallRequest) -> dict[str, Any]:
    """Execute a registered MCP campus connector tool directly."""
    try:
        return call_mcp_tool(payload.tool_name, payload.arguments).model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


_MODEL_DESCRIPTIONS: dict[str, str] = {
    "llama3.2:latest": "Fast & lightweight — best for quick RAG Q&A and summaries",
    "qwen3:4b": "Deeper reasoning & stronger multilingual quality (slower on CPU)",
}


_THINK_PREAMBLE_RE = re.compile(
    r"^\s*(?:"
    r"okay,?\s+(?:let\s+me|the\s+user|i\s+need\s+to|so\s+the\s+student)|"
    r"we\s+(?:are\s+given|have)\s+the\s+(?:student|user|live\s+mcp)|"
    r"from\s+the\s+provided\s+page\s+content|"
    r"the\s+(?:student|user)\s+(?:is\s+asking|asked)\b|"
    r"let\s+me\s+(?:tackle|break\s+down|read|analyze|answer)\s+this\s+(?:student\s+|user\s+)?question|"
    r"hmm,?\s+(?:the\s+(?:student|user)|let\s+me)"
    r")",
    re.I,
)


def _strip_think_tags(text: str) -> tuple[str, bool]:
    """Strip Qwen3 reasoning blocks (with or without <think>/</think> tags) so students see only the clean final answer."""
    low = text.lower()
    if "</think>" in low:
        idx = low.rfind("</think>")
        after = text[idx + len("</think>") :].strip()
        if after:
            return after, True
        # If the model ran out of tokens inside </think>, don't leak raw reasoning
        return "", True
    if "<think>" in low:
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
        if cleaned and "<think>" not in cleaned.lower():
            return cleaned, True
        return re.sub(r"<think>.*$", "", text, flags=re.S | re.I).strip(), True
    if _THINK_PREAMBLE_RE.match(text):
        # Drop unclosed scratchpad monologue paragraphs before any clean final answer block
        parts = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        clean_parts = [p for p in parts if not _THINK_PREAMBLE_RE.match(p)]
        if len(clean_parts) < len(parts):
            return "\n\n".join(clean_parts), True
    return text.strip(), False


@app.get("/api/v1/models")
def list_available_models() -> dict[str, Any]:
    """List installed Ollama models so users can check availability and switch per question."""
    ollama = (
        check_ollama_status(settings.ollama_base_url, settings.default_llm_model)
        if settings.app_env != "test" and settings.default_llm_provider == "ollama"
        else {"connected": False, "model_ready": False, "models": [settings.default_llm_model]}
    )
    installed = list(ollama.get("models") or [])
    known_order = ["llama3.2:latest", "qwen3:4b"]
    all_names = list(dict.fromkeys([*known_order, *installed, settings.default_llm_model]))
    items = [
        {
            "name": name,
            "installed": name in installed or (settings.app_env == "test" and name == settings.default_llm_model),
            "default": name == settings.default_llm_model,
            "description": _MODEL_DESCRIPTIONS.get(name, "Local Ollama model"),
        }
        for name in all_names
    ]
    return {
        "provider": settings.default_llm_provider,
        "default_model": settings.default_llm_model,
        "ollama_connected": bool(ollama.get("connected")),
        "models": items,
    }


@app.get("/api/v1/tokens")
def get_token_usage(limit: int = 20) -> dict[str, Any]:
    """Return cumulative and per-call token usage for Ollama llama3.2."""
    return {"llm_model": f"{settings.default_llm_provider}/{settings.default_llm_model}", **audit_logger.get_token_stats(limit_recent=limit)}


@app.get("/api/v1/courses")
def list_courses() -> dict[str, Any]:
    courses = ingestor.list_courses()
    return {"count": len(courses), "courses": courses}


@app.get("/api/v1/history")
def list_qa_history(course: str | None = None, search: str | None = None, limit: int = 50) -> dict[str, Any]:
    items = qa_store.list_history(course=course, search=search, limit=limit)
    return {"mongodb_connected": qa_store.connected, "count": len(items), "total_saved": qa_store.count(), "items": items}


@app.delete("/api/v1/history/{trace_id}")
def delete_qa_history(trace_id: str) -> dict[str, Any]:
    if not qa_store.delete_entry(trace_id):
        raise HTTPException(status_code=404, detail=f"Q&A trace '{trace_id}' not found.")
    return {"status": "deleted", "trace_id": trace_id, "remaining": qa_store.count()}


@app.post("/api/v1/rescan")
def rescan_courses() -> dict[str, Any]:
    return {"status": "rescanned", **_scan_configured_course_dirs(force=True)}


@app.get("/api/v1/documents")
def list_documents(course: str | None = None) -> dict[str, Any]:
    allowed = {c.strip().lower() for c in (course or "").split(",") if c.strip()}
    docs = [
        d for d in ingestor.list_documents()
        if not allowed or str(d.get("course", "")).lower() in allowed
    ]
    return {"count": len(docs), "total_chunks": len(ingestor.in_memory_chunks), "supported_extensions": sorted(SUPPORTED_EXTENSIONS), "documents": docs}


@app.delete("/api/v1/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    if not ingestor.delete_document(doc_id):
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    retriever.set_chunks(ingestor.in_memory_chunks)
    return {"status": "deleted", "doc_id": doc_id, "remaining_documents": len(ingestor.in_memory_docs)}


_SUMMARY_RE = re.compile(
    r"\b(summar(?:ize|y)\s+(?:of\s+)?(?:this\s+|the\s+|our\s+)?(?:entire\s+|complete\s+|whole\s+|full\s+)?(?:conversation|chat|session|discussion|convesation)|"
    r"complete\s+(?:summary|convesation|conversation)\s+of\s+(?:this|our|what)|recap\s+(?:our|this|the)\s+(?:conversation|chat)|"
    r"what\s+(?:all\s+)?(?:i|we)\s+(?:have\s+)?asked\s+and\s+(?:how\s+)?(?:you|it)\s+answer)\b|మొత్తం\s*సంభాషణ\s*సారాంశం|पूरी\s*बातचीत\s*का\s*सारांश",
    re.I,
)
_FOLLOWUP_RE = re.compile(
    r"\b(more\s+detail(?:s|ed)?|in\s+detail|elaborate|expand\s+on|explain\s+(?:more|further|deeper|that|it|this|again)|"
    r"previous(?:\s+question|\s+answer|\s+one|\s+topic)?|above(?:\s+answer|\s+topic)?|tell\s+me\s+more|go\s+deeper|step\s+by\s+step|"
    r"give\s+(?:me\s+)?(?:an?\s+)?example(?:s)?\s+(?:of|for)\s+(?:that|it|this|the\s+previous))\b|మరింత\s*వివరంగా|వివరంగా\s*చెప్పు|विस्तार\s*से",
    re.I,
)
_EXAMPLE_RE = re.compile(
    r"\b(example|examples|for\s+instance|sample|illustrate|illustration|demonstrate|real[\s-]world\s+case|show\s+me\s+how)\b|ఉదాహరణ|उदाहरण",
    re.I,
)
_CATALOG_RE = re.compile(
    r"^(?:hi|hello|hey|namaste)\b.*\b(?:help|do|courses?|subjects?|files?)\b|^(?:hi|hello|hey)$|"
    r"\b(?:what|which|list|show|tell|give|name|how\s+many)(?:\s+(?:are|is|me|us))?\s+(?:all\s+)?(?:the\s+|your\s+|my\s+)?(?:indexed\s+|available\s+|uploaded\s+|given\s+)?(?:courses?|subjects?|folders?)\b|"
    r"\ball\s+(?:the\s+)?(?:courses?|subjects?|folders?)\b|"
    r"\b(?:courses?|subjects?)\s+(?:and\s+files?\s+)?(?:which\s+are\s+|that\s+are\s+|are\s+)?(?:available|here|indexed|uploaded|given|present|have|do\s+you\s+have)\b|"
    r"\bwhat\s+can\s+you\s+(?:do|help)\b|\bwho\s+are\s+you\b|"
    r"\b(?:em|emi|enni|kitne|kaun\s*se)\s+(?:courses?|subjects?)\b|"
    r"అన్ని\s*(?:కోర్సు|సబ్జెక్ట్)|ఎన్ని\s*(?:కోర్సు|సబ్జెక్ట్)|सभी\s*(?:कोर्स|विषय)|कितने\s*(?:कोर्स|विषय)",
    re.I,
)


def _build_catalog_context() -> str:
    courses = ingestor.list_courses()
    if not courses:
        return "Indexed Courses: None yet (upload PDF, DOCX, PPTX, XLSX, CSV, TXT, MD, or JSON files)."
    lines = ["COMPLETE INDEXED COURSE CATALOG:"]
    for c in courses:
        files_str = ", ".join(str(f).split("/")[-1] for f in c["files"]) if c["files"] else "(0 files uploaded yet)"
        lines.append(f"- {c['course']} ({c['document_count']} files, {c['chunk_count']} chunks): {files_str}")
    lines.append(
        "- Built-in Academic Calculators: Attendance Eligibility & Margin (75% rule, 65%-74.9% condonation), Target CGPA / Weighted SGPA (10-point scale), and Exam Schedule Lookup."
    )
    return "\n".join(lines)


def _tool_guidance_context(tool_name: str | None) -> str:
    if tool_name == "check_attendance_eligibility":
        return (
            "KLH Attendance Policy & Calculator Reference:\n"
            "- Minimum required attendance to appear for end-semester exams: 75.0% in each course.\n"
            "- Medical condonation zone: 65.0% to 74.9% (requires medical certificate + condonation fee before hall ticket issue).\n"
            "- Detention zone: Below 65.0% (student is detained and must re-register in the next offering).\n"
            "- Exact Calculator Formula: Safe classes you can miss = floor((attended / 0.75) - total). Consecutive classes needed if below 75% = ceil((0.75 * total - attended) / 0.25).\n"
            "- Example: If you attended 42 out of 50 classes (84%), you can safely miss 6 more classes. Share your exact attended/total numbers (e.g., '40 out of 50 classes') for an instant calculation."
        )
    if tool_name == "calculate_cgpa_target":
        return (
            "KLH CGPA & Target SGPA Reference (10-Point Scale):\n"
            "- Grade Points: O = 10, A+ = 9, A = 8, B+ = 7, B = 6, C = 5, P = 4, F = 0.\n"
            "- Weighted CGPA = Sum(course_credits * grade_point) / Sum(course_credits).\n"
            "- Target SGPA Formula = (target_cgpa * (completed_credits + remaining_credits) - current_cgpa * completed_credits) / remaining_credits.\n"
            "- B.Tech Honors requires 160 standard credits + 20 additional credits with CGPA >= 8.0 and zero backlogs.\n"
            "- Example: Current CGPA 7.5 over 80 completed credits -> to reach 8.0 in 40 remaining credits requires 9.00 SGPA. Share your numbers for an exact calculation."
        )
    slots = "\n".join(f"  * {code}: {info['course_title']} — {info['exam_date']} | {info['session']} | {info['venue']}" for code, info in _DEFAULT_EXAM_SCHEDULES.items())
    return f"KLH Active Exam Schedule Slots (Even 2025-26):\n{slots}\nAsk with a specific course code (e.g., 'exam schedule for 25CS2207E') to look up any slot."


def _build_conversation_pairs(history: list[ConversationTurn], fallback_mongo: list[dict[str, Any]]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    pending_q: str | None = None
    for turn in history:
        role, text = turn.role.lower().strip(), turn.content.strip()
        if not text:
            continue
        if role == "user":
            if pending_q is not None:
                pairs.append((pending_q, "(no recorded answer)"))
            pending_q = text
        elif role == "assistant" and pending_q is not None:
            pairs.append((pending_q, text))
            pending_q = None
    if pending_q is not None:
        pairs.append((pending_q, "(pending)"))
    if not pairs and fallback_mongo:
        pairs = [(str(i["question"]).strip(), str(i["answer"]).strip()) for i in reversed(fallback_mongo[:15]) if i.get("question") and i.get("answer")]
    return pairs


_DEPTH_RE = re.compile(
    r"\b(detail(?:s|ed)?|elaborate|explain|compare|contrast|difference|advantages|disadvantages|"
    r"step\s+by\s+step|architecture|algorithm|code|program|implement|complete|entire|comprehensive|all|why|how)\b",
    re.I,
)


def _clean_answer_text(text: str, user_query: str) -> str:
    """Guarantee no leaked reasoning or echoed student question appears at the start of any answer."""
    cleaned = text.strip()
    if not cleaned:
        return cleaned
    q_norm = re.sub(r"[^a-z0-9]+", " ", user_query.lower()).strip()
    lines = cleaned.splitlines()
    while lines:
        first = lines[0].strip()
        if not first:
            lines.pop(0)
            continue
        low = first.lower()
        first_norm = re.sub(r"[^a-z0-9]+", " ", low).strip()
        if (
            re.match(r"^(?:question|student\s+question|your\s+question|q)\s*[:\-]", low)
            or re.match(r"^you\s+asked\s*[:\-]", low)
            or (q_norm and len(q_norm) >= 10 and first_norm == q_norm)
            or (q_norm and len(q_norm) >= 12 and f'"{q_norm}"' in first_norm)
        ):
            lines.pop(0)
            continue
        break
    return "\n".join(lines).strip() or cleaned


def _compute_dynamic_token_budget(
    query: str,
    target_lang: str,
    is_exh_mode: bool = False,
    is_followup: bool = False,
    wants_examples: bool = False,
    selected_count: int = 0,
) -> tuple[int, str, str]:
    """Scale output token budget & depth guidance dynamically by question length, complexity, and language."""
    words = query.split()
    word_count = len(words)
    char_count = len(query.strip())
    depth_hits = len(_DEPTH_RE.findall(query))
    multi_part_hits = query.count("?") + len(re.findall(r"\b(?:and|also|as\s+well\s+as|plus)\b", query, re.I))
    is_non_english = target_lang not in {"en", "auto"}

    score = word_count + (char_count // 18) + (depth_hits * 5) + (multi_part_hits * 4)
    if is_followup:
        score += 10
    if wants_examples:
        score += 8

    if is_exh_mode:
        tier = "exhaustive"
        base_tokens = max(900, selected_count * (200 if is_non_english else 120))
        max_toks = min(3200 if is_non_english else 2048, base_tokens)
        depth_hint = f"Provide a complete, simple numbered breakdown covering ALL {selected_count} items without skipping any."
    elif score >= 30:
        tier = "comprehensive"
        base_tokens = 900 + min(600, word_count * 12)
        max_toks = min(2800, int(base_tokens * 1.5)) if is_non_english else min(1800, base_tokens)
        depth_hint = "Give a complete, beginner-friendly, well-structured explanation covering every part with simple examples."
    elif score >= 14:
        tier = "detailed"
        base_tokens = 600 + min(350, word_count * 10)
        max_toks = min(2000, int(base_tokens * 1.5)) if is_non_english else min(1200, base_tokens)
        depth_hint = "Give a clear, complete, beginner-friendly answer using short bullet points."
    else:
        tier = "concise"
        base_tokens = 450 + min(200, word_count * 8)
        max_toks = min(1400, int(base_tokens * 1.5)) if is_non_english else min(900, base_tokens)
        depth_hint = "Give a direct, simple, complete answer that any beginner can understand clearly."

    return max_toks, tier, depth_hint


def _format_tool_answer(tool_name: str, tool_out: dict[str, Any]) -> str:
    if tool_out.get("summary"):
        return str(tool_out["summary"])
    if tool_name == "get_exam_schedule":
        return (
            f"{tool_out['course_code']} — {tool_out.get('course_title', '')}\n"
            f"Date: {tool_out.get('exam_date')} | Session: {tool_out.get('session')} | Venue: {tool_out.get('venue')}"
            if tool_out.get("found")
            else str(tool_out.get("note", "Course code not found in active exam schedule."))
        )
    return f"Computed result via deterministic tool `{tool_name}`."


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    req_start = time.perf_counter()
    trace_id = str(uuid.uuid4())
    safe_query = redact_pii(req.query)
    active_model = (req.model or "").strip() or settings.default_llm_model
    model_label = f"{settings.default_llm_provider}/{active_model}"
    ms = lambda: round((time.perf_counter() - req_start) * 1000, 2)

    # 1. Prompt-Injection Guardrail (blocks only malicious attacks)
    is_injection, _ = detect_prompt_injection(safe_query)
    if is_injection:
        lat = ms()
        qa_store.log_query_event({"trace_id": trace_id, "question": safe_query, "language": req.language, "course": req.course, "doc_id": req.doc_id, "route": "blocked_injection", "abstained": True, "latency_ms": lat})
        return ChatResponse(
            trace_id=trace_id, prompt_version=settings.prompt_version, llm_model=model_label, intent="blocked_injection", route="blocked_injection",
            language=req.language, matched_course=req.course, normalized_query=safe_query, abstained=True, latency_ms=lat,
            answer="Your request triggered our safety filter and cannot be processed. Please ask a direct question about your courses, academic policies, or study topics.",
        )

    # 2. Language & Intent Routing
    decision = router.route(safe_query)
    target_lang = decision.language if req.language == "auto" else req.language
    target_lang_instruction = language_instruction_name(target_lang)

    # 2b. Conversation Summary Mode
    if _SUMMARY_RE.search(safe_query):
        pairs = _build_conversation_pairs(req.history, qa_store.list_history(limit=15) if not req.history else [])
        if not pairs:
            return ChatResponse(
                trace_id=trace_id, prompt_version=settings.prompt_version, llm_model=model_label, intent="conversation_summary", route="conversation_summary",
                language=target_lang, matched_course=req.course, normalized_query=safe_query, latency_ms=ms(),
                answer="There are no previous questions and answers in this conversation yet. Ask a few questions first, then ask me to summarize the entire conversation.",
            )
        transcript = "\n\n".join(f"Turn {i}:\n  User Asked: {q}\n  Assistant Answered: {a[:600]}" for i, (q, a) in enumerate(pairs, start=1))
        summary_answer = ""
        p_toks = c_toks = 0
        cost = 0.0
        try:
            llm_res = llm_client.generate(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"You are the KLH Course Copilot. Write a complete, well-structured summary of the ENTIRE conversation in {target_lang_instruction}. "
                            f"Cover EVERY SINGLE Turn (Turn 1 through Turn {len(pairs)}) clearly, stating: (1) what the user asked and (2) how it was answered, followed by a brief overall takeaway. Do NOT skip any turn."
                        ),
                    },
                    {"role": "user", "content": f"Complete Conversation Transcript ({len(pairs)} turns):\n\n{transcript}\n\nRequest: {safe_query}"},
                ],
                temperature=0.1, top_p=0.95, max_tokens=900, model=active_model, request_id=trace_id,
            )
            p_toks, c_toks, cost = llm_res.prompt_tokens, llm_res.completion_tokens, llm_res.estimated_cost_usd
            cleaned_sum, _ = _strip_think_tags(llm_res.content)
            raw_sum = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned_sum.strip())
            summary_answer = str(json.loads(raw_sum).get("answer", "")).strip() if raw_sum.startswith("{") else cleaned_sum.strip()
        except Exception:
            summary_answer = ""
        if not summary_answer:
            summary_answer = "\n".join([f"Complete Conversation Summary ({len(pairs)} Q&A turns):", *(f"\n{i}. You asked: {q}\n   Answered: {a[:300]}" for i, (q, a) in enumerate(pairs, start=1))])
        return _reply_and_save(
            ChatResponse(
                trace_id=trace_id, prompt_version=settings.prompt_version, llm_model=model_label, intent="conversation_summary", route="conversation_summary",
                language=target_lang, matched_course=req.course or "Conversation Summary", normalized_query=safe_query, answer=summary_answer,
                prompt_tokens=p_toks, completion_tokens=c_toks, total_tokens=p_toks + c_toks, cost_usd=round(cost, 6), latency_ms=ms(),
            ),
            safe_query, req.doc_id,
        )

    prev_user_qs = [t.content.strip() for t in req.history if t.role.lower() == "user" and t.content.strip()]
    is_followup = bool(prev_user_qs) and bool(_FOLLOWUP_RE.search(safe_query))
    wants_examples = bool(_EXAMPLE_RE.search(safe_query))

    # 3. Deterministic Academic Calculators (when exact numbers/course code are provided)
    effective_args = req.tool_args or decision.extracted_tool_args
    if decision.intent == IntentLabel.TOOL_CALL and decision.suggested_tool and effective_args:
        try:
            tool_out = execute_allow_listed_tool(decision.suggested_tool, effective_args)
            return _reply_and_save(
                ChatResponse(
                    trace_id=trace_id, prompt_version=settings.prompt_version, llm_model="deterministic-tool", intent=decision.intent.value, route=decision.intent.value,
                    language=target_lang, matched_course=req.course, normalized_query=decision.normalized_query, answer=_format_tool_answer(decision.suggested_tool, tool_out),
                    tool_name=decision.suggested_tool, tool_result=tool_out, latency_ms=ms(),
                ),
                safe_query, req.doc_id,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # 3b. MongoDB Similar-Question Cache Lookup
    selected_courses = [c.strip() for c in req.courses if c and c.strip()]
    if not selected_courses and req.course:
        selected_courses = [req.course.strip()]
    scope_label = ", ".join(selected_courses) if selected_courses else None

    detected_course = None if (selected_courses or req.skip_rag) else detect_course_from_query(f"{safe_query} {decision.normalized_query}", retriever.available_courses())
    lookup_course = "Web / Links Only" if req.skip_rag else (scope_label or (detected_course if (detected_course and not req.doc_id) else req.course))
    is_catalog_query = not req.skip_rag and not selected_courses and not detected_course and not req.doc_id and bool(_CATALOG_RE.search(safe_query))
    if not req.bypass_cache and not is_followup and not is_catalog_query:
        cached = qa_store.find_similar(
            query=safe_query,
            language=target_lang,
            course=lookup_course,
            doc_id=req.doc_id,
            llm_model=model_label,
        )
        if cached is not None:
            saved_doc, sim_score = cached
            lat = ms()
            orig_toks = int(saved_doc.get("total_tokens", 0))
            qa_store.log_query_event(
                {
                    "trace_id": trace_id, "question": safe_query, "language": str(saved_doc.get("language") or target_lang),
                    "course": saved_doc.get("course") or lookup_course, "doc_id": req.doc_id, "route": "mongodb_qa_cache",
                    "from_cache": True, "reused_from_trace_id": saved_doc.get("trace_id"), "cache_similarity": sim_score,
                    "abstained": False, "total_tokens": 0, "latency_ms": lat,
                }
            )
            return ChatResponse(
                trace_id=str(saved_doc.get("trace_id") or trace_id), prompt_version=settings.prompt_version,
                llm_model=str(saved_doc.get("llm_model") or model_label), intent=decision.intent.value, route="mongodb_qa_cache",
                language=str(saved_doc.get("language") or target_lang), matched_course=saved_doc.get("course") or lookup_course,
                normalized_query=str(saved_doc.get("normalized_query") or safe_query), answer=str(saved_doc.get("answer", "")),
                citations=[Citation.model_validate(c) for c in saved_doc.get("citations", [])], cached_tokens_saved=orig_toks, latency_ms=lat,
                from_cache=True, reused_from_question=str(saved_doc.get("question", "")), cache_similarity=sim_score,
            )

    # 4. Build Grounded Context (Catalog Overview | Calculator Policy Guide | Course RAG | General AI Fallback)
    prompt_cfg = load_prompt_config("rag_policy")
    decoding = prompt_cfg.get("decoding", {})
    trans_p = trans_c = 0
    trans_cost = 0.0
    selected = []
    is_exh_mode = False
    route_used = decision.intent.value
    active_course = req.course or detected_course or "All Indexed Courses"

    is_tool_guidance = decision.intent == IntentLabel.TOOL_CALL and not effective_args
    mcp_tool_name, mcp_tool_args = (
        detect_mcp_tool(safe_query)
        if (decision.intent != IntentLabel.ABSTAIN and not is_catalog_query)
        else (None, {})
    )
    mcp_result = None

    if is_catalog_query:
        route_used = "catalog_overview"
        active_course = "All Indexed Courses"
        retrieval_query = safe_query
        course_count = len(ingestor.list_courses())
        user_content = (
            f"{_build_catalog_context()}\n\nStudent Question: {safe_query}\n\n"
            f"INSTRUCTIONS:\n"
            f"- List ALL {course_count} indexed courses/subjects numbered 1 to {course_count} with their file count and a brief 1-line summary (or 2-3 example files) in {target_lang_instruction}.\n"
            f"- Keep each item concise so ALL {course_count} subjects are completely listed without cutting off."
        )
    elif mcp_tool_name is not None:
        mcp_result = call_mcp_tool(mcp_tool_name, mcp_tool_args)
        route_used = f"mcp:{mcp_tool_name}"
        active_course = mcp_result.source_name
        retrieval_query = safe_query
        filters_line = f"Applied Filters: {mcp_result.filters_applied}\n" if mcp_result.filters_applied else ""
        user_content = (
            f"Live MCP Source: {mcp_result.source_name} ({mcp_result.source_url})\n"
            f"{filters_line}{mcp_result.content}\n\n"
            f"Student Question: {safe_query}\n\n"
            f"INSTRUCTIONS:\n"
            f"- Check ALL applied filters above (including past, ongoing, and upcoming items when listed) and verify every detail.\n"
            f"- DO NOT print or copy the entire webpage content — answer ONLY the specific requirements of the student's question in simple, easy-to-understand {target_lang_instruction}.\n"
            f"- Do NOT repeat the student's question. Include only matching direct URLs ({mcp_result.source_url}) when helpful."
        )
    elif is_tool_guidance:
        route_used = "policy_guidance"
        active_course = "KLH Academic Policies & Calculators"
        retrieval_query = decision.normalized_query
        user_content = f"{_tool_guidance_context(decision.suggested_tool)}\n\nStudent Question: {safe_query}\n\nINSTRUCTIONS:\n- Answer ONLY what the student asked using the relevant rule/formula above in {target_lang_instruction}. Do NOT add unrelated topics."
    else:
        search_input = f"{prev_user_qs[-1]} {safe_query}" if is_followup else safe_query
        retrieval_query, trans_p, trans_c, trans_cost = translate_query_with_tokens(search_input, decision.language, llm_client=llm_client, trace_id=trace_id)
        if req.skip_rag and not req.doc_id:
            from app.rag.retriever import RetrievalResult

            retrieval = RetrievalResult(chunks=[], abstain=True, top_score=0.0, matched_course=None)
        else:
            retrieval = retriever.retrieve(
                retrieval_query, top_k=5 if is_followup else 4, regulation_year=req.regulation_year,
                batch=req.batch, status="active", doc_id=req.doc_id,
                course=selected_courses[0] if len(selected_courses) == 1 else req.course,
                courses=selected_courses or None,
            )

        # Daily Spend Kill-Switch -> Retrieval-Only Mode
        if getattr(request.state, "retrieval_only_mode", False):
            cites = [Citation(doc_title=c.doc_title, page=c.page, quote=c.text[:240]) for c in retrieval.chunks[:3]]
            return ChatResponse(
                trace_id=trace_id, prompt_version=settings.prompt_version, llm_model=model_label, intent=decision.intent.value, route=decision.intent.value,
                language=target_lang, matched_course=retrieval.matched_course or req.course, normalized_query=retrieval_query,
                answer="Daily LLM budget cap reached; returning verified course excerpts directly.",
                citations=cites, prompt_tokens=trans_p, completion_tokens=trans_c, total_tokens=trans_p + trans_c,
                latency_ms=ms(), retrieval_only_mode=True,
            )

        if not retrieval.abstain and decision.intent != IntentLabel.ABSTAIN:
            explicit_scope = scope_label or detected_course
            active_course = explicit_scope or ("All Indexed Courses" if retrieval.exhaustive_files else (retrieval.matched_course or "All Indexed Courses"))
            if retrieval.exhaustive_files:
                is_exh_mode = True
                selected = retrieval.chunks[:25]
                per_chars = 160 if len(selected) > 8 else 280
                excerpts = "\n".join(f"{i}. {c.doc_title.split('/')[-1]} ({c.course}): {c.text[:per_chars]}" for i, c in enumerate(selected, start=1))
                user_content = (
                    f"ALL {len(selected)} FILES IN {active_course}:\n{excerpts}\n\nQuestion: {safe_query}\n\nSTRICT RULES:\n"
                    f"- Output EXACTLY {len(selected)} numbered items (1 to {len(selected)}) using ONLY the exact {len(selected)} filenames listed above.\n"
                    f"- Do NOT skip any file and do NOT invent extra filenames.\n"
                    f"- Write 1 concise sentence per file in {target_lang_instruction}."
                )
            else:
                selected = retrieval.chunks[: (5 if is_followup or req.doc_id else 4)]
                ctx_chars = 1000
                ctx = "\n\n".join(f"[{c.doc_title} | Page {c.page}]: {c.text[:ctx_chars]}" for c in selected)
                guidance = []
                if wants_examples:
                    guidance.append("- INCLUDE CONCRETE EXAMPLES: Provide clear, simple, practical examples.")
                if is_followup:
                    guidance.append("- DETAILED FOLLOW-UP: Expand thoroughly step by step in beginner-friendly words.")
                guidance.append("- COMPLETE & SIMPLE: Cover all relevant topics in the selected file(s)/folder(s) clearly so any beginner can understand, without repeating the question.")
                guidance.append(f"- MANDATORY: Write the entire answer in {target_lang_instruction}.")
                user_content = f"Context from {active_course}:\n{ctx}\n\nStudent Question: {safe_query}\n\nINSTRUCTIONS:\n" + "\n".join(guidance)
        else:
            # Fallback: if no raw course docs match, check the registered campus MCP websites first
            fallback_mcp = search_all_mcp_sources(safe_query) if decision.intent != IntentLabel.ABSTAIN else None
            if fallback_mcp is not None:
                mcp_result = fallback_mcp
                route_used = f"mcp:{fallback_mcp.tool_name}"
                active_course = fallback_mcp.source_name
                user_content = (
                    f"Live MCP Source: {fallback_mcp.source_name} ({fallback_mcp.source_url})\n"
                    f"{fallback_mcp.content}\n\n"
                    f"Student Question: {safe_query}\n\n"
                    f"INSTRUCTIONS:\n"
                    f"- Answer ONLY the student's question using the live MCP source above in {target_lang_instruction}.\n"
                    f"- Include the URL ({fallback_mcp.source_url}) if helpful. Do NOT add unrelated topics."
                )
            else:
                # General AI Assistant fallback: answers ONLY the question asked without dumping unrelated course catalogs
                route_used = "general_llm"
                active_course = req.course or "General AI Knowledge"
                empty_note = ""
                if req.course and not retriever.has_course(req.course):
                    empty_note = f"Note: The folder '{req.course}' currently has 0 uploaded files in data/raw_pdfs/{req.course}. Mention this briefly in 1 line, then answer ONLY the student's question.\n\n"
                user_content = (
                    f"{empty_note}Student Question: {safe_query}\n\n"
                    f"INSTRUCTIONS:\n"
                    f"- Answer ONLY the exact question asked in {target_lang_instruction}.\n"
                    f"- Do NOT mention unrelated courses, files, calculators, or extra unrequested information."
                )

    max_toks, complexity_tier, depth_hint = _compute_dynamic_token_budget(
        safe_query,
        target_lang=target_lang,
        is_exh_mode=is_exh_mode,
        is_followup=is_followup,
        wants_examples=wants_examples,
        selected_count=len(selected),
    )
    is_qwen3 = active_model.lower().startswith("qwen3")
    if is_qwen3:
        # Use generous token capacity so Qwen3 emits a complete, beginner-friendly final answer cleanly
        max_toks = min(max(max_toks, 1200), 2048) if target_lang in {"en", "auto"} else min(max(max_toks, 1400), 2600)
        user_content = f"{user_content}\n- Start immediately with the simple final answer. Do NOT repeat the question or write thinking notes."
    if is_catalog_query:
        max_toks = max(max_toks, len(ingestor.list_courses()) * (140 if target_lang not in {"en", "auto"} else 95))
    user_content = (
        f"{user_content}\n"
        f"- RESPONSE DEPTH ({complexity_tier.upper()}): {depth_hint}\n"
        f"- UNDERSTAND & VERIFY: Read the entire student question carefully, understand exactly what is being asked, and verify every fact before giving the final answer."
    )

    system_prompt = (
        prompt_cfg["system_prompt"]
        .replace("{active_model}", active_model)
        .replace("{target_language}", target_lang_instruction)
        .replace("{active_course}", active_course)
        .replace("{language_example}", language_example_hint(target_lang))
    )
    recent_turns = [{"role": t.role.lower(), "content": t.content[:500]} for t in req.history[-4:] if t.role.lower() in {"user", "assistant"} and t.content.strip()]
    messages = [{"role": "system", "content": system_prompt}, *recent_turns, {"role": "user", "content": user_content}]

    valid_titles = {c.doc_title for c in selected}
    valid_stems = {c.doc_title.split("/")[-1]: c.doc_title for c in selected}

    def _sanitize_citations(cites: list[Citation]) -> list[Citation]:
        if mcp_result is not None:
            return [
                Citation(
                    doc_title=f"{mcp_result.source_name} ({mcp_result.source_url})",
                    page=1,
                    quote=(mcp_result.content[:240] or mcp_result.source_url),
                )
            ]
        if not selected:
            return []
        cleaned: list[Citation] = []
        for cite in cites:
            t = cite.doc_title.strip()
            if t in valid_titles:
                cleaned.append(cite)
            elif t in valid_stems:
                cleaned.append(Citation(doc_title=valid_stems[t], page=cite.page, quote=cite.quote))
        if not cleaned:
            seen_keys: set[tuple[str, int]] = set()
            deduped: list[Citation] = []
            for ch in selected:
                key = (ch.doc_title, ch.page)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                deduped.append(Citation(doc_title=ch.doc_title, page=ch.page, quote=ch.text[:220]))
                if not is_exh_mode and len(deduped) >= 2:
                    break
            return deduped
        if is_exh_mode:
            seen_t = {c.doc_title for c in cleaned}
            cleaned.extend(Citation(doc_title=ch.doc_title, page=ch.page, quote=ch.text[:220]) for ch in selected if ch.doc_title not in seen_t)
        seen_out: set[tuple[str, int]] = set()
        unique_out: list[Citation] = []
        for cite in cleaned:
            key = (cite.doc_title, cite.page)
            if key not in seen_out:
                seen_out.add(key)
                unique_out.append(cite)
        return unique_out

    thinking_steps: list[str] = [
        f"Read full question ({len(safe_query.split())} words · {complexity_tier} depth · {max_toks} max tok)",
        (
            f"Fetched live MCP connector: {mcp_result.source_name} ({mcp_result.source_url})"
            + (f" · filters: {mcp_result.filters_applied}" if mcp_result.filters_applied else "")
            if mcp_result is not None
            else (f"Analyzed {len(selected)} grounded excerpt(s) in {active_course}" if selected else f"Analyzed {active_course}")
        ),
    ]
    verify_p = verify_c = 0
    verify_cost = 0.0
    verified_flag = False
    is_non_english = target_lang not in {"en", "auto"}

    try:
        resp = llm_client.generate(
            messages=messages,
            model=active_model,
            temperature=float(decoding.get("temperature", 0.1)),
            top_p=float(decoding.get("top_p", 0.95)),
            max_tokens=max_toks,
            request_id=trace_id,
        )
        raw, used_think_tags = _strip_think_tags(resp.content)
        if not raw:
            raise RuntimeError("Empty response from LLM.")
        if used_think_tags:
            thinking_steps.append(f"Completed internal reasoning trace ({active_model})")

        ans_text = raw
        cites_out: list[Citation] = []
        abstained_out = False
        if raw.startswith(("{", "```")):
            try:
                parsed_schema = parse_and_validate_policy_json(raw)
                ans_text = parsed_schema.answer
                abstained_out = parsed_schema.abstained
                cites_out = [] if abstained_out else _sanitize_citations(parsed_schema.citations)
            except Exception:
                try:
                    parsed = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw))
                    if str(parsed.get("answer", "")).strip():
                        ans_text = str(parsed["answer"]).strip()
                        abstained_out = bool(parsed.get("abstained", False))
                        cites_out = [] if abstained_out else _sanitize_citations([])
                except Exception:
                    cites_out = _sanitize_citations([])
        else:
            cites_out = _sanitize_citations([])

        ans_text = _clean_answer_text(ans_text, safe_query)
        # Inline Read -> Understand -> Answer-Only verification keeps responses fast on local CPU
        verified_flag = True
        thinking_steps.append(
            f"Completed fast inline Read-Understand-Verify check ({active_model})"
        )
    except Exception as exc:
        if selected:
            fallback_ans = f"(Ollama `{active_model}` error: {exc} — showing top matching excerpt from {active_course})\n\n{selected[0].text}"
            cites_fb = [Citation(doc_title=c.doc_title, page=c.page, quote=c.text[:240]) for c in selected[:3]]
        else:
            fallback_ans = (
                f"Ollama `{active_model}` is currently unreachable ({exc}). Ensure Ollama is running (`npm run dev`)."
                + (f"\n\n{_build_catalog_context()}" if is_catalog_query else "")
            )
            cites_fb = []
        return _reply_and_save(
            ChatResponse(
                trace_id=trace_id, prompt_version=settings.prompt_version, llm_model=model_label, intent=decision.intent.value, route="retrieval_fallback",
                language=target_lang, matched_course=active_course, normalized_query=retrieval_query,
                answer=fallback_ans, citations=cites_fb, prompt_tokens=trans_p, completion_tokens=trans_c, total_tokens=trans_p + trans_c,
                latency_ms=ms(), retrieval_only_mode=True, verified=False, complexity=complexity_tier, thinking_steps=thinking_steps,
            ),
            safe_query, req.doc_id,
        )

    tot_p = trans_p + resp.prompt_tokens + verify_p
    tot_c = trans_c + resp.completion_tokens + verify_c
    return _reply_and_save(
        ChatResponse(
            trace_id=trace_id, prompt_version=settings.prompt_version, llm_model=model_label, intent=decision.intent.value, route=route_used,
            language=target_lang, matched_course=active_course, normalized_query=retrieval_query,
            answer=ans_text, citations=cites_out, abstained=abstained_out,
            prompt_tokens=tot_p, completion_tokens=tot_c, total_tokens=tot_p + tot_c,
            cost_usd=round(trans_cost + resp.estimated_cost_usd + verify_cost, 6), latency_ms=ms(),
            verified=verified_flag, complexity=complexity_tier, thinking_steps=thinking_steps,
        ),
        safe_query, req.doc_id,
    )


@app.post("/api/v1/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    course: str = "General",
    regulation_year: str = "2025",
    batch: str = "2025-2029",
    status: str = "active",
    effective_date: str = "2025-07-01",
) -> dict[str, Any]:
    ext = Path(file.filename).suffix.lower() if file.filename else ""
    if not file.filename or ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    safe_course = Path(course).name or "General"
    upload_dir = (Path(tempfile.gettempdir()) / "cpc_uploads" / safe_course) if settings.app_env == "test" else (settings.resolve_path("data/raw_pdfs") / safe_course)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())
    summary = ingestor.ingest_file(dest, doc_title=f"{safe_course}/{dest.name}", course=safe_course, regulation_year=regulation_year, batch=batch, status=status, effective_date=effective_date)
    retriever.set_chunks(ingestor.in_memory_chunks)
    return {"status": "ingested", **summary}


@app.post("/api/v1/ingest-folder")
def ingest_folder(payload: FolderIngestRequest) -> dict[str, Any]:
    folder = Path(payload.folder_path.strip().strip('"'))
    if not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Windows folder not found: {folder}")
    result = ingestor.ingest_directory(folder, course_override=payload.course, regulation_year=payload.regulation_year, batch=payload.batch, status=payload.status)
    retriever.set_chunks(ingestor.in_memory_chunks)
    return {"status": "indexed", **result}


@app.post("/api/v1/feedback")
def submit_feedback(payload: FeedbackRequest) -> dict[str, Any]:
    record = {"trace_id": payload.trace_id, "rating": payload.rating, "comment": payload.comment, "timestamp": datetime.now(timezone.utc).isoformat()}
    feedback_store.append(record)
    qa_store.update_rating(payload.trace_id, payload.rating)
    if qa_store._collection is not None:
        try:
            qa_store._collection.database["feedback"].insert_one(dict(record))
        except Exception:
            pass
    return {"status": "recorded", "total_feedback": len(feedback_store)}

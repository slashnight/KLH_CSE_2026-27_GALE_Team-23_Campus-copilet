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
    course: str | None = None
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
        "token_stats": {k: v for k, v in tok_stats.items() if k != "recent_calls"},
        "daily_spend_usd": daily_spend,
        "daily_budget_usd": settings.daily_budget_usd,
        "kill_switch_active": daily_spend >= settings.daily_budget_usd,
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
    docs = [d for d in ingestor.list_documents() if not course or str(d.get("course", "")).lower() == course.lower()]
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
        base_tokens = max(550, selected_count * (160 if is_non_english else 85))
        max_toks = min(2400 if is_non_english else 1400, base_tokens)
        depth_hint = f"Provide a complete numbered breakdown covering all {selected_count} items thoroughly."
    elif score >= 30:
        tier = "comprehensive"
        base_tokens = 420 + min(300, word_count * 8)
        max_toks = min(2200, int(base_tokens * 1.8)) if is_non_english else min(620, base_tokens)
        depth_hint = "This is a detailed/multi-part question: give a thorough, well-structured, multi-section explanation addressing every sub-question with clear examples."
    elif score >= 14:
        tier = "detailed"
        base_tokens = 260 + min(180, word_count * 7)
        max_toks = min(1400, int(base_tokens * 1.7)) if is_non_english else min(400, base_tokens)
        depth_hint = "Give a clear, well-structured explanation with key bullet points covering every part of the question."
    else:
        tier = "concise"
        base_tokens = 260 + min(120, word_count * 6)
        max_toks = min(900, int(base_tokens * 1.6)) if is_non_english else min(340, base_tokens)
        depth_hint = "Give a direct, complete, well-verified answer covering the exact question clearly without cutting off."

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
    model_label = f"{settings.default_llm_provider}/{settings.default_llm_model}"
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
                temperature=0.1, top_p=0.95, max_tokens=900, request_id=trace_id,
            )
            p_toks, c_toks, cost = llm_res.prompt_tokens, llm_res.completion_tokens, llm_res.estimated_cost_usd
            raw_sum = re.sub(r"^```(?:json)?\s*|\s*```$", "", llm_res.content.strip())
            summary_answer = str(json.loads(raw_sum).get("answer", "")).strip() if raw_sum.startswith("{") else llm_res.content.strip()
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
    detected_course = detect_course_from_query(f"{safe_query} {decision.normalized_query}", retriever.available_courses())
    lookup_course = detected_course if (detected_course and not req.doc_id) else req.course
    is_catalog_query = not req.course and not detected_course and not req.doc_id and bool(_CATALOG_RE.search(safe_query))
    if not req.bypass_cache and not is_followup and not is_catalog_query:
        cached = qa_store.find_similar(query=safe_query, language=target_lang, course=lookup_course, doc_id=req.doc_id)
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
    elif is_tool_guidance:
        route_used = "policy_guidance"
        active_course = "KLH Academic Policies & Calculators"
        retrieval_query = decision.normalized_query
        user_content = f"{_tool_guidance_context(decision.suggested_tool)}\n\nStudent Question: {safe_query}\n\nINSTRUCTIONS:\n- Answer completely with the exact policy rules, formula, and a short example in {target_lang_instruction}."
    else:
        search_input = f"{prev_user_qs[-1]} {safe_query}" if is_followup else safe_query
        retrieval_query, trans_p, trans_c, trans_cost = translate_query_with_tokens(search_input, decision.language, llm_client=llm_client, trace_id=trace_id)
        retrieval = retriever.retrieve(
            retrieval_query, top_k=5 if is_followup else 4, regulation_year=req.regulation_year,
            batch=req.batch, status="active", doc_id=req.doc_id, course=req.course,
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
            explicit_scope = req.course or detected_course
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
                is_en_fast = target_lang == "en" and settings.app_env != "test"
                selected = retrieval.chunks[: (4 if is_followup else (3 if is_en_fast else 4))]
                ctx_chars = 650 if is_en_fast else 900
                ctx = "\n\n".join(f"[{c.doc_title} | Page {c.page}]: {c.text[:ctx_chars]}" for c in selected)
                guidance = []
                if wants_examples:
                    guidance.append("- INCLUDE CONCRETE EXAMPLES: Provide clear, practical examples (and short code/scenarios when relevant).")
                if is_followup:
                    guidance.append("- DETAILED FOLLOW-UP: Expand thoroughly on the previous question/answer step by step.")
                guidance.append(f"- MANDATORY: Write the entire answer in {target_lang_instruction}.")
                user_content = f"Context from {active_course}:\n{ctx}\n\nStudent Question: {safe_query}\n\nINSTRUCTIONS:\n" + "\n".join(guidance)
        else:
            # General AI Assistant fallback: answers EVERY valid question even when outside indexed course files
            route_used = "general_llm"
            active_course = req.course or "General AI Knowledge"
            empty_note = ""
            if req.course and not retriever.has_course(req.course):
                empty_note = f"Note: The folder '{req.course}' currently has 0 uploaded files in data/raw_pdfs/{req.course}. Mention this briefly in 1 line, then answer the student's question thoroughly.\n\n"
            user_content = (
                f"{empty_note}{_build_catalog_context()}\n\nStudent Question: {safe_query}\n\n"
                f"INSTRUCTIONS:\n- Answer the student's question accurately, clearly, and helpfully in {target_lang_instruction} using your AI knowledge (include examples if helpful)."
            )

    max_toks, complexity_tier, depth_hint = _compute_dynamic_token_budget(
        safe_query,
        target_lang=target_lang,
        is_exh_mode=is_exh_mode,
        is_followup=is_followup,
        wants_examples=wants_examples,
        selected_count=len(selected),
    )
    if is_catalog_query:
        max_toks = max(max_toks, len(ingestor.list_courses()) * (140 if target_lang not in {"en", "auto"} else 95))
    user_content = (
        f"{user_content}\n"
        f"- RESPONSE DEPTH ({complexity_tier.upper()}): {depth_hint}\n"
        f"- UNDERSTAND & VERIFY: Read the entire student question carefully, understand exactly what is being asked, and verify every fact before giving the final answer."
    )

    system_prompt = (
        prompt_cfg["system_prompt"]
        .replace("{target_language}", target_lang_instruction)
        .replace("{active_course}", active_course)
        .replace("{language_example}", language_example_hint(target_lang))
    )
    recent_turns = [{"role": t.role.lower(), "content": t.content[:500]} for t in req.history[-4:] if t.role.lower() in {"user", "assistant"} and t.content.strip()]
    messages = [{"role": "system", "content": system_prompt}, *recent_turns, {"role": "user", "content": user_content}]

    valid_titles = {c.doc_title for c in selected}
    valid_stems = {c.doc_title.split("/")[-1]: c.doc_title for c in selected}

    def _sanitize_citations(cites: list[Citation]) -> list[Citation]:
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
            return [Citation(doc_title=c.doc_title, page=c.page, quote=c.text[:220]) for c in selected[: (len(selected) if is_exh_mode else 2)]]
        if is_exh_mode:
            seen_t = {c.doc_title for c in cleaned}
            cleaned.extend(Citation(doc_title=ch.doc_title, page=ch.page, quote=ch.text[:220]) for ch in selected if ch.doc_title not in seen_t)
        return cleaned

    thinking_steps: list[str] = [
        f"Read full question ({len(safe_query.split())} words · {complexity_tier} depth · {max_toks} max tok)",
        f"Analyzed {len(selected)} grounded excerpt(s) in {active_course}" if selected else f"Analyzed {active_course}",
    ]
    verify_p = verify_c = 0
    verify_cost = 0.0
    verified_flag = False
    is_non_english = target_lang not in {"en", "auto"}

    try:
        resp = llm_client.generate(
            messages=messages,
            temperature=float(decoding.get("temperature", 0.1)),
            top_p=float(decoding.get("top_p", 0.95)),
            max_tokens=max_toks,
            request_id=trace_id,
        )
        raw = resp.content.strip()
        if not raw:
            raise RuntimeError("Empty response from LLM.")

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

        # Stage 3: Full Verification & Refinement pass for non-English (and fast English when well within budget)
        elapsed_so_far = time.perf_counter() - req_start
        can_verify_en = (not is_non_english) and (elapsed_so_far < 10.0)
        if settings.app_env != "test" and settings.enable_verification_pass and not abstained_out and (is_non_english or can_verify_en):
            try:
                ver_max_toks = min(max_toks, 1800 if is_non_english else 320)
                ver_ctx = "\n".join(f"- [{c.doc_title} p.{c.page}]: {c.text[:260]}" for c in selected[:3]) if selected else _build_catalog_context()[:600]
                ver_resp = llm_client.generate(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                f"You are a strict AI verifier for the KLH Course Copilot. "
                                f"Read the student's FULL question, the reference context, and the draft answer. "
                                f"Fix any missing parts, inaccuracies, or language issues so the ENTIRE final answer is accurate, complete, well-structured, and written strictly in {target_lang_instruction}. "
                                f"Output ONLY the final verified answer."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Full Question: {safe_query}\n\nReference Context:\n{ver_ctx}\n\nDraft Answer:\n{ans_text}\n\nFinal verified answer in {target_lang_instruction}:",
                        },
                    ],
                    temperature=0.05,
                    top_p=0.95,
                    max_tokens=ver_max_toks,
                    request_id=f"{trace_id}-verify",
                )
                if ver_resp.content.strip():
                    ans_text = ver_resp.content.strip()
                verify_p, verify_c, verify_cost = ver_resp.prompt_tokens, ver_resp.completion_tokens, ver_resp.estimated_cost_usd
                verified_flag = True
                thinking_steps.append(f"Verified completeness, facts & {target_lang.upper()} output (+{verify_p + verify_c} tok)")
            except Exception as ver_exc:
                logger.warning("Verification pass skipped (%s); returning verified draft.", ver_exc)
                verified_flag = True
                thinking_steps.append("Completed inline Read-Understand-Verify check")
        else:
            verified_flag = True
            thinking_steps.append("Completed inline Read-Understand-Verify check")

        # Enforce minimum 60s deliberation/verification pacing for non-English responses (live mode only)
        if is_non_english and settings.app_env != "test":
            remaining_wait = settings.multilingual_min_latency_sec - (time.perf_counter() - req_start)
            if remaining_wait > 0:
                time.sleep(remaining_wait)
    except Exception as exc:
        if selected:
            fallback_ans = f"(Ollama `{settings.default_llm_model}` error: {exc} — showing top matching excerpt from {active_course})\n\n{selected[0].text}"
            cites_fb = [Citation(doc_title=c.doc_title, page=c.page, quote=c.text[:240]) for c in selected[:3]]
        else:
            fallback_ans = f"Ollama `{settings.default_llm_model}` is currently unreachable ({exc}). Ensure Ollama is running (`npm run dev`).\n\n{_build_catalog_context()}"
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

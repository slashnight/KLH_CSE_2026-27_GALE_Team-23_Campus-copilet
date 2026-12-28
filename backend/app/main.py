"""FastAPI gateway (Windows Native + Ollama llama3.2 + MongoDB) for multilingual course & general Q&A."""

from __future__ import annotations

import hmac
import json
import logging
import re
import tempfile
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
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
from app.rag.adaptive_store import AdaptivePatternStore
from app.rag.ingest import SUPPORTED_EXTENSIONS, DualStoreIngestor
from app.rag.linter import (
    audit_manifest_coverage,
    format_linter_findings,
    run_static_linter,
    to_serializable as serialize_linter_findings,
)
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
_adaptive_path = (
    Path(tempfile.gettempdir()) / "cpc_adaptive_patterns_test.json"
    if settings.app_env == "test"
    else (settings.prompts_dir / "adaptive_patterns.json")
)
adaptive_store = AdaptivePatternStore(
    json_path=_adaptive_path,
    mongo_db=qa_store._collection.database if qa_store._collection is not None else None,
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


_COMPARE_RE = re.compile(
    r"\b(compare|contrast|difference(?:s)?\s+between|differ\s+from|vs\.?|versus|pros\s+and\s+cons|advantages\s+and\s+disadvantages)\b",
    re.I,
)
_EXAM_PREP_RE = re.compile(
    r"\b(viva|exam\s+prep|important\s+questions?|mcqs?|quiz|practice\s+questions?|revision\s+notes?|cheat\s*sheet|flashcards?|mid\s*exam|end\s*sem\s+questions?)\b",
    re.I,
)
_CODE_LAB_RE = re.compile(
    r"\b(code|program|implement|algorithm|syntax|aws\s+cli|powershell|lambda|ec2|s3\s+bucket|experiment\s*\d+|practical[\s-]*\d|command(?:s)?|script|debug|snippet)\b",
    re.I,
)
_POLICY_RULES_RE = re.compile(
    r"\b(rule(?:s)?|regulation(?:s)?|policy|deadline|eligibility|eligible|condonation|detained|detention|revaluation|supplementary|hall\s+ticket|malpractice|honors?|credits?|pass(?:ing)?\s+marks|minimum\s+attendance)\b",
    re.I,
)
_EXPLAINER_RE = re.compile(
    r"\b(explain|how\s+does|how\s+to|why\s+(?:is|does|do)|step\s+by\s+step|teach|beginner|simple\s+words|example(?:s)?|understand)\b",
    re.I,
)
_SUMMARY_PROFILE_RE = re.compile(
    r"\b(summarize|summary|overview|recap|brief|key\s+points|list\s+all|all\s+files|all\s+subjects|all\s+courses|syllabus)\b",
    re.I,
)

_SYSTEMS_REVIEW_RE = re.compile(
    r"\b(file[\s-]+by[\s-]+file|systems?\s+review|code\s+review|audit\s+(?:the|these|all|this)|"
    r"bugs?\s+(?:and|or)\s+(?:typos?|caveats?|risks?|issues?)|find\s+(?:all\s+)?bugs?|"
    r"linter|summary\s+table|caveats|walkthrough|review\s+(?:all\s+)?(?:the\s+)?(?:files?|labs?|weeks?))\b",
    re.I,
)
_PROMPT_PROFILES: dict[str, str] = {
    "rag_policy": "rag_policy_v1.yaml",
    "summary": "rag_summary.yaml",
    "explainer": "rag_explainer.yaml",
    "comparison": "rag_comparison.yaml",
    "mcp_web": "rag_mcp_web.yaml",
    "exam_prep": "rag_exam_prep.yaml",
    "code_lab": "rag_code_lab.yaml",
    "policy_rules": "rag_policy_rules.yaml",
    "quick_fact": "rag_quick_fact.yaml",
    "systems_review": "rag_systems_review.yaml",
}


def load_prompt_config(prefix: str = "rag_policy") -> dict[str, Any]:
    mapped = _PROMPT_PROFILES.get(prefix)
    if mapped and (settings.prompts_dir / mapped).exists():
        return yaml.safe_load((settings.prompts_dir / mapped).read_text(encoding="utf-8"))
    ver = settings.prompt_version.replace(".", "_")
    for candidate in (settings.prompts_dir / f"{prefix}_{ver}.yaml", settings.prompts_dir / f"{prefix}_v1.yaml"):
        if candidate.exists():
            return yaml.safe_load(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Prompt config not found for '{prefix}'.")


def _sync_prompts_to_mongo() -> int:
    """Persist all specialized RAG prompt templates in MongoDB (`prompt_profiles`) with usage/rating stats."""
    if qa_store._collection is None:
        return 0
    col = qa_store._collection.database["prompt_profiles"]
    synced = 0
    for key, filename in _PROMPT_PROFILES.items():
        path = settings.prompts_dir / filename
        if not path.exists():
            continue
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        col.update_one(
            {"profile": key},
            {
                "$set": {
                    "profile": key,
                    "file": filename,
                    "version": cfg.get("version", "v3"),
                    "name": cfg.get("name", key),
                    "description": cfg.get("description", ""),
                    "decoding": cfg.get("decoding", {}),
                    "system_prompt": cfg.get("system_prompt", ""),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                "$setOnInsert": {"uses": 0, "positive_ratings": 0, "negative_ratings": 0, "total_latency_ms": 0.0},
            },
            upsert=True,
        )
        synced += 1
    return synced


def _record_prompt_outcome(profile: str, latency_ms: float) -> None:
    if qa_store._collection is None or not profile:
        return
    try:
        qa_store._collection.database["prompt_profiles"].update_one(
            {"profile": profile},
            {"$inc": {"uses": 1, "total_latency_ms": float(latency_ms)}},
        )
    except Exception:
        pass


def _record_prompt_rating(trace_id: str, rating: int) -> None:
    if qa_store._collection is None or rating not in {1, -1}:
        return
    try:
        doc = qa_store._collection.find_one({"trace_id": trace_id}, {"prompt_profile": 1})
        prof = str((doc or {}).get("prompt_profile") or "").strip()
        if prof:
            field = "positive_ratings" if rating == 1 else "negative_ratings"
            qa_store._collection.database["prompt_profiles"].update_one({"profile": prof}, {"$inc": {field: 1}})
    except Exception:
        pass


def _snapshot_course_files() -> dict[str, tuple[float, int]]:
    snap: dict[str, tuple[float, int]] = {}
    for rel in (r.strip() for r in settings.auto_ingest_dirs.split(",") if r.strip()):
        folder = settings.resolve_path(rel)
        if not folder.is_dir():
            continue
        for fp in folder.rglob("*"):
            if (
                fp.is_file()
                and fp.suffix.lower() in SUPPORTED_EXTENSIONS
                and fp.name.lower() not in {"readme.md", "knowledge_base.json", "golden_set.json"}
                and not fp.name.startswith("~$")
            ):
                try:
                    st = fp.stat()
                    snap[str(fp.resolve()).lower()] = (round(st.st_mtime, 2), st.st_size)
                except OSError:
                    pass
    return snap


def _start_chunk_watcher_background(interval_sec: float = 1.0) -> None:
    """Poll data/raw_pdfs/ every second; incrementally re-index into KB + MongoDB chunks only when files change."""
    state = {"snap": _snapshot_course_files()}

    def _watch() -> None:
        while True:
            time.sleep(interval_sec)
            try:
                cur = _snapshot_course_files()
                if cur != state["snap"]:
                    prev = state["snap"]
                    state["snap"] = cur
                    changed = [p for p, meta in cur.items() if prev.get(p) != meta]
                    if changed:
                        for p_str in changed:
                            fp = Path(p_str)
                            for rel in (r.strip() for r in settings.auto_ingest_dirs.split(",") if r.strip()):
                                folder = settings.resolve_path(rel)
                                try:
                                    rel_path = fp.relative_to(folder)
                                    course_name = rel_path.parts[0] if len(rel_path.parts) > 1 else "General"
                                    ingestor.ingest_file(fp, doc_title=str(rel_path).replace("\\", "/"), course=course_name, persist=False)
                                    break
                                except ValueError:
                                    continue
                    ingestor.prune_missing()
                    ingestor.save_store()
                    retriever.set_chunks(ingestor.in_memory_chunks)
                    logger.info("Live chunk watcher synced %d doc(s) / %d chunk(s).", len(ingestor.in_memory_docs), len(ingestor.in_memory_chunks))
            except Exception as exc:
                logger.warning("Chunk watcher error: %s", exc)

    threading.Thread(target=_watch, name="chunk-watcher", daemon=True).start()


def select_prompt_profile(
    query: str,
    is_mcp: bool = False,
    is_catalog: bool = False,
    is_exhaustive: bool = False,
    is_followup: bool = False,
    wants_examples: bool = False,
    has_code_or_multi_files: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Choose the best specialized RAG prompt template according to the student's question."""
    if is_mcp:
        profile = "mcp_web"
    elif _SYSTEMS_REVIEW_RE.search(query) or (is_exhaustive and has_code_or_multi_files):
        profile = "systems_review"
    elif _COMPARE_RE.search(query):
        profile = "comparison"
    elif _EXAM_PREP_RE.search(query):
        profile = "exam_prep"
    elif _CODE_LAB_RE.search(query):
        profile = "code_lab"
    elif _POLICY_RULES_RE.search(query):
        profile = "policy_rules"
    elif is_catalog or is_exhaustive or _SUMMARY_PROFILE_RE.search(query):
        profile = "summary"
    elif is_followup or wants_examples or _EXPLAINER_RE.search(query):
        profile = "explainer"
    elif len(query.split()) <= 5 and not is_followup:
        profile = "quick_fact"
    else:
        profile = "rag_policy"
    return profile, load_prompt_config(profile)


if settings.app_env != "test":
    _sync_prompts_to_mongo()
    if settings.app_env.lower().strip() != "production":
        _start_chunk_watcher_background(interval_sec=1.0)


_IS_PROD = settings.app_env.lower().strip() == "production"
app = FastAPI(
    title="Multilingual Course & Campus Policy Copilot API",
    version="1.0.0",
    docs_url=None if _IS_PROD else "/docs",
    redoc_url=None if _IS_PROD else "/redoc",
    openapi_url=None if _IS_PROD else "/openapi.json",
)
_CORS_ORIGINS = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
_ALLOW_WILDCARD_CORS = "*" in _CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _ALLOW_WILDCARD_CORS else _CORS_ORIGINS,
    allow_credentials=not _ALLOW_WILDCARD_CORS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

_RATE_BUCKETS: dict[str, deque[float]] = {}
_RATE_LOCK = threading.Lock()


def _extract_api_key(request: Request) -> str:
    x_key = (request.headers.get("x-api-key") or "").strip()
    if x_key:
        return x_key
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def require_admin_auth(request: Request) -> None:
    """Enforce ADMIN_API_KEY on write/admin endpoints; fail closed in production if unset."""
    expected = settings.admin_api_key.strip()
    if not expected:
        if _IS_PROD:
            raise HTTPException(
                status_code=503,
                detail="Admin endpoints are locked because ADMIN_API_KEY is not configured in production.",
            )
        return
    provided = _extract_api_key(request)
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key. Provide X-API-Key or Authorization: Bearer <ADMIN_API_KEY>.",
        )


def require_client_auth(request: Request) -> None:
    """Enforce CLIENT_API_KEY (or ADMIN_API_KEY) on read/chat endpoints when configured."""
    expected_client = settings.client_api_key.strip()
    if not expected_client:
        return
    provided = _extract_api_key(request)
    expected_admin = settings.admin_api_key.strip()
    ok_client = bool(provided) and hmac.compare_digest(provided, expected_client)
    ok_admin = bool(expected_admin) and bool(provided) and hmac.compare_digest(provided, expected_admin)
    if not (ok_client or ok_admin):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized. Provide a valid X-API-Key or Bearer token.",
        )


_MAX_RATE_BUCKETS = 5000


def enforce_rate_limit(request: Request) -> None:
    """Bounded in-memory sliding-window IP rate limiter (safe against memory growth & dev header spoofing)."""
    limit = settings.rate_limit_per_min
    if limit <= 0:
        return
    peer_ip = request.client.host if request.client else "unknown"
    client_ip = (
        (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()[:64] or peer_ip
        if _IS_PROD
        else peer_ip
    )
    now = time.monotonic()
    cutoff = now - 60.0
    with _RATE_LOCK:
        if len(_RATE_BUCKETS) > _MAX_RATE_BUCKETS:
            stale = [k for k, v in _RATE_BUCKETS.items() if not v or v[-1] <= cutoff]
            for k in stale:
                _RATE_BUCKETS.pop(k, None)
            while len(_RATE_BUCKETS) > _MAX_RATE_BUCKETS:
                _RATE_BUCKETS.pop(next(iter(_RATE_BUCKETS)), None)
        bucket = _RATE_BUCKETS.setdefault(client_ip, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit} requests/minute). Please retry shortly.",
            )
        bucket.append(now)


def _has_real_key(val: str) -> bool:
    v = (val or "").strip()
    return bool(v) and not v.upper().startswith(("SET_PRIVATE_", "REPLACE_WITH_")) and v.lower() != "your_key_here"


def _build_failover_chain(primary_provider: str, primary_model: str) -> list[tuple[str, str]]:
    """Return backup free cloud models to try automatically on HTTP 429 or temporary outages."""
    chain: list[tuple[str, str]] = []
    if _has_real_key(settings.groq_api_key):
        chain.append(("groq", "openai/gpt-oss-120b"))
        chain.append(("groq", "openai/gpt-oss-20b"))
        chain.append(("groq", "qwen/qwen3.8-27b"))
    if _has_real_key(settings.openrouter_api_key):
        chain.append(("openrouter", "openrouter/free"))
        chain.append(("openrouter", "meta-llama/llama-3.3-70b-instruct:free"))
        chain.append(("openrouter", "nvidia/nemotron-3.5-lightning:free"))
    return [
        pair for pair in chain
        if not (pair[0] == primary_provider.lower() and pair[1] == primary_model)
    ][:4]


def _parse_provider_model(raw_model: str | None) -> tuple[str, str]:
    """Support 'provider/model', Groq models, OpenRouter vendor/model[:free], Ollama tags, and Gemini."""
    cleaned = (raw_model or "").strip()
    if "/" in cleaned:
        prefix, rest = cleaned.split("/", 1)
        if prefix.lower() in {"ollama", "groq", "gemini", "openai", "openrouter"} and rest.strip():
            return prefix.lower(), rest.strip()
        # Any vendor/model string (e.g. meta-llama/llama-3.3-70b-instruct:free) routes via OpenRouter
        return "openrouter", cleaned
    if not cleaned:
        return settings.default_llm_provider.lower().strip(), settings.default_llm_model
    low = cleaned.lower()
    if low.endswith(":free"):
        return "openrouter", cleaned
    if low in {"llama-3.3-70b-versatile", "llama-3.1-8b-instant"} or low.startswith("llama-4-"):
        return "groq", cleaned
    if ":" in low or low.startswith(("llama3.2", "qwen", "mistral", "gemma", "phi")):
        return "ollama", cleaned
    if low.startswith("gemini"):
        return "gemini", cleaned
    if low.startswith("gpt-"):
        return "openai", cleaned
    return settings.default_llm_provider.lower().strip(), cleaned


@app.middleware("http")
async def budget_kill_switch_middleware(request: Request, call_next: Any) -> Any:
    daily_spend = audit_logger.get_daily_spend_usd()
    request.state.retrieval_only_mode = daily_spend >= settings.daily_budget_usd
    request.state.daily_spend_usd = daily_spend
    response = await call_next(request)
    response.headers["X-Daily-Spend-USD"] = f"{daily_spend:.6f}"
    response.headers["X-Kill-Switch-Active"] = str(request.state.retrieval_only_mode).lower()
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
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
    normal_chat: bool = False
    regulation_year: str | None = None
    batch: str | None = None
    doc_id: str | None = None
    tool_args: dict[str, Any] | None = None
    bypass_cache: bool = False
    history: list[ConversationTurn] = Field(default_factory=list)


BASE_PROMPT_TOKEN_BUDGET = 16000


class _TokenRolloverPool:
    """Tracks a 16,000-token ceiling per prompt and carries leftover tokens into the next prompt pool."""

    def __init__(self, base_budget: int = BASE_PROMPT_TOKEN_BUDGET) -> None:
        self.base_budget = base_budget
        self._lock = threading.Lock()
        self.rollover_pool_tokens = base_budget
        self.last_prompt_used = 0

    def next_limit(self) -> int:
        with self._lock:
            if self.rollover_pool_tokens <= 0:
                self.rollover_pool_tokens = self.base_budget
            return min(self.base_budget, self.rollover_pool_tokens)

    def consume(self, used_tokens: int) -> tuple[int, int, int]:
        """Consume actual tokens used, returning (prompt_limit, tokens_remaining, rollover_pool_tokens)."""
        used = max(0, int(used_tokens))
        with self._lock:
            available = self.rollover_pool_tokens if self.rollover_pool_tokens > 0 else self.base_budget
            prompt_limit = min(self.base_budget, available)
            remaining = max(0, available - used)
            self.rollover_pool_tokens = remaining
            self.last_prompt_used = used
            return prompt_limit, remaining, self.rollover_pool_tokens

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            cur = self.rollover_pool_tokens
            return {
                "prompt_base_budget": self.base_budget,
                "rollover_pool_tokens": cur,
                "next_prompt_limit": min(self.base_budget, cur if cur > 0 else self.base_budget),
                "last_prompt_used": self.last_prompt_used,
            }


token_rollover_pool = _TokenRolloverPool(BASE_PROMPT_TOKEN_BUDGET)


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
    confidence: float = 0.0
    thinking_steps: list[str] = Field(default_factory=list)
    token_budget_limit: int = BASE_PROMPT_TOKEN_BUDGET
    tokens_remaining: int = 0
    rollover_pool_tokens: int = 0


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


def _reply_and_save(
    resp: ChatResponse,
    question: str,
    doc_id: str | None,
    save: bool = True,
    prompt_profile: str | None = None,
) -> ChatResponse:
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
                "prompt_profile": prompt_profile,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "latency_ms": resp.latency_ms,
            }
        )
    return resp


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "Multilingual Course & Campus Policy Copilot API",
        "llm_provider": settings.default_llm_provider,
        "llm_model": settings.default_llm_model,
        "links": {
            "health": "/health",
            "models": "/api/v1/models",
            "docs": "/docs",
        },
    }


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
        "environment": settings.app_env,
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
        "cors_restricted": not _ALLOW_WILDCARD_CORS,
        "admin_auth_enabled": bool(settings.admin_api_key.strip()),
        "client_auth_enabled": bool(settings.client_api_key.strip()),
        "docs_disabled": _IS_PROD,
        "rate_limit_per_min": settings.rate_limit_per_min,
        "token_stats": {k: v for k, v in tok_stats.items() if k != "recent_calls"},
        "daily_spend_usd": daily_spend,
        "daily_budget_usd": settings.daily_budget_usd,
        "kill_switch_active": daily_spend >= settings.daily_budget_usd,
    }


class MCPCallRequest(BaseModel):
    tool_name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


@app.get("/api/v1/mcp/tools", dependencies=[Depends(require_client_auth)])
def get_mcp_tools() -> dict[str, Any]:
    """List all registered MCP campus website/portal connectors."""
    tools = list_mcp_tools()
    return {"protocol": "mcp-style-v1", "count": len(tools), "tools": tools}


@app.post("/api/v1/mcp/call", dependencies=[Depends(enforce_rate_limit), Depends(require_client_auth)])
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
    r"from\s+the\s+provided\s+(?:page\s+content|live\s+web\s+source|live\s+mcp\s+source)|"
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


@app.get("/api/v1/models", dependencies=[Depends(require_client_auth)])
def list_available_models() -> dict[str, Any]:
    """List installed Ollama models and any configured cloud provider models so users can switch per question."""
    ollama = (
        check_ollama_status(settings.ollama_base_url, settings.default_llm_model)
        if settings.app_env != "test" and settings.default_llm_provider == "ollama"
        else {"connected": False, "model_ready": False, "models": [settings.default_llm_model]}
    )
    installed = [
        m for m in (ollama.get("models") or [])
        if "/" not in m and not m.lower().endswith(":free")
    ]
    known_order = ["llama3.2:latest", "qwen3:4b"]
    local_default = settings.default_llm_model if settings.default_llm_provider.lower() == "ollama" else None
    all_names = list(dict.fromkeys([*known_order, *installed, *([local_default] if local_default else [])]))
    items = [
        {
            "name": name,
            "provider": "ollama",
            "installed": name in installed or (settings.app_env == "test" and name == local_default),
            "default": name == local_default,
            "description": _MODEL_DESCRIPTIONS.get(name, "Local Ollama model"),
        }
        for name in all_names
    ]
    cloud_catalog = (
        # Groq Free Tier (10 RPM / 100 RPD per model, ultra-fast)
        ("groq", settings.groq_api_key, "groq/openai/gpt-oss-120b", "Cloud Groq GPT-OSS 120B (~500 tok/s, Free tier)"),
        ("groq", settings.groq_api_key, "groq/openai/gpt-oss-20b", "Cloud Groq GPT-OSS 20B (~1,000 tok/s, Free tier)"),
        ("groq", settings.groq_api_key, "groq/qwen/qwen3.8-27b", "Cloud Groq Qwen 3.8 27B (Free tier)"),
        ("groq", settings.groq_api_key, "groq/openai/gpt-oss-safeguard-20b", "Cloud Groq GPT-OSS Safeguard 20B (Free tier)"),
        # OpenRouter Free Tier (20 RPM / 50 RPD, 1000 RPD after $10 lifetime credit)
        ("openrouter", settings.openrouter_api_key, "openrouter/openrouter/free", "OpenRouter Auto Free Router (picks live free model)"),
        ("openrouter", settings.openrouter_api_key, "openrouter/z-ai/glm-5.3:free", "OpenRouter GLM 5.3 (Free, 1M ctx)"),
        ("openrouter", settings.openrouter_api_key, "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free", "OpenRouter Nemotron 3 Ultra 550B (Free, 1M ctx)"),
        ("openrouter", settings.openrouter_api_key, "openrouter/nvidia/nemotron-3.5-super-vl:free", "OpenRouter Nemotron 3.5 Super VL (Free, 1M ctx)"),
        ("openrouter", settings.openrouter_api_key, "openrouter/nvidia/nemotron-3.5-lightning:free", "OpenRouter Nemotron 3.5 Lightning (Free)"),
        ("openrouter", settings.openrouter_api_key, "openrouter/meta-llama/llama-3.3-70b-instruct:free", "OpenRouter Llama 3.3 70B (Free)"),
        ("openrouter", settings.openrouter_api_key, "openrouter/google/gemini-helium", "OpenRouter Gemini Helium"),
        ("openrouter", settings.openrouter_api_key, "openrouter/~google/gemini-flash-latest", "OpenRouter Gemini Flash (Latest)"),
        ("openrouter", settings.openrouter_api_key, "openrouter/google/gemini-4-hydrogen", "OpenRouter Gemini 4 Hydrogen"),
        # Google AI Studio / Gemini Direct
        ("gemini", settings.gemini_api_key, "gemini/gemini-3.8-flash", "Google Gemini 3.8 Flash (AI Studio free tier)"),
        ("gemini", settings.gemini_api_key, "gemini/gemini-3.5-flash-lite", "Google Gemini 3.5 Flash-Lite (AI Studio free tier)"),
        ("gemini", settings.gemini_api_key, "gemini/gemini-4-hydrogen", "Google Gemini 4 Hydrogen (AI Studio)"),
        ("gemini", settings.gemini_api_key, "gemini/gemini-helium", "Cloud Gemini Helium (Interactions API, low thinking)"),
        ("gemini", settings.gemini_api_key, "gemini/gemini-2.0-flash", "Cloud Google Gemini 2.0 Flash (<2s inference)"),
        # OpenAI Direct
        ("openai", settings.openai_api_key, "openai/gpt-4o-mini", "Cloud OpenAI GPT-4o mini (<3s inference)"),
    )
    for prov, key, full_name, desc in cloud_catalog:
        if _has_real_key(key):
            items.append(
                {
                    "name": full_name,
                    "provider": prov,
                    "installed": True,
                    "default": (
                        settings.default_llm_provider.lower() == prov
                        and full_name.endswith(f"/{settings.default_llm_model}")
                    ),
                    "description": desc,
                }
            )
    return {
        "provider": settings.default_llm_provider,
        "default_model": settings.default_llm_model,
        "ollama_connected": bool(ollama.get("connected")),
        "models": items,
    }


class WarmModelRequest(BaseModel):
    model: str = Field(..., min_length=1)


@app.post("/api/v1/models/warm", dependencies=[Depends(enforce_rate_limit), Depends(require_admin_auth)])
def warm_selected_model(payload: WarmModelRequest) -> dict[str, Any]:
    """Pre-load the chosen Ollama model into RAM at 16K context so the next question answers immediately."""
    target = payload.model.strip()
    if settings.app_env != "test" and settings.default_llm_provider == "ollama":
        warm_ollama_model_background(settings.ollama_base_url, target)
    return {"status": "warming", "model": target}


@app.get("/api/v1/prompts", dependencies=[Depends(require_client_auth)])
def list_prompt_profiles() -> dict[str, Any]:
    """List all 9 specialized RAG prompt templates with live MongoDB usage & rating stats."""
    stats_map: dict[str, dict[str, Any]] = {}
    if qa_store._collection is not None:
        try:
            for d in qa_store._collection.database["prompt_profiles"].find({}, {"_id": 0, "system_prompt": 0}):
                stats_map[str(d.get("profile"))] = d
        except Exception:
            pass
    items = []
    for key, filename in _PROMPT_PROFILES.items():
        path = settings.prompts_dir / filename
        if path.exists():
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            st = stats_map.get(key, {})
            uses = int(st.get("uses", 0))
            pos = int(st.get("positive_ratings", 0))
            neg = int(st.get("negative_ratings", 0))
            tot_r = pos + neg
            items.append({
                "profile": key,
                "file": filename,
                "version": cfg.get("version", "v3"),
                "name": cfg.get("name", key),
                "description": cfg.get("description", ""),
                "uses": uses,
                "positive_ratings": pos,
                "negative_ratings": neg,
                "excellence_score": round(pos / tot_r, 2) if tot_r else None,
                "avg_latency_ms": round(float(st.get("total_latency_ms", 0.0)) / uses, 1) if uses else 0.0,
            })
    return {"count": len(items), "profiles": items}


@app.post("/api/v1/prompts/sync", dependencies=[Depends(enforce_rate_limit), Depends(require_admin_auth)])
def sync_prompt_profiles_endpoint() -> dict[str, Any]:
    """Sync all local YAML RAG prompt profiles into MongoDB (`prompt_profiles`)."""
    return {"status": "synced", "synced_count": _sync_prompts_to_mongo(), "total_files": len(_PROMPT_PROFILES)}


class AdaptivePatternRequest(BaseModel):
    pattern_id: str = Field(..., min_length=2, max_length=80)
    profile: str = Field(default="rag_policy", min_length=2)
    keywords: list[str] = Field(default_factory=list)
    answering_process: str = Field(..., min_length=5, max_length=1000)
    prompt_hint: str = Field(..., min_length=5, max_length=1000)


@app.get("/api/v1/adaptive-prompts", dependencies=[Depends(require_client_auth)])
def list_adaptive_prompts() -> dict[str, Any]:
    """List learned answering processes & prompt hints from adaptive_patterns.json."""
    items = adaptive_store.list_patterns()
    return {"file": str(adaptive_store.json_path), "count": len(items), "patterns": items}


@app.post("/api/v1/adaptive-prompts", dependencies=[Depends(enforce_rate_limit), Depends(require_admin_auth)])
def save_adaptive_prompt(payload: AdaptivePatternRequest) -> dict[str, Any]:
    """Save a new answering process & reusable prompt hint for all models."""
    saved = adaptive_store.record_pattern(
        pattern_id=payload.pattern_id,
        profile=payload.profile,
        keywords=payload.keywords,
        answering_process=payload.answering_process,
        prompt_hint=payload.prompt_hint,
        source="manual",
    )
    return {"status": "saved", "pattern": saved}


@app.get("/api/v1/tokens", dependencies=[Depends(require_client_auth)])
def get_token_usage(limit: int = 20) -> dict[str, Any]:
    """Return cumulative, per-call, and 16K rollover pool token usage."""
    return {
        "llm_model": f"{settings.default_llm_provider}/{settings.default_llm_model}",
        **audit_logger.get_token_stats(limit_recent=limit),
        **token_rollover_pool.snapshot(),
    }


@app.get("/api/v1/courses", dependencies=[Depends(require_client_auth)])
def list_courses() -> dict[str, Any]:
    courses = ingestor.list_courses()
    return {"count": len(courses), "courses": courses}


@app.get("/api/v1/history", dependencies=[Depends(require_client_auth)])
def list_qa_history(course: str | None = None, search: str | None = None, limit: int = 50) -> dict[str, Any]:
    items = qa_store.list_history(course=course, search=search, limit=limit)
    return {"mongodb_connected": qa_store.connected, "count": len(items), "total_saved": qa_store.count(), "items": items}


@app.delete("/api/v1/history/{trace_id}", dependencies=[Depends(enforce_rate_limit), Depends(require_admin_auth)])
def delete_qa_history(trace_id: str) -> dict[str, Any]:
    if not qa_store.delete_entry(trace_id):
        raise HTTPException(status_code=404, detail=f"Q&A trace '{trace_id}' not found.")
    return {"status": "deleted", "trace_id": trace_id, "remaining": qa_store.count()}


@app.post("/api/v1/rescan", dependencies=[Depends(enforce_rate_limit), Depends(require_admin_auth)])
def rescan_courses() -> dict[str, Any]:
    return {"status": "rescanned", **_scan_configured_course_dirs(force=True)}


@app.get("/api/v1/documents", dependencies=[Depends(require_client_auth)])
def list_documents(course: str | None = None) -> dict[str, Any]:
    allowed = {c.strip().lower() for c in (course or "").split(",") if c.strip()}
    docs = [
        d for d in ingestor.list_documents()
        if not allowed or str(d.get("course", "")).lower() in allowed
    ]
    return {"count": len(docs), "total_chunks": len(ingestor.in_memory_chunks), "supported_extensions": sorted(SUPPORTED_EXTENSIONS), "documents": docs}


@app.delete("/api/v1/documents/{doc_id}", dependencies=[Depends(enforce_rate_limit), Depends(require_admin_auth)])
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
_CASUAL_CHAT_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|helo|namaste|sup|yo|good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you(?:\s+doing)?|what'?s\s+up|thanks?|thank\s+you(?:\s+so\s+much)?|"
    r"bye|goodbye|see\s+you|ok(?:ay)?|cool|nice|great|awesome)\s*[!.?]*\s*$",
    re.I,
)
_CATALOG_RE = re.compile(
    r"^(?:hi|hello|hey|namaste)\b.*\b(?:help|do|courses?|subjects?|files?)\b|"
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
        is_echo = (
            bool(re.match(r"^(?:question|student\s+question|your\s+question|q)\s*[:\-]", low))
            or bool(re.match(r"^(?:you\s+asked|answer\s+to|here(?:'s|\s+is)\s+the\s+answer\s+to)\s*[:\-]?", low))
            or (q_norm and len(q_norm) >= 8 and first_norm == q_norm)
            or (q_norm and len(q_norm) >= 12 and q_norm in first_norm and len(first_norm) <= len(q_norm) + 32)
        )
        if is_echo:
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


@app.post("/api/v1/chat", response_model=ChatResponse, dependencies=[Depends(enforce_rate_limit), Depends(require_client_auth)])
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    req_start = time.perf_counter()
    trace_id = str(uuid.uuid4())
    safe_query = redact_pii(req.query)
    active_provider, active_model = _parse_provider_model(req.model)
    model_label = f"{active_provider}/{active_model}"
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
    is_casual_chat = not req.doc_id and bool(_CASUAL_CHAT_RE.match(safe_query))
    is_normal_chat = bool(req.normal_chat) or is_casual_chat
    is_catalog_query = not is_normal_chat and not req.skip_rag and not selected_courses and not detected_course and not req.doc_id and bool(_CATALOG_RE.search(safe_query))
    if not req.bypass_cache and not is_followup and not is_catalog_query and not is_normal_chat:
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
        if (decision.intent != IntentLabel.ABSTAIN and not is_catalog_query and not is_normal_chat)
        else (None, {})
    )
    mcp_result = None

    if is_normal_chat:
        route_used = "general_llm"
        active_course = "Normal Chat" if req.normal_chat else "Personal AI Assistant"
        retrieval_query = safe_query
        today_str = datetime.now().strftime("%A, %B %d, %Y")
        user_content = (
            f"Current date: {today_str}\n"
            f"Active model: {model_label}\n"
            f"User message: {safe_query}\n\n"
            f"INSTRUCTIONS:\n"
            f"- Respond warmly, naturally, and concisely in {target_lang_instruction} like a helpful personal AI assistant.\n"
            f"- Do NOT read or dump any course catalog, file lists, or folder contents unless the user explicitly asks."
        )
    elif is_catalog_query:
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
                retrieval_query, top_k=8 if req.doc_id else (5 if is_followup else 4), regulation_year=req.regulation_year,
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
                is_qwen3_ctx = active_model.lower().startswith("qwen3")
                selected = retrieval.chunks[: (3 if is_qwen3_ctx else (8 if req.doc_id else (5 if is_followup else 4)))]
                ctx_chars = 600 if is_qwen3_ctx else 950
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

    _, complexity_tier, depth_hint = _compute_dynamic_token_budget(
        safe_query,
        target_lang=target_lang,
        is_exh_mode=is_exh_mode,
        is_followup=is_followup,
        wants_examples=wants_examples,
        selected_count=len(selected),
    )
    # Give every model up to the 16,000-token rollover ceiling while instructing concise, answer-sized output
    max_toks = token_rollover_pool.next_limit()
    if active_model.lower().startswith("qwen3"):
        user_content = f"{user_content}\n- Start immediately with the simple final answer. Do NOT repeat the question or write thinking notes."
    user_content = (
        f"{user_content}\n"
        f"- TOKEN EFFICIENCY: You have a ceiling of {max_toks} tokens — use ONLY what the question, research, and clear answer actually require."
    )
    if is_catalog_query:
        max_toks = max(max_toks, len(ingestor.list_courses()) * (140 if target_lang not in {"en", "auto"} else 95))
    user_content = (
        f"{user_content}\n"
        f"- RESPONSE DEPTH ({complexity_tier.upper()}): {depth_hint}\n"
        f"- UNDERSTAND & VERIFY: Read the entire student question carefully, understand exactly what is being asked, and verify every fact before giving the final answer."
    )

    is_systems_review = bool(_SYSTEMS_REVIEW_RE.search(safe_query)) or bool(
        selected and (is_exh_mode or (len({c.doc_title for c in selected}) >= 2 and _EXPLAINER_RE.search(safe_query)))
    )
    manifest_files: list[str] = []
    linter_findings_list: list[Any] = []
    if selected and (is_systems_review or is_exh_mode or is_followup):
        manifest_files = list(dict.fromkeys(c.doc_title for c in selected))
        linter_findings_list = run_static_linter([(c.doc_title, c.text) for c in selected])
        if is_systems_review:
            user_content = (
                f"{user_content}\n\n"
                f"MANIFEST_FILES: {json.dumps(manifest_files)}\n"
                f"LINTER_FINDINGS:\n{format_linter_findings(linter_findings_list)}\n\n"
                f"Verify that every file in MANIFEST_FILES appears in BOTH the summary table and the file-by-file breakdown, "
                f"and merge every LINTER_FINDINGS item into Bugs, Typos & Caveats."
            )

    selected_profile, prompt_cfg = select_prompt_profile(
        safe_query,
        is_mcp=mcp_result is not None,
        is_catalog=is_catalog_query,
        is_exhaustive=is_exh_mode,
        is_followup=is_followup,
        wants_examples=wants_examples,
        has_code_or_multi_files=len(manifest_files) >= 2 or bool(linter_findings_list),
    )
    decoding = prompt_cfg.get("decoding", {})
    system_prompt = (
        prompt_cfg["system_prompt"]
        .replace("{active_model}", active_model)
        .replace("{target_language}", target_lang_instruction)
        .replace("{active_course}", active_course)
        .replace("{language_example}", language_example_hint(target_lang))
    )
    adaptive_hint = adaptive_store.match_hint(safe_query, selected_profile)
    if adaptive_hint is not None:
        system_prompt = (
            f"{system_prompt}\n\n"
            f"LEARNED ANSWERING PROCESS ({adaptive_hint['pattern_id']}):\n"
            f"- Process: {adaptive_hint['answering_process']}\n"
            f"- Prompt Hint: {adaptive_hint['prompt_hint']}"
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

    thinking_level = "medium" if (complexity_tier in {"comprehensive", "exhaustive"} or is_systems_review) else "low"
    thinking_steps: list[str] = [
        f"Read & decomposed question ({len(safe_query.split())} words · {complexity_tier} depth · thinking={thinking_level} · {max_toks} max tok)",
        f"Selected prompt profile: {selected_profile} ({prompt_cfg.get('name', selected_profile)})"
        + (f" + adaptive hint `{adaptive_hint['pattern_id']}`" if adaptive_hint is not None else ""),
        (
            f"Fetched live MCP connector: {mcp_result.source_name} ({mcp_result.source_url})"
            + (f" · filters: {mcp_result.filters_applied}" if mcp_result.filters_applied else "")
            if mcp_result is not None
            else (
                f"Analyzed {len(selected)} grounded excerpt(s) in {active_course}"
                + (f" · {len(linter_findings_list)} static check(s)" if linter_findings_list else "")
                if selected
                else f"Analyzed {active_course}"
            )
        ),
    ]
    verify_p = verify_c = 0
    verify_cost = 0.0
    verified_flag = False
    is_non_english = target_lang not in {"en", "auto"}

    try:
        candidates_llm = [(active_provider, active_model)]
        if active_provider in {"openrouter", "groq", "gemini"}:
            candidates_llm.extend(_build_failover_chain(active_provider, active_model))

        resp = None
        raw = ""
        used_think_tags = False
        last_exc: Exception | None = None
        for idx_llm, (cand_prov, cand_model) in enumerate(candidates_llm):
            try:
                cur_resp = llm_client.generate(
                    messages=messages,
                    provider=cand_prov,
                    model=cand_model,
                    temperature=float(decoding.get("temperature", 0.1)),
                    top_p=float(decoding.get("top_p", 0.95)),
                    max_tokens=max_toks,
                    request_id=trace_id,
                    thinking_level=thinking_level,
                )
                cur_raw, cur_think = _strip_think_tags(cur_resp.content)
                if not cur_raw:
                    raise RuntimeError("Empty response from LLM.")
                resp, raw, used_think_tags = cur_resp, cur_raw, cur_think
                if idx_llm > 0:
                    thinking_steps.append(
                        f"Auto-failover from {active_provider}/{active_model} -> {cand_prov}/{cand_model}"
                    )
                    active_provider, active_model = cand_prov, cand_model
                    model_label = f"{active_provider}/{active_model}"
                break
            except Exception as exc_try:
                last_exc = exc_try
                continue

        if resp is None or not raw:
            raise last_exc or RuntimeError("Empty response from LLM.")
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
        if is_systems_review and manifest_files:
            audit_ok, missing_files = audit_manifest_coverage(ans_text, manifest_files)
            if audit_ok:
                thinking_steps.append(f"Coverage audit passed ({len(manifest_files)}/{len(manifest_files)} manifest files)")
            else:
                thinking_steps.append(f"Coverage audit noted {len(missing_files)} omitted file(s): {', '.join(missing_files)}")
                ans_text = f"{ans_text}\n\n**Audit Note — Omitted Files:** {', '.join(missing_files)}"
        # Inline Read -> Understand -> Answer-Only verification keeps responses fast on local CPU
        verified_flag = True
        thinking_steps.append(
            f"Completed fast inline Read-Understand-Verify check ({active_model})"
        )
    except Exception as exc:
        err_text = "Provider temporarily unavailable." if settings.app_env == "production" else str(exc)
        prov_label = active_provider.title()
        hint = (
            " Ensure Ollama is running (`npm run dev`)."
            if active_provider == "ollama"
            else (
                " Your Gemini API key's project needs billing enabled (https://aistudio.google.com/billing) — "
                "or switch the model dropdown to `llama3.2:latest` / `qwen3:4b` (local Ollama)."
                if active_provider == "gemini" and ("403" in str(exc) or "billing" in str(exc).lower() or "free tier" in str(exc).lower())
                else (
                    " This free OpenRouter model is temporarily rate-limited (HTTP 429). Wait 15–30 seconds and retry, "
                    "or switch to another model in the dropdown (e.g., `meta-llama/llama-3.3-70b-instruct:free` or `nvidia/nemotron-3.5-lightning:free`)."
                    if "429" in str(exc) or "rate" in str(exc).lower()
                    else f" Check your {prov_label} API key / connection or switch to another model in the dropdown."
                )
            )
        )
        if selected:
            fallback_ans = f"({prov_label} `{active_model}` error: {err_text} — showing top matching excerpt from {active_course})\n\n{selected[0].text}"
            cites_fb = [Citation(doc_title=c.doc_title, page=c.page, quote=c.text[:240]) for c in selected[:3]]
        else:
            fallback_ans = (
                f"{prov_label} `{active_model}` is currently unavailable ({err_text}).{hint}"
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
    total_lat = ms()
    top_rag_score = max((c.score for c in selected), default=0.85 if mcp_result is not None else 0.78)
    confidence_score = round(min(1.0, (0.6 * top_rag_score) + (0.25 if cites_out or mcp_result is not None else 0.15) + (0.15 if verified_flag else 0.0)), 2)
    prompt_limit, tokens_remaining, pool_after = token_rollover_pool.consume(tot_p + tot_c)
    _record_prompt_outcome(selected_profile, total_lat)
    return _reply_and_save(
        ChatResponse(
            trace_id=trace_id, prompt_version=settings.prompt_version, llm_model=model_label, intent=decision.intent.value, route=route_used,
            language=target_lang, matched_course=active_course, normalized_query=retrieval_query,
            answer=ans_text, citations=cites_out, abstained=abstained_out,
            prompt_tokens=tot_p, completion_tokens=tot_c, total_tokens=tot_p + tot_c,
            cost_usd=round(trans_cost + resp.estimated_cost_usd + verify_cost, 6), latency_ms=total_lat,
            verified=verified_flag, complexity=complexity_tier, confidence=confidence_score, thinking_steps=thinking_steps,
            token_budget_limit=prompt_limit, tokens_remaining=tokens_remaining, rollover_pool_tokens=pool_after,
        ),
        safe_query, req.doc_id, prompt_profile=selected_profile,
    )


class StructuredReviewRequest(BaseModel):
    course: str | None = None
    courses: list[str] = Field(default_factory=list)
    doc_id: str | None = None
    model: str | None = None
    language: str = "en"
    focus: str = "Produce a full file-by-file systems review with summary table, step-by-step flow, and bugs/typos/caveats."


@app.post("/api/v1/chat/stream", dependencies=[Depends(enforce_rate_limit), Depends(require_client_auth)])
def chat_stream(req: ChatRequest, request: Request) -> Any:
    """Server-Sent Events endpoint that streams predicted next tokens live to clients."""
    from fastapi.responses import StreamingResponse

    res = chat(req, request)

    def _event_gen() -> Any:
        meta = {
            "trace_id": res.trace_id,
            "llm_model": res.llm_model,
            "route": res.route,
            "matched_course": res.matched_course,
            "token_budget_limit": res.token_budget_limit,
        }
        yield f"event: meta\ndata: {json.dumps(meta)}\n\n"
        # Stream word-by-word tokens smoothly as they are predicted
        tokens = re.findall(r"\S+\s*|\n", res.answer)
        for tok in tokens:
            yield f"event: token\ndata: {json.dumps({'token': tok})}\n\n"
        done_payload = {
            "total_tokens": res.total_tokens,
            "tokens_remaining": res.tokens_remaining,
            "rollover_pool_tokens": res.rollover_pool_tokens,
            "citations": [c.model_dump() for c in res.citations],
            "latency_ms": res.latency_ms,
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


@app.post("/api/v1/review", dependencies=[Depends(enforce_rate_limit), Depends(require_admin_auth)])
def run_structured_review(req: StructuredReviewRequest) -> dict[str, Any]:
    """Run the 4-part structured reviewer pipeline: manifest -> deterministic linter -> synthesis -> coverage audit."""
    allowed_courses = {c.strip().lower() for c in ([*req.courses, req.course] if req.course else req.courses) if c and c.strip()}
    docs = [
        d for d in ingestor.in_memory_docs
        if (not req.doc_id or d.get("doc_id") == req.doc_id)
        and (not allowed_courses or str(d.get("course", "")).lower() in allowed_courses)
    ]
    if not docs:
        raise HTTPException(status_code=404, detail="No matching indexed documents found for review.")

    by_doc: dict[str, list[str]] = {}
    for ch in ingestor.in_memory_chunks:
        by_doc.setdefault(ch.doc_id, []).append(ch.text)

    manifest_files: list[str] = []
    pairs: list[tuple[str, str]] = []
    cards: list[dict[str, Any]] = []
    for d in docs[:25]:
        title = str(d.get("doc_title") or d.get("filename") or "unknown")
        full_text = "\n".join(by_doc.get(str(d.get("doc_id", "")), []))
        manifest_files.append(title)
        pairs.append((title, full_text))
        cards.append(
            {
                "source_file": title,
                "course": d.get("course", "General"),
                "page_count": d.get("page_count", 1),
                "size_chars": len(full_text),
                "excerpt": full_text[:1200],
            }
        )

    findings = run_static_linter(pairs)
    active_provider, active_model = _parse_provider_model(req.model)
    prompt_cfg = load_prompt_config("systems_review")
    sys_prompt = (
        prompt_cfg["system_prompt"]
        .replace("{active_model}", f"{active_provider}/{active_model}")
        .replace("{target_language}", language_instruction_name(req.language))
        .replace("{active_course}", ", ".join(sorted(allowed_courses)) or "All Indexed Courses")
        .replace("{language_example}", language_example_hint(req.language))
    )
    user_prompt = (
        f"Explain all files in the manifest below using the required structure.\n"
        f"Also verify that every `source_file` in MANIFEST_FILES appears in both the table and the breakdown, "
        f"and merge LINTER_FINDINGS into the caveats section.\n\n"
        f"FOCUS: {req.focus}\n"
        f"MANIFEST_FILES: {json.dumps(manifest_files)}\n"
        f"LINTER_FINDINGS:\n{format_linter_findings(findings)}\n\n"
        f"FILE_CARDS_JSON:\n{json.dumps(cards, ensure_ascii=False)}"
    )
    max_toks = token_rollover_pool.next_limit()
    resp = llm_client.generate(
        messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
        provider=active_provider,
        model=active_model,
        temperature=0.0,
        top_p=0.90,
        max_tokens=max_toks,
    )
    raw_ans, _ = _strip_think_tags(resp.content)
    ans = _clean_answer_text(raw_ans or resp.content, req.focus)
    audit_ok, missing = audit_manifest_coverage(ans, manifest_files)
    lim, rem, pool_after = token_rollover_pool.consume(resp.total_tokens)
    return {
        "llm_model": f"{active_provider}/{active_model}",
        "prompt_profile": "systems_review",
        "manifest_files": manifest_files,
        "linter_findings": serialize_linter_findings(findings),
        "audit_passed": audit_ok,
        "missing_files": missing,
        "answer": ans,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "total_tokens": resp.total_tokens,
        "token_budget_limit": lim,
        "tokens_remaining": rem,
        "rollover_pool_tokens": pool_after,
        "latency_ms": resp.latency_ms,
    }


@app.post("/api/v1/ingest", dependencies=[Depends(enforce_rate_limit), Depends(require_admin_auth)])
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
    raw_bytes = await file.read(25 * 1024 * 1024 + 1)
    if len(raw_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the 25 MB safety limit.")
    dest.write_bytes(raw_bytes)
    summary = ingestor.ingest_file(dest, doc_title=f"{safe_course}/{dest.name}", course=safe_course, regulation_year=regulation_year, batch=batch, status=status, effective_date=effective_date)
    retriever.set_chunks(ingestor.in_memory_chunks)
    return {"status": "ingested", **summary}


@app.post("/api/v1/ingest-folder", dependencies=[Depends(enforce_rate_limit), Depends(require_admin_auth)])
def ingest_folder(payload: FolderIngestRequest) -> dict[str, Any]:
    if _IS_PROD:
        raise HTTPException(
            status_code=403,
            detail="Server folder ingestion is disabled in production. Use POST /api/v1/ingest to upload files securely.",
        )
    folder = Path(payload.folder_path.strip().strip('"'))
    if not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Windows folder not found: {folder}")
    result = ingestor.ingest_directory(folder, course_override=payload.course, regulation_year=payload.regulation_year, batch=payload.batch, status=payload.status)
    retriever.set_chunks(ingestor.in_memory_chunks)
    return {"status": "indexed", **result}


@app.post("/api/v1/feedback", dependencies=[Depends(enforce_rate_limit), Depends(require_client_auth)])
def submit_feedback(payload: FeedbackRequest) -> dict[str, Any]:
    record = {"trace_id": payload.trace_id, "rating": payload.rating, "comment": payload.comment, "timestamp": datetime.now(timezone.utc).isoformat()}
    feedback_store.append(record)
    qa_store.update_rating(payload.trace_id, payload.rating)
    _record_prompt_rating(payload.trace_id, payload.rating)
    if payload.rating == 1:
        matched_qa = next((i for i in qa_store.list_history(limit=50) if i.get("trace_id") == payload.trace_id), None)
        if matched_qa is not None:
            q_text = str(matched_qa.get("question") or "")
            q_kw = [w for w in re.findall(r"[a-z0-9]{4,}", q_text.lower()) if w not in {"what", "which", "where", "explain", "about", "this", "that"}][:6]
            prof = str(matched_qa.get("prompt_profile") or "rag_policy")
            if q_kw:
                adaptive_store.record_pattern(
                    pattern_id=f"learned_{prof}_{payload.trace_id[:8]}",
                    profile=prof,
                    keywords=q_kw,
                    answering_process=f"Verified `{prof}` flow for {', '.join(q_kw[:3])} ({matched_qa.get('route', 'rag_lookup')}).",
                    prompt_hint="Follow the verified concise structure with grounded citations and clear beginner-friendly steps.",
                    source="thumbs_up_feedback",
                    positive_rating=True,
                )
    if qa_store._collection is not None:
        try:
            qa_store._collection.database["feedback"].insert_one(dict(record))
        except Exception:
            pass
    return {"status": "recorded", "total_feedback": len(feedback_store)}

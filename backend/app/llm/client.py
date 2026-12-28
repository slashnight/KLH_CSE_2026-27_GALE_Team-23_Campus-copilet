"""OpenAI-SDK-compatible Ollama / cloud LLM client with MongoDB `llm_traces` & token analytics."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any

from urllib.parse import urlparse

from openai import OpenAI
from pydantic import BaseModel, Field

from app.config import get_settings

NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "16384"))
OLLAMA_NUM_THREAD = int(os.getenv("OLLAMA_NUM_THREAD", str(max(1, (os.cpu_count() or 4)))))
OLLAMA_NUM_BATCH = int(os.getenv("OLLAMA_NUM_BATCH", "512"))

MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-helium": (0.10, 0.40),
    "gemini-4-hydrogen": (0.15, 0.60),
    "gemini-flash-latest": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-001": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-1.5-flash": (0.075, 0.30),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-4-scout-17b-16e-instruct": (0.11, 0.34),
    "llama-3.3-70b-instruct:free": (0.0, 0.0),
    "glm-5.3:free": (0.0, 0.0),
    "nemotron-3.5-lightning:free": (0.0, 0.0),
    "nemotron-3-ultra-550b-a55b:free": (0.0, 0.0),
    "nemotron-3.5-super-vl:free": (0.0, 0.0),
    "free": (0.0, 0.0),
    "gpt-oss-120b": (0.0, 0.0),
    "gpt-oss-20b": (0.0, 0.0),
    "gpt-oss-safeguard-20b": (0.0, 0.0),
    "qwen3.8-27b": (0.0, 0.0),
    "gemini-3.8-flash": (0.0, 0.0),
    "gemini-3.5-flash-lite": (0.0, 0.0),
}

_PROVIDER_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


class LLMResponse(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def cost_usd(self) -> float:
        return self.estimated_cost_usd


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int, provider: str = "") -> float:
    if provider.lower() == "ollama" or model.startswith(("llama3.2", "ollama/", "qwen2.5", "qwen3", "qwen")):
        return 0.0
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model.split("/")[-1], (0.15, 0.60))
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000, 8)


def _ollama_root(url: str) -> str:
    root = url.rstrip("/")
    return root[:-3] if root.endswith("/v1") else root


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _urlopen_direct(req_or_url: Any, timeout: float) -> Any:
    url = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else str(req_or_url)
    if _is_local_url(url):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req_or_url, timeout=timeout)
    return urllib.request.urlopen(req_or_url, timeout=timeout)


def check_ollama_status(ollama_base_url: str, target_model: str) -> dict[str, Any]:
    try:
        with _urlopen_direct(f"{_ollama_root(ollama_base_url)}/api/tags", timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [str(m["name"]) for m in data.get("models", []) if m.get("name")]
        base = target_model.split(":")[0].lower()
        ready = any(m.lower() == target_model.lower() or m.split(":")[0].lower() == base for m in models)
        return {"connected": True, "model_ready": ready, "models": models}
    except Exception:
        return {"connected": False, "model_ready": False, "models": []}


def warm_ollama_model_background(ollama_base_url: str, model: str, keep_alive: str = "60m") -> None:
    root = _ollama_root(ollama_base_url)

    def _warmup() -> None:
        try:
            body = json.dumps({
                "model": model,
                "prompt": "",
                "keep_alive": keep_alive,
                "options": {"num_ctx": NUM_CTX, "num_thread": OLLAMA_NUM_THREAD, "num_batch": OLLAMA_NUM_BATCH},
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{root}/api/generate", data=body, headers={"Content-Type": "application/json"}, method="POST"
            )
            with _urlopen_direct(req, timeout=120):
                pass
        except Exception:
            pass

    threading.Thread(target=_warmup, name="ollama-warmup", daemon=True).start()


class AuditLogger:
    def __init__(self, mongo_uri: str | None = None, db_name: str = "campus_copilot", collection_name: str = "llm_traces") -> None:
        self._in_memory_logs: list[dict[str, Any]] = []
        self._collection = None
        if mongo_uri:
            try:
                from pymongo import DESCENDING, MongoClient

                client = MongoClient(mongo_uri, serverSelectionTimeoutMS=1500)
                client.admin.command("ping")
                self._collection = client[db_name][collection_name]
                self._collection.create_index([("timestamp", DESCENDING)])
            except Exception:
                self._collection = None

    def log(self, record: dict[str, Any]) -> None:
        self._in_memory_logs.append(record)
        if self._collection is not None:
            try:
                self._collection.insert_one(dict(record))
            except Exception:
                pass

    def get_daily_spend_usd(self) -> float:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._collection is not None:
            try:
                res = list(
                    self._collection.aggregate(
                        [{"$match": {"timestamp": {"$regex": f"^{today}"}}}, {"$group": {"_id": None, "total": {"$sum": "$estimated_cost_usd"}}}]
                    )
                )
                if res:
                    return float(res[0].get("total", 0.0))
            except Exception:
                pass
        return sum(float(r.get("estimated_cost_usd", r.get("cost_usd", 0.0))) for r in self._in_memory_logs if str(r.get("timestamp", "")).startswith(today))

    def get_token_stats(self, limit_recent: int = 10) -> dict[str, Any]:
        """Return cumulative and recent per-call token usage for llama3.2 / LLM calls."""
        if self._collection is not None:
            try:
                agg = list(
                    self._collection.aggregate(
                        [
                            {
                                "$group": {
                                    "_id": None,
                                    "total_calls": {"$sum": 1},
                                    "total_prompt_tokens": {"$sum": "$prompt_tokens"},
                                    "total_completion_tokens": {"$sum": "$completion_tokens"},
                                    "total_tokens": {"$sum": "$total_tokens"},
                                }
                            }
                        ]
                    )
                )
                recent = list(self._collection.find({}, {"_id": 0}).sort("timestamp", -1).limit(max(1, limit_recent)))
                totals = agg[0] if agg else {}
                calls = int(totals.get("total_calls", 0))
                tot = int(totals.get("total_tokens", 0))
                return {
                    "total_calls": calls,
                    "total_prompt_tokens": int(totals.get("total_prompt_tokens", 0)),
                    "total_completion_tokens": int(totals.get("total_completion_tokens", 0)),
                    "total_tokens": tot,
                    "avg_tokens_per_call": round(tot / calls, 1) if calls else 0.0,
                    "last_call": recent[0] if recent else None,
                    "recent_calls": recent,
                }
            except Exception:
                pass

        calls = len(self._in_memory_logs)
        p_sum = sum(int(r.get("prompt_tokens", 0)) for r in self._in_memory_logs)
        c_sum = sum(int(r.get("completion_tokens", 0)) for r in self._in_memory_logs)
        tot = p_sum + c_sum
        recent = list(reversed(self._in_memory_logs[-max(1, limit_recent) :]))
        return {
            "total_calls": calls,
            "total_prompt_tokens": p_sum,
            "total_completion_tokens": c_sum,
            "total_tokens": tot,
            "avg_tokens_per_call": round(tot / calls, 1) if calls else 0.0,
            "last_call": recent[0] if recent else None,
            "recent_calls": recent,
        }

    @property
    def logs(self) -> list[dict[str, Any]]:
        return list(self._in_memory_logs)


class UnifiedLLMClient:
    def __init__(self, audit_logger: AuditLogger | None = None) -> None:
        self.settings = get_settings()
        self.audit_logger = audit_logger or AuditLogger(
            mongo_uri=self.settings.mongodb_uri if self.settings.app_env != "test" else None,
            db_name=self.settings.mongodb_db,
        )
        self._sdk_clients: dict[str, OpenAI] = {}
        self._genai_client: Any = None

    def _build_genai_client(self) -> Any:
        if self._genai_client is not None:
            return self._genai_client
        api_key = self.settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError("google-genai is not installed. Run: uv pip install google-genai") from exc
        self._genai_client = genai.Client(api_key=api_key)
        return self._genai_client

    @staticmethod
    def _format_messages_for_interaction(messages: list[dict[str, str]]) -> str:
        parts: list[str] = []
        for msg in messages:
            role = (msg.get("role") or "user").strip().upper()
            text = (msg.get("content") or "").strip()
            if text:
                parts.append(f"{role}:\n{text}")
        return "\n\n".join(parts)

    def _generate_gemini_interaction(
        self,
        messages: list[dict[str, str]],
        model: str,
        thinking_level: str | None = None,
    ) -> tuple[str, int, int]:
        prompt_text = self._format_messages_for_interaction(messages)
        level = (thinking_level or self.settings.gemini_thinking_level or "low").strip() or "low"
        interaction = self._build_genai_client().interactions.create(
            model=model,
            input=prompt_text,
            generation_config={"thinking_level": level},
        )
        content = str(getattr(interaction, "output_text", None) or "")
        usage = getattr(interaction, "usage", None)
        prompt_tokens = int(getattr(usage, "input_tokens", 0) or getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        completion_tokens = int(getattr(usage, "output_tokens", 0) or getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        if prompt_tokens == 0 and messages:
            prompt_tokens = max(1, sum(len(m.get("content", "")) for m in messages) // 4)
        if completion_tokens == 0 and content:
            completion_tokens = max(1, len(content) // 4)
        return content, prompt_tokens, completion_tokens

    def _build_sdk_client(self, provider: str) -> OpenAI:
        prov = provider.lower().strip()
        if prov in self._sdk_clients:
            return self._sdk_clients[prov]
        if prov == "ollama":
            url = f"{_ollama_root(self.settings.ollama_base_url)}/v1"
            http_client = None
            if _is_local_url(url):
                try:
                    import httpx

                    http_client = httpx.Client(trust_env=False, timeout=360.0)
                except ImportError:
                    http_client = None
            client = OpenAI(base_url=url, api_key="ollama", timeout=360.0, max_retries=0, http_client=http_client)
            self._sdk_clients[prov] = client
            return client
        key_map = {
            "gemini": self.settings.gemini_api_key,
            "groq": self.settings.groq_api_key,
            "openai": self.settings.openai_api_key,
            "openrouter": self.settings.openrouter_api_key,
        }
        if prov not in key_map:
            raise ValueError(f"Unsupported LLM provider: {provider}")
        if not key_map[prov]:
            raise RuntimeError(f"{prov.upper()}_API_KEY is not configured.")
        client = OpenAI(base_url=_PROVIDER_URLS.get(prov), api_key=key_map[prov], timeout=45.0)
        self._sdk_clients[prov] = client
        return client

    def generate(
        self,
        messages: list[dict[str, str]],
        provider: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 900,
        response_format: dict[str, Any] | None = None,
        trace_id: str | None = None,
        request_id: str | None = None,
        thinking_level: str | None = None,
    ) -> LLMResponse:
        provider = (provider or self.settings.default_llm_provider).lower().strip()
        model = model or self.settings.default_llm_model
        req_id = request_id or trace_id or str(uuid.uuid4())
        start = time.perf_counter()
        prompt_tokens = completion_tokens = 0

        try:
            use_interactions = provider == "gemini" and (
                "helium" in model.lower()
                or os.getenv("GEMINI_USE_INTERACTIONS_API", "false").lower() == "true"
            )
            if use_interactions:
                content, prompt_tokens, completion_tokens = self._generate_gemini_interaction(
                    messages, model=model, thinking_level=thinking_level
                )
            else:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                }
                if response_format is not None:
                    kwargs["response_format"] = response_format
                if provider == "ollama":
                    extra: dict[str, Any] = {
                        "keep_alive": "60m",
                        "options": {
                            "num_ctx": NUM_CTX,
                            "num_predict": max_tokens,
                            "num_thread": OLLAMA_NUM_THREAD,
                            "num_batch": OLLAMA_NUM_BATCH,
                        },
                    }
                    if model.lower().startswith("qwen3"):
                        kwargs["reasoning_effort"] = "none"
                        extra["think"] = False
                    kwargs["extra_body"] = extra
                elif provider == "openrouter" and any(
                    k in model.lower() for k in ("nemotron", "glm-5", "r1", "qwen3")
                ):
                    # Adaptive reasoning effort ("low" for fast chat, "medium" for complex reviews)
                    effort = thinking_level if thinking_level in {"minimal", "low", "medium"} else "low"
                    kwargs["extra_body"] = {"reasoning": {"effort": effort}}
                resp = self._build_sdk_client(provider).chat.completions.create(**kwargs)
                msg = resp.choices[0].message if resp.choices else None
                content = (getattr(msg, "content", None) or "") if msg is not None else ""
                if getattr(resp, "usage", None) is not None:
                    prompt_tokens = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(resp.usage, "completion_tokens", 0) or 0)
                # Fallback character-based token estimate only if an endpoint omits usage metadata
                if prompt_tokens == 0 and messages:
                    prompt_tokens = max(1, sum(len(m.get("content", "")) for m in messages) // 4)
                if completion_tokens == 0 and content:
                    completion_tokens = max(1, len(content) // 4)
        except Exception as exc:
            if os.getenv("ALLOW_OFFLINE_LLM_FALLBACK", "false").lower() != "true":
                raise RuntimeError(f"LLM call failed for {provider}/{model}: {exc}") from exc
            content = '{"answer": "Offline fallback mode active. Please verify with the KLH Academic Section.", "citations": [], "abstained": true}'

        result = LLMResponse(
            request_id=req_id,
            content=content,
            provider=provider,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            estimated_cost_usd=estimate_cost_usd(model, prompt_tokens, completion_tokens, provider=provider),
        )
        self.audit_logger.log(result.model_dump(exclude={"content"}))
        return result

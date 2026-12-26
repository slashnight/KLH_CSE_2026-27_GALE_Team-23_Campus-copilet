"""MongoDB-backed Q&A history store, query audit log, and similar-question revision cache."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any

_WORD_RE = re.compile(r"[\w\u0C00-\u0C7F\u0900-\u097F\u0B80-\u0BFF\u0C80-\u0CFF\u0D00-\u0D7F]+", re.UNICODE)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_FILLER_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "does", "do", "did", "me", "my",
    "please", "can", "you", "what", "which", "that", "this", "it", "its", "itself",
    "in", "on", "of", "to", "for", "and", "or", "about", "tell", "give", "show",
    "with", "from", "by", "as", "at", "be", "have", "has", "course",
}
_SYNONYMS = {"every": "all", "each": "all", "doc": "file", "document": "file", "directory": "folder"}


def _clean_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _light_stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 3 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    return _SYNONYMS.get(token, token)


def _fuzzy_token_overlap(t1: set[str], t2: set[str]) -> int:
    s1, s2 = [_light_stem(w) for w in t1], [_light_stem(w) for w in t2]
    used: set[int] = set()
    matches = 0
    for w1 in s1:
        for idx, w2 in enumerate(s2):
            if idx not in used and (w1 == w2 or (len(w1) >= 5 and len(w2) >= 5 and SequenceMatcher(None, w1, w2).ratio() >= 0.84)):
                used.add(idx)
                matches += 1
                break
    return matches


def _question_similarity(q1: str, q2: str) -> float:
    c1, c2 = _clean_text(q1), _clean_text(q2)
    if not c1 or not c2:
        return 0.0
    if c1 == c2:
        return 1.0
    nums1, nums2 = set(_NUM_RE.findall(c1)), set(_NUM_RE.findall(c2))
    if (nums1 or nums2) and nums1 != nums2:
        return 0.0
    t1 = set(c1.split()) - _FILLER_WORDS or set(c1.split())
    t2 = set(c2.split()) - _FILLER_WORDS or set(c2.split())
    inter = _fuzzy_token_overlap(t1, t2)
    jaccard = inter / max(1, len(t1) + len(t2) - inter)
    overlap = inter / max(1, min(len(t1), len(t2)))
    seq = SequenceMatcher(None, " ".join(sorted(_light_stem(w) for w in t1)), " ".join(sorted(_light_stem(w) for w in t2))).ratio()
    return round(0.45 * jaccard + 0.30 * overlap + 0.25 * seq, 4)


class MongoQAStore:
    def __init__(
        self,
        mongo_uri: str | None = None,
        db_name: str = "campus_copilot",
        collection_name: str = "qa_history",
        similarity_threshold: float = 0.72,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self._in_memory: list[dict[str, Any]] = []
        self._query_logs_memory: list[dict[str, Any]] = []
        self._collection = None
        self._query_logs_col = None
        self.connected = False

        if mongo_uri:
            try:
                from pymongo import DESCENDING, MongoClient

                client = MongoClient(mongo_uri, serverSelectionTimeoutMS=1500)
                client.admin.command("ping")
                db = client[db_name]
                self._collection = db[collection_name]
                self._collection.create_index([("created_at", DESCENDING)])
                self._collection.create_index([("course", 1), ("language", 1)])
                self._collection.create_index([("trace_id", 1)], unique=True)
                self._query_logs_col = db["query_logs"]
                self._query_logs_col.create_index([("created_at", DESCENDING)])
                self.connected = True
            except Exception:
                self._collection = self._query_logs_col = None

    def log_query_event(self, event: dict[str, Any]) -> None:
        record = {
            "trace_id": event.get("trace_id"),
            "question": event.get("question", ""),
            "language": event.get("language", "auto"),
            "course": event.get("course"),
            "doc_id": event.get("doc_id"),
            "route": event.get("route", ""),
            "from_cache": bool(event.get("from_cache", False)),
            "reused_from_trace_id": event.get("reused_from_trace_id"),
            "cache_similarity": event.get("cache_similarity"),
            "abstained": bool(event.get("abstained", False)),
            "prompt_tokens": int(event.get("prompt_tokens", 0)),
            "completion_tokens": int(event.get("completion_tokens", 0)),
            "total_tokens": int(event.get("total_tokens", 0)),
            "latency_ms": float(event.get("latency_ms", 0.0)),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._query_logs_memory.insert(0, record)
        if self._query_logs_col is not None:
            try:
                self._query_logs_col.insert_one(dict(record))
            except Exception:
                pass

    def save_qa(self, record: dict[str, Any]) -> dict[str, Any]:
        doc = {
            "trace_id": record["trace_id"],
            "question": record["question"],
            "normalized_query": record.get("normalized_query", record["question"]),
            "language": record.get("language", "en"),
            "course": record.get("course"),
            "doc_id": record.get("doc_id"),
            "answer": record["answer"],
            "citations": record.get("citations", []),
            "abstained": bool(record.get("abstained", False)),
            "retrieval_only_mode": bool(record.get("retrieval_only_mode", False)),
            "tool_name": record.get("tool_name"),
            "tool_result": record.get("tool_result"),
            "llm_model": record.get("llm_model", "ollama/llama3.2:latest"),
            "prompt_profile": record.get("prompt_profile"),
            "prompt_tokens": int(record.get("prompt_tokens", 0)),
            "completion_tokens": int(record.get("completion_tokens", 0)),
            "total_tokens": int(record.get("total_tokens", 0)),
            "latency_ms": float(record.get("latency_ms", 0.0)),
            "rating": 0,
            "reuse_count": 0,
            "similar_questions_asked": [],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._in_memory.insert(0, doc)
        if self._collection is not None:
            try:
                self._collection.replace_one({"trace_id": doc["trace_id"]}, dict(doc), upsert=True)
            except Exception:
                pass
        self.log_query_event(
            {
                "trace_id": doc["trace_id"],
                "question": doc["question"],
                "language": doc["language"],
                "course": doc["course"],
                "doc_id": doc["doc_id"],
                "route": record.get("route", "rag_lookup"),
                "from_cache": False,
                "abstained": doc["abstained"],
                "prompt_tokens": doc["prompt_tokens"],
                "completion_tokens": doc["completion_tokens"],
                "total_tokens": doc["total_tokens"],
                "latency_ms": doc["latency_ms"],
            }
        )
        return doc

    def find_similar(
        self,
        query: str,
        language: str,
        course: str | None = None,
        doc_id: str | None = None,
        llm_model: str | None = None,
    ) -> tuple[dict[str, Any], float] | None:
        candidates: list[dict[str, Any]] = []
        if self._collection is not None:
            try:
                flt: dict[str, Any] = {"abstained": False, "retrieval_only_mode": False, "rating": {"$ne": -1}}
                if language and language != "auto":
                    flt["language"] = language
                if llm_model:
                    flt["llm_model"] = llm_model
                if doc_id:
                    flt["doc_id"] = doc_id
                elif course:
                    flt["course"] = course
                candidates = list(self._collection.find(flt, {"_id": 0}).sort("created_at", -1).limit(300))
            except Exception:
                candidates = []
        else:
            candidates = [
                i for i in self._in_memory
                if not i.get("abstained")
                and not i.get("retrieval_only_mode")
                and i.get("rating") != -1
                and (not language or language == "auto" or i.get("language") == language)
                and (not llm_model or i.get("llm_model") == llm_model)
                and (not doc_id or i.get("doc_id") == doc_id)
                and (doc_id or not course or i.get("course") == course)
            ]

        best_doc: dict[str, Any] | None = None
        best_score = 0.0
        for item in candidates:
            phrasings = [str(item.get("question", "")), *(str(q) for q in item.get("similar_questions_asked", []))]
            score = max(_question_similarity(query, q) for q in phrasings)
            if score > best_score:
                best_score, best_doc = score, item

        if best_doc is not None and best_score >= self.similarity_threshold:
            best_doc["reuse_count"] = int(best_doc.get("reuse_count", 0)) + 1
            if query != best_doc.get("question") and query not in best_doc.setdefault("similar_questions_asked", []):
                best_doc["similar_questions_asked"].append(query)
            if self._collection is not None:
                try:
                    ops: dict[str, Any] = {"$inc": {"reuse_count": 1}}
                    if query != best_doc.get("question"):
                        ops["$addToSet"] = {"similar_questions_asked": query}
                    self._collection.update_one({"trace_id": best_doc["trace_id"]}, ops)
                except Exception:
                    pass
            return best_doc, best_score
        return None

    def list_history(self, course: str | None = None, search: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if self._collection is not None:
            try:
                flt: dict[str, Any] = {}
                if course:
                    flt["course"] = course
                if search:
                    rx = {"$regex": re.escape(search), "$options": "i"}
                    flt["$or"] = [{"question": rx}, {"answer": rx}]
                return list(self._collection.find(flt, {"_id": 0}).sort("created_at", -1).limit(max(1, min(limit, 200))))
            except Exception:
                pass
        items = [i for i in self._in_memory if not course or i.get("course") == course]
        if search:
            s = search.lower()
            items = [i for i in items if s in str(i.get("question", "")).lower() or s in str(i.get("answer", "")).lower()]
        return items[:limit]

    def update_rating(self, trace_id: str, rating: int) -> None:
        for item in self._in_memory:
            if item.get("trace_id") == trace_id:
                item["rating"] = rating
                break
        if self._collection is not None:
            try:
                self._collection.update_one({"trace_id": trace_id}, {"$set": {"rating": rating}})
            except Exception:
                pass

    def delete_entry(self, trace_id: str) -> bool:
        before = len(self._in_memory)
        self._in_memory = [i for i in self._in_memory if i.get("trace_id") != trace_id]
        removed = len(self._in_memory) < before
        if self._collection is not None:
            try:
                removed = removed or self._collection.delete_one({"trace_id": trace_id}).deleted_count > 0
            except Exception:
                pass
        return removed

    def count(self) -> int:
        if self._collection is not None:
            try:
                return int(self._collection.count_documents({}))
            except Exception:
                pass
        return len(self._in_memory)

    def query_logs_count(self) -> int:
        if self._query_logs_col is not None:
            try:
                return int(self._query_logs_col.count_documents({}))
            except Exception:
                pass
        return len(self._query_logs_memory)

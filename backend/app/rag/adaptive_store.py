"""Persistent adaptive answering-process & prompt-hint store used by all models."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}", re.I)


class AdaptivePatternStore:
    """Stores proven answering processes and reusable prompt hints in JSON + optional MongoDB."""

    def __init__(self, json_path: Path, mongo_db: Any = None) -> None:
        self.json_path = json_path
        self._col = mongo_db["adaptive_patterns"] if mongo_db is not None else None
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {"version": "1.0", "patterns": []}
        self.load()

    def load(self) -> None:
        with self._lock:
            if self.json_path.exists():
                try:
                    self._data = json.loads(self.json_path.read_text(encoding="utf-8"))
                except Exception:
                    self._data = {"version": "1.0", "patterns": []}
            else:
                self._save_unlocked()

    def _save_unlocked(self) -> None:
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")

    def list_patterns(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(p) for p in self._data.get("patterns", [])]

    def match_hint(self, query: str, profile: str) -> dict[str, Any] | None:
        """Return the highest-scoring adaptive answering process/prompt hint for this query & profile."""
        q_tokens = set(_TOKEN_RE.findall(query.lower()))
        with self._lock:
            best: dict[str, Any] | None = None
            best_score = 0.0
            for p in self._data.get("patterns", []):
                kw = {str(k).lower() for k in p.get("keywords", [])}
                overlap = len(q_tokens & kw)
                prof_bonus = 1.5 if p.get("profile") == profile else 0.0
                rating_bonus = min(2.0, 0.25 * int(p.get("positive_ratings", 0)))
                score = overlap + prof_bonus + rating_bonus
                if (overlap >= 1 or p.get("profile") == profile) and score > best_score:
                    best_score = score
                    best = p
            if best is not None:
                best["uses"] = int(best.get("uses", 0)) + 1
                self._save_unlocked()
                return dict(best)
            return None

    def record_pattern(
        self,
        *,
        pattern_id: str,
        profile: str,
        keywords: list[str],
        answering_process: str,
        prompt_hint: str,
        source: str = "learned",
        positive_rating: bool = False,
    ) -> dict[str, Any]:
        """Insert or update a reusable answering process / prompt hint in JSON and MongoDB."""
        clean_kw = sorted({str(k).strip().lower() for k in keywords if len(str(k).strip()) >= 3})[:10]
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            patterns = self._data.setdefault("patterns", [])
            existing = next((p for p in patterns if p.get("pattern_id") == pattern_id), None)
            if existing is None:
                existing = {
                    "pattern_id": pattern_id,
                    "profile": profile,
                    "keywords": clean_kw,
                    "answering_process": answering_process.strip(),
                    "prompt_hint": prompt_hint.strip(),
                    "uses": 0,
                    "positive_ratings": 1 if positive_rating else 0,
                    "source": source,
                    "updated_at": now,
                }
                patterns.append(existing)
            else:
                existing["profile"] = profile
                existing["keywords"] = sorted(set(existing.get("keywords", [])) | set(clean_kw))[:12]
                existing["answering_process"] = answering_process.strip()
                existing["prompt_hint"] = prompt_hint.strip()
                if positive_rating:
                    existing["positive_ratings"] = int(existing.get("positive_ratings", 0)) + 1
                existing["updated_at"] = now
            self._save_unlocked()
            saved = dict(existing)

        if self._col is not None:
            try:
                self._col.replace_one({"pattern_id": saved["pattern_id"]}, dict(saved), upsert=True)
            except Exception:
                pass
        return saved

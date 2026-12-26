"""Deterministic static pre-checker for lab/code documents (catches defects before LLM synthesis)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from pydantic import BaseModel

_DEF_RE = re.compile(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)
_PIP_TYPO_RE = re.compile(r"pip\s+install\s+(?!-r\s)(\S+\.(?:py|txt))\b", re.I)
_HYPHEN_PY_RE = re.compile(r"\b([a-zA-Z][a-zA-Z0-9]*-[a-zA-Z0-9_\-]+)\.py\b")
_PRICING_KEY_RE = re.compile(r"""PRICING\s*\[\s*["']([^"']+)["']\s*\]""")
_MODEL_ASSIGN_RE = re.compile(r"""(?:MODEL|model_name|model)\s*=\s*["']((?:gemini|gpt|llama|claude|qwen|mistral)[^"']+)["']""", re.I)
_PLACEHOLDER_KEY_RE = re.compile(r"""(?:API_KEY|TOKEN)\s*=\s*["']?(your[_\s-]*key|sk-\.\.\.|<[^>]+>|REPLACE_ME)["']?""", re.I)


class LinterFinding(BaseModel):
    source_file: str
    category: str  # "code_defect" | "cli_path_typo" | "model_config_drift"
    detail: str


def run_static_linter(items: list[tuple[str, str]]) -> list[LinterFinding]:
    """Scan (source_file, text) pairs deterministically and return grounded findings."""
    findings: list[LinterFinding] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(source_file: str, category: str, detail: str) -> None:
        key = (source_file, category, detail)
        if key not in seen:
            seen.add(key)
            findings.append(LinterFinding(source_file=source_file, category=category, detail=detail))

    all_text_joined = "\n".join(text for _, text in items)
    for source_file, text in items:
        if not text:
            continue

        # 1. Duplicate function/method definitions inside the same document snippet
        defs = Counter(_DEF_RE.findall(text))
        for fn_name, count in defs.items():
            if count > 1 and fn_name not in {"__init__", "main"}:
                _add(
                    source_file,
                    "code_defect",
                    f"Duplicate function/method definition `def {fn_name}(...)` appears {count} times.",
                )

        # 2. pip install typos (e.g. `pip install requirements.py` or missing `-r` for `.txt`)
        for match in _PIP_TYPO_RE.finditer(text):
            target = match.group(1)
            suggestion = "requirements.txt` with `-r" if target.lower().endswith(".py") else f"-r {target}"
            _add(
                source_file,
                "cli_path_typo",
                f"Suspicious CLI command `{match.group(0)}` (likely meant `pip install {suggestion}`).",
            )

        # 3. Hyphenated Python filenames vs underscore import names
        for match in _HYPHEN_PY_RE.finditer(text):
            hyphen_name = match.group(1)
            underscore_name = hyphen_name.replace("-", "_")
            if re.search(rf"\b{re.escape(underscore_name)}(?:\.py|\b)", all_text_joined):
                _add(
                    source_file,
                    "cli_path_typo",
                    f"Filename mismatch: `{hyphen_name}.py` vs `{underscore_name}.py` (hyphens cannot be imported directly in Python).",
                )

        # 4. Pricing dictionary vs assigned model ID drift
        pricing_keys = set(_PRICING_KEY_RE.findall(text))
        model_ids = set(_MODEL_ASSIGN_RE.findall(text))
        if pricing_keys and model_ids:
            for mid in sorted(model_ids):
                if mid not in pricing_keys:
                    _add(
                        source_file,
                        "model_config_drift",
                        f"Model ID `{mid}` is assigned in code but not found in referenced PRICING keys ({', '.join(sorted(pricing_keys))}).",
                    )

        # 5. Placeholder API keys left in instructions/code
        for match in _PLACEHOLDER_KEY_RE.finditer(text):
            _add(
                source_file,
                "model_config_drift",
                f"Placeholder credential detected: `{match.group(0)}` — verify real key is loaded via `.env`.",
            )

    return findings


def format_linter_findings(findings: list[LinterFinding]) -> str:
    if not findings:
        return "none"
    return "\n".join(
        f"- [{f.category}] {f.source_file}: {f.detail}" for f in findings
    )


def audit_manifest_coverage(output_text: str, manifest_files: list[str]) -> tuple[bool, list[str]]:
    """Verify every file in MANIFEST_FILES appears in the generated explanation."""
    if not manifest_files:
        return True, []
    low = output_text.lower()
    missing = [
        f for f in manifest_files
        if f.lower() not in low and f.split("/")[-1].lower() not in low
    ]
    return len(missing) == 0, missing


def to_serializable(findings: list[LinterFinding]) -> list[dict[str, Any]]:
    return [f.model_dump() for f in findings]

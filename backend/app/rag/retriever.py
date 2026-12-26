"""Course-aware multilingual retriever (IDF-weighted BM25 + exhaustive all-files folder coverage)."""

from __future__ import annotations

import math
import re
from collections import Counter

from pydantic import BaseModel

from app.config import get_settings
from app.rag.ingest import DocumentChunk, extract_course_codes


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str = ""
    doc_title: str
    course: str = "General"
    page: int
    text: str
    score: float
    regulation_year: str = "2025"
    batch: str = "2025-2029"
    status: str = "active"


class RetrievalResult(BaseModel):
    chunks: list[RetrievedChunk]
    abstain: bool
    top_score: float
    matched_course: str | None = None
    exhaustive_files: bool = False
    abstention_reason: str | None = None


_EXHAUSTIVE_FOLDER_RE = re.compile(
    r"\b("
    r"(?:all|every|each)(?:\s+(?:of\s+)?(?:the|these|my|this|single))*\s+(?:files?|documents?|docs?|pdfs?|weeks?|sessions?|skills?|notes?)"
    r"|(?:whole|entire|complete|full)\s+(?:folder|course|directory)"
    r"|seperately|separately|each\s+one|one\s+by\s+one|list\s+all|everything\s+in"
    r")\b|అన్ని\s*ఫైల్|ప్రతి\s*ఫైల్|सभी\s*फाइल|हर\s*फाइल",
    re.I,
)
_BROAD_QUERY_RE = re.compile(
    r"\b(summarize|summary|overview|syllabus|topics|what\s+is\s+in|contents|list\s+all|"
    r"explain|describe|about|notes|read|meaning|key\s+points|important|tell)\b|"
    r"సారాంశం|అంశాలు|గురించి|చెప్పు|सारांश|विषय|समझा|बताओ",
    re.I,
)
_TOKEN_RE = re.compile(r"[\w\u0C00-\u0C7F\u0900-\u097F\u0B80-\u0BFF\u0C80-\u0CFF\u0D00-\u0D7F]+", re.UNICODE)
_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "in", "on", "of", "to", "for", "and", "or",
    "what", "how", "when", "where", "which", "who", "can", "i", "my", "do", "does", "be", "with",
    "by", "from", "at", "it", "this", "that", "if", "as", "into", "about", "tell", "me", "explain",
    "give", "show", "file", "folder", "document", "please", "any", "all", "course", "subject",
    "notes", "pdf", "docx",
}
_SUBJECT_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(aoop|advanced\s+object\s+oriented|object\s+oriented\s+programming|session\s*\d+)\b", re.I), "aoop"),
    (re.compile(r"\b(cnnp|cn[\s-]*skill|computer\s+networks?|network\s+programming)\b", re.I), "cnnp"),
    (re.compile(r"\b(gen\s*ai|genai|gale|generative\s+ai|ai\s+platform|25cs2207e|week\s*\d+)\b", re.I), "gen ai"),
    (re.compile(r"\b(cis|cdis|cloud\s+infrastructure|cyber\s+information|practical[\s-]*1\.\d|aws\s+(?:cli|lambda|ec2|s3)|mfa\s+for)\b", re.I), "cis"),
]


def is_exhaustive_folder_query(query: str) -> bool:
    return bool(_EXHAUSTIVE_FOLDER_RE.search(query))


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOPWORDS]


def detect_course_from_query(query: str, available_courses: list[str]) -> str | None:
    if not available_courses:
        return None
    q_lower = query.lower()
    for course in available_courses:
        c_lower = course.lower()
        short_name = re.sub(r"\bcourse\b", "", c_lower).strip()
        if c_lower in q_lower or (short_name and len(short_name) >= 2 and re.search(rf"\b{re.escape(short_name)}\b", q_lower)):
            return course
    for pattern, key in _SUBJECT_ALIASES:
        if pattern.search(q_lower):
            for course in available_courses:
                if key in course.lower():
                    return course
    return None


def _file_stem(doc_title: str) -> str:
    return doc_title.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0].lower()


_QUERY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "attendance": ("75%", "condonation", "detained", "eligibility"),
    "syllabus": ("units", "modules", "outcomes", "topics"),
    "exam": ("mid", "semester", "hall", "schedule"),
    "marks": ("cgpa", "sgpa", "grade", "credits"),
    "aws": ("ec2", "s3", "lambda", "iam"),
    "oop": ("encapsulation", "inheritance", "polymorphism", "class"),
}


def _expand_query_tokens(tokens: list[str]) -> list[str]:
    expanded = list(tokens)
    seen = set(tokens)
    for tok in tokens:
        for syn in _QUERY_SYNONYMS.get(tok, ()):
            if syn not in seen:
                seen.add(syn)
                expanded.append(syn)
    return expanded


def _lexical_score(query: str, document: str, doc_title: str = "", course: str = "", idf: dict[str, float] | None = None) -> float:
    raw_q_tokens = _tokenize(query)
    q_tokens, d_tokens = _expand_query_tokens(raw_q_tokens), _tokenize(document)
    if not raw_q_tokens or not d_tokens:
        return 0.0
    q_counts, d_counts = Counter(q_tokens), Counter(d_tokens)
    overlap_raw = sum(min(q_counts[t], d_counts[t]) for t in q_counts)
    if idf:
        q_total = sum(idf.get(t, 1.0) * c for t, c in q_counts.items())
        matched = sum(idf.get(t, 1.0) * min(q_counts[t], d_counts[t]) for t in q_counts if t in d_counts)
        weighted_recall = matched / max(1e-6, q_total)
    else:
        weighted_recall = overlap_raw / len(q_tokens)

    base = 0.4 * (overlap_raw / math.sqrt(len(q_tokens) * len(d_tokens))) + 0.6 * weighted_recall
    # Exact bigram phrase boost for higher precision on specific multi-word questions
    if len(raw_q_tokens) >= 2:
        doc_lower = document.lower()
        for a, b in zip(raw_q_tokens, raw_q_tokens[1:]):
            if f"{a} {b}" in doc_lower:
                base = min(1.0, base + 0.12)
                break
    if doc_title:
        title_tokens = set(_tokenize(re.sub(r"[_\-./\\]+", " ", doc_title)))
        compact_q = re.sub(r"[\s_\-]+", "", query.lower())
        compact_stem = re.sub(r"[\s_\-]+", "", _file_stem(doc_title))
        if len(compact_stem) >= 4 and re.search(rf"{re.escape(compact_stem)}(?!\d)", compact_q):
            base = min(1.0, base + 0.50)
        elif title_tokens:
            matched_title = set(q_tokens) & title_tokens
            if matched_title:
                title_ratio = len(matched_title) / max(1, len(set(q_tokens)))
                base = min(1.0, base + 0.25 + 0.15 * title_ratio)
    if course:
        c_short = re.sub(r"\bcourse\b", "", course.lower()).strip()
        if c_short and c_short in query.lower():
            base = min(1.0, base + 0.15)
    q_codes = set(extract_course_codes(query))
    if q_codes and (q_codes & set(extract_course_codes(f"{document} {doc_title}"))):
        base = min(1.0, base + 0.45)
    return round(min(1.0, base), 4)


def _compute_idf(chunks: list[DocumentChunk]) -> dict[str, float]:
    n = len(chunks)
    if n <= 1:
        return {}
    df: Counter[str] = Counter()
    for chunk in chunks:
        for tok in set(_tokenize(chunk.text)):
            df[tok] += 1
    return {tok: math.log((n + 1.0) / (freq + 0.5)) + 1.0 for tok, freq in df.items()}


def _to_retrieved(ch: DocumentChunk, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=ch.chunk_id,
        doc_id=ch.doc_id,
        doc_title=ch.doc_title,
        course=ch.course,
        page=ch.page,
        text=ch.text,
        score=score,
        regulation_year=ch.regulation_year,
        batch=ch.batch,
        status=ch.status,
    )


class HybridRetriever:
    """Course-aware IDF-BM25 retriever over local Windows knowledge base."""

    def __init__(
        self,
        in_memory_chunks: list[DocumentChunk] | None = None,
        abstention_threshold: float | None = None,
        in_memory_only: bool = True,
    ) -> None:
        self.settings = get_settings()
        self.abstention_threshold = abstention_threshold if abstention_threshold is not None else self.settings.abstention_threshold
        self._in_memory_chunks = list(in_memory_chunks or [])
        self._idf = _compute_idf(self._in_memory_chunks)

    def set_chunks(self, chunks: list[DocumentChunk], in_memory_only: bool = True) -> None:
        self._in_memory_chunks = list(chunks)
        self._idf = _compute_idf(self._in_memory_chunks)

    def available_courses(self) -> list[str]:
        return sorted({c.course for c in self._in_memory_chunks if c.course})

    def has_course(self, course: str) -> bool:
        target = course.lower()
        return any(c.course.lower() == target for c in self._in_memory_chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        regulation_year: str | None = None,
        batch: str | None = None,
        status: str | None = "active",
        doc_id: str | None = None,
        course: str | None = None,
        courses: list[str] | None = None,
    ) -> RetrievalResult:
        explicit_courses = [c.strip() for c in (courses or []) if c and c.strip()]
        if explicit_courses:
            allowed_lower = {c.lower() for c in explicit_courses}
            effective_course = explicit_courses[0] if len(explicit_courses) == 1 else None
            detected = None
        else:
            allowed_lower = set()
            detected = detect_course_from_query(query, self.available_courses())
            if detected and not doc_id:
                effective_course = detected
            elif detected and doc_id and course and detected.lower() != course.lower():
                effective_course, doc_id = detected, None
            else:
                effective_course = course

        filtered = [
            c for c in self._in_memory_chunks
            if (not status or c.status == status)
            and (not regulation_year or c.regulation_year == regulation_year)
            and (not batch or c.batch == batch)
            and (not doc_id or c.doc_id == doc_id)
            and (
                (c.course.lower() in allowed_lower)
                if allowed_lower
                else (not effective_course or c.course.lower() == effective_course.lower())
            )
        ]

        if is_exhaustive_folder_query(query) and not doc_id and filtered:
            by_doc: dict[str, list[DocumentChunk]] = {}
            for chunk in filtered:
                by_doc.setdefault(chunk.doc_id, []).append(chunk)
            per_file = [
                _to_retrieved(min(cl, key=lambda ch: (ch.page, ch.chunk_id)), max(self.abstention_threshold, 0.85))
                for cl in sorted(by_doc.values(), key=lambda cl: cl[0].doc_title.lower())
            ]
            return RetrievalResult(
                chunks=per_file,
                abstain=False,
                top_score=per_file[0].score,
                matched_course=effective_course or per_file[0].course,
                exhaustive_files=True,
            )

        if not doc_id and filtered and not is_exhaustive_folder_query(query):
            compact_q = re.sub(r"[\s_\-]+", "", query.lower())
            named_chunks = [
                c for c in filtered
                if (stem := re.sub(r"[\s_\-]+", "", _file_stem(c.doc_title)))
                and len(stem) >= 4
                and re.search(rf"{re.escape(stem)}(?!\d)", compact_q)
            ]
            if named_chunks:
                filtered = named_chunks

        candidates = [
            _to_retrieved(c, s)
            for c in filtered
            if (s := _lexical_score(query, c.text, doc_title=c.doc_title, course=c.course, idf=self._idf)) > 0
        ]

        broad = len(_tokenize(query)) == 0 or bool(_BROAD_QUERY_RE.search(query))
        top_found = max((c.score for c in candidates), default=0.0)
        if filtered and (doc_id or ((effective_course or allowed_lower) and broad)) and top_found < self.abstention_threshold:
            if allowed_lower and len(allowed_lower) > 1:
                # Spread fallback chunks evenly across every selected course checkbox
                by_course: dict[str, list[DocumentChunk]] = {}
                for ch in filtered:
                    by_course.setdefault(ch.course.lower(), []).append(ch)
                picked: list[DocumentChunk] = []
                idx = 0
                course_lists = list(by_course.values())
                while len(picked) < top_k and any(idx < len(cl) for cl in course_lists):
                    for cl in course_lists:
                        if idx < len(cl) and len(picked) < top_k:
                            picked.append(cl[idx])
                    idx += 1
                candidates = [_to_retrieved(ch, max(self.abstention_threshold, 0.35)) for ch in picked]
            else:
                candidates = [_to_retrieved(ch, max(self.abstention_threshold, 0.35)) for ch in filtered[:top_k]]

        candidates.sort(key=lambda c: c.score, reverse=True)
        # Keep diverse, high-signal chunks (avoid near-identical duplicates crowding the context window)
        deduped: list[RetrievedChunk] = []
        seen_signatures: set[tuple[str, int, str]] = set()
        for ch in candidates:
            sig = (ch.doc_id, ch.page, ch.text[:120].lower())
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            deduped.append(ch)
            if len(deduped) >= top_k:
                break
        if doc_id and broad and len(deduped) > 1:
            deduped.sort(key=lambda c: (c.page, c.chunk_id))
        top_chunks = deduped
        top_score = top_chunks[0].score if top_chunks else 0.0
        if not top_chunks or top_score < self.abstention_threshold:
            return RetrievalResult(
                chunks=[],
                abstain=True,
                top_score=top_score,
                matched_course=effective_course,
                abstention_reason=f"Top relevance score ({top_score:.3f}) is below threshold ({self.abstention_threshold:.2f}).",
            )
        return RetrievalResult(
            chunks=top_chunks,
            abstain=False,
            top_score=top_score,
            matched_course=effective_course or top_chunks[0].course,
        )

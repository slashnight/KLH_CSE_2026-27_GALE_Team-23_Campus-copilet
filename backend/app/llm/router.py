"""Multilingual language detector, query intent router, and cross-lingual search helper."""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any

from pydantic import BaseModel

from app.config import get_settings
from app.tools.academic_tools import extract_tool_args_from_query


class IntentLabel(str, Enum):
    RAG_LOOKUP = "rag_lookup"
    TOOL_CALL = "tool_call"
    ABSTAIN = "abstain"


class RouteDecision(BaseModel):
    intent: IntentLabel
    language: str
    normalized_query: str
    confidence: float
    backend: str = "heuristic"
    suggested_tool: str | None = None
    extracted_tool_args: dict[str, Any] | None = None


LANGUAGE_LABELS: dict[str, str] = {
    "en": "English",
    "te": "Telugu script (తెలుగు అక్షరాలలో మాత్రమే రాయండి — write every explanation sentence in Telugu script, keeping only filenames/technical names like Week1.docx or MongoDB in English)",
    "hi": "Hindi Devanagari script (केवल हिन्दी देवनागरी लिपि में लिखें — write every explanation sentence in Hindi script, keeping only filenames/technical names in English)",
    "ta": "Tamil script (தமிழ் எழுத்துக்களில் மட்டுமே எழுதுங்கள் — write every explanation sentence in Tamil script)",
    "kn": "Kannada script (ಕನ್ನಡ ಲಿಪಿಯಲ್ಲಿ ಮಾತ್ರ ಬರೆಯಿರಿ — write every explanation sentence in Kannada script)",
    "ml": "Malayalam script (മലയാളം ലിപിയിൽ മാത്രം എഴുതുക — write every explanation sentence in Malayalam script)",
    "code_mixed": "Code-mixed Tenglish or Hinglish matching the exact language style of the student's question",
    "auto": "the exact same language and script requested by the user",
}

LANGUAGE_EXAMPLES: dict[str, str] = {
    "te": "Example format:\n1. **Week1.docx**: ఈ ఫైల్ OpenAI API ఉపయోగించి మొదటి LLM API కాల్ ఎలా చేయాలో దశలవారీగా వివరిస్తుంది.",
    "hi": "Example format:\n1. **Week1.docx**: यह फ़ाइल OpenAI API का उपयोग करके पहला LLM API कॉल कैसे करें, यह चरण-दर-चरण समझाती है।",
    "ta": "Example format:\n1. **Week1.docx**: இந்த கோப்பு OpenAI API மூலம் முதல் LLM அழைப்பை எவ்வாறு செய்வது என்பதை விளக்குகிறது.",
    "kn": "Example format:\n1. **Week1.docx**: ಈ ಫೈಲ್ OpenAI API ಬಳಸಿ ಮೊದಲ LLM API ಕರೆ ಮಾಡುವ ವಿಧಾನವನ್ನು ವಿವರಿಸುತ್ತದೆ.",
    "ml": "Example format:\n1. **Week1.docx**: ഈ ഫയൽ OpenAI API ഉപയോഗിച്ച് ആദ്യത്തെ LLM കോൾ എങ്ങനെ ചെയ്യാമെന്ന് വിശദീകരിക്കുന്നു.",
    "code_mixed": "Example format:\n1. **Week1.docx**: Ee file OpenAI API use chesi first LLM API call step-by-step ela cheyalo explain chestundi.",
}

_EXPLICIT_LANG_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:\b(?:in|into|to)\s+telugu\b|\btelugu\s+(?:lo|language|script)\b|\bexplain\s+(?:it\s+|this\s+)?telugu\b|తెలుగులో)", re.I), "te"),
    (re.compile(r"(?:\b(?:in|into|to)\s+hindi\b|\bhindi\s+(?:mein|me|language|script)\b|\bexplain\s+(?:it\s+|this\s+)?hindi\b|हिन्दी\s*में|हिंदी\s*में)", re.I), "hi"),
    (re.compile(r"(?:\b(?:in|into|to)\s+tamil\b|\btamil\s+(?:lo|la|language|script)\b|தமிழில்)", re.I), "ta"),
    (re.compile(r"(?:\b(?:in|into|to)\s+kannada\b|\bkannada\s+(?:dalli|language|script)\b|ಕನ್ನಡದಲ್ಲಿ)", re.I), "kn"),
    (re.compile(r"(?:\b(?:in|into|to)\s+malayalam\b|\bmalayalam\s+(?:language|script)\b|മലയാളത്തിൽ)", re.I), "ml"),
    (re.compile(r"\b(?:in\s+)?(?:tenglish|hinglish)\b", re.I), "code_mixed"),
    (re.compile(r"\b(?:in|into|to)\s+english\b", re.I), "en"),
]

_SCRIPT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[\u0C00-\u0C7F]"), "te"),
    (re.compile(r"[\u0900-\u097F]"), "hi"),
    (re.compile(r"[\u0B80-\u0BFF]"), "ta"),
    (re.compile(r"[\u0C80-\u0CFF]"), "kn"),
    (re.compile(r"[\u0D00-\u0D7F]"), "ml"),
]

_CODEMIX_WORDS = {
    "entha", "ela", "cheppandi", "kavali", "undha", "ledu", "eppudu", "lekapothe",
    "bunk", "kottachu", "avtundi", "mariyu", "untundi", "vachina", "enti", "emundi",
    "gurinchi", "cheppu", "ante", "lo", "kitna", "kitne", "kaise", "chahiye", "batao",
    "kya", "hai", "hain", "karo", "milega", "pehle", "andar", "samjhao", "agar",
    "aaj", "bina", "bare", "mein", "bataiye", "samjhaiye",
}

_ABSTAIN_RE = re.compile(
    r"(?:\b(pet|dog|cat|bitcoin|ethereum|crypto|stock\s*price|movie\s*ticket|ipl|cricket|"
    r"weather|pizza|girlfriend|boyfriend|wi-?fi\s*password|helicopter|netflix|drone|"
    r"mess\s*menu|dinner\s*menu)\b|పెంపుడు|కుక్క|పిల్లి|पालतू|ड्रोन|बिल्ली)",
    re.I,
)
_EXAM_RE = re.compile(r"\b(exam\s*(?:slot|date|time|schedule|venue)|timetable)\b", re.I)
_ATTENDANCE_RE = re.compile(
    r"(?:\b(attendance\s*margin|how\s*many\s*classes|bunk|skip\s*classes|attended\s*\d+|"
    r"classes\s*missed|am\s*i\s*eligible)\b|\d+\s*(?:out\s*of|/)\s*\d+|హాజరు\s*మార్జిన్|उपस्थिति\s*मार्जिन)",
    re.I,
)
_CGPA_RE = re.compile(
    r"\b(calculate\s*(?:my\s*)?(?:cgpa|sgpa)|target\s*(?:cgpa|gpa)|required\s*sgpa|cgpa\s*calculate|grade\s*points?\s*[\d,]+)\b",
    re.I,
)

_NORMALIZATION_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"హాజరు|उपस्थिति|attendance", re.I), "attendance percentage minimum 75%"),
    (re.compile(r"కండోనేషన్|छूट|condonation", re.I), "medical condonation 65% to 74.9%"),
    (re.compile(r"డిటైన్|डिटेन|detention|detained", re.I), "below 65% attendance detained re-register"),
    (re.compile(r"రీవాల్యుయేషన్|पुनर्मूल्यांकन|revaluation", re.I), "revaluation 7 working days answer scripts"),
    (re.compile(r"సప్లిమెంటరీ|सप्लीमेंट्री|supply|supplementary", re.I), "supplementary exam registration 10 days"),
    (re.compile(r"హాల్\s*టికెట్|हॉल\s*टिकट|hall\s*ticket", re.I), "hall tickets issued 5 days prior"),
    (re.compile(r"ఆనర్స్|ऑनर्स|honors", re.I), "B.Tech honors 20 additional credits 160 CGPA 8.0"),
    (re.compile(r"మాల్.?ప్రాక్టీస్|नकल|malpractice", re.I), "examination malpractice committee penalty"),
    (re.compile(r"nptel|swayam|mooc", re.I), "NPTEL MOOC 12 credits transfer HoD approval"),
    (re.compile(r"cgpa|sgpa|గ్రేడ్|ग्रेड", re.I), "CGPA calculation 10-point grading scale"),
    (re.compile(r"సిలబస్|पाठ्यक्रम|syllabus|course\s*outcomes|అంశాలు|विषय", re.I), "course syllabus topics outcomes"),
    (re.compile(r"pass|పాస్|minimum\s*marks", re.I), "minimum pass 40% end-semester 50% aggregate"),
    (re.compile(r"సారాంశం|सारांश|summary|summarize", re.I), "summary overview topics"),
    (re.compile(r"నెట్.?వర్క్|नेटवर्क|network", re.I), "computer networks CNNP"),
    (re.compile(r"ఆబ్జెక్ట్|ऑब्जेक्ट|object", re.I), "object oriented programming AOOP"),
]


def detect_language(text: str) -> str:
    for pattern, code in _EXPLICIT_LANG_PATTERNS:
        if pattern.search(text):
            return code
    for pattern, code in _SCRIPT_PATTERNS:
        if pattern.search(text):
            return code
    if set(re.findall(r"[a-z]+", text.lower())) & _CODEMIX_WORDS:
        return "code_mixed"
    return "en"


def language_instruction_name(lang_code: str) -> str:
    return LANGUAGE_LABELS.get(lang_code.lower(), lang_code)


def language_example_hint(lang_code: str) -> str:
    return LANGUAGE_EXAMPLES.get(lang_code.lower(), "")


def normalize_query_heuristic(query: str, language: str) -> str:
    if language == "en":
        return query.strip()
    hints = [hint for pattern, hint in _NORMALIZATION_HINTS if pattern.search(query)]
    codes = re.findall(r"\b\d{2}[A-Z]{2}\d{4}[A-Z]?\b", query.upper())
    return " ".join([query.strip(), *codes, *hints])


def translate_query_with_tokens(
    query: str, language: str, llm_client: Any | None = None, trace_id: str | None = None
) -> tuple[str, int, int, float]:
    """Translate pure Indic script queries into English search terms and return (query, prompt_tokens, completion_tokens, cost_usd)."""
    heuristic_norm = normalize_query_heuristic(query, language)
    has_ascii_keywords = bool(re.search(r"[A-Za-z]{3,}", heuristic_norm))
    if language == "en" or not any(ord(ch) > 127 for ch in query) or has_ascii_keywords or llm_client is None or get_settings().app_env == "test":
        return heuristic_norm, 0, 0, 0.0
    try:
        resp = llm_client.generate(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Translate the student's multilingual question into concise English search keywords "
                        "preserving all course names (AOOP, CNNP, CIS, GEN AI, GALE), file names (Session 1, Week 2, CN-Skill-1), "
                        'and course codes. Return ONLY JSON: {"english_query": "..."}.'
                    ),
                },
                {"role": "user", "content": query},
            ],
            temperature=0.0,
            top_p=1.0,
            max_tokens=80,
            response_format={"type": "json_object"},
            request_id=f"{trace_id}-translate" if trace_id else None,
        )
        m = re.search(r"\{.*\}", resp.content, re.S)
        if m:
            en_q = str(json.loads(m.group(0)).get("english_query", "")).strip()
            if en_q:
                return f"{en_q} {heuristic_norm}".strip(), resp.prompt_tokens, resp.completion_tokens, resp.estimated_cost_usd
        return heuristic_norm, resp.prompt_tokens, resp.completion_tokens, resp.estimated_cost_usd
    except Exception:
        return heuristic_norm, 0, 0, 0.0


def detect_suggested_tool(query: str) -> tuple[str | None, dict[str, Any] | None]:
    for rx, name in ((_ATTENDANCE_RE, "check_attendance_eligibility"), (_CGPA_RE, "calculate_cgpa_target"), (_EXAM_RE, "get_exam_schedule")):
        if rx.search(query):
            return name, extract_tool_args_from_query(name, query)
    return None, None


class QueryRouter:
    def __init__(self, llm_client: Any | None = None) -> None:
        self.llm_client = llm_client

    def route(self, query: str) -> RouteDecision:
        lang = detect_language(query)
        norm_q = normalize_query_heuristic(query, lang)
        if _ABSTAIN_RE.search(query):
            return RouteDecision(intent=IntentLabel.ABSTAIN, language=lang, normalized_query=norm_q, confidence=0.93)
        tool_name, tool_args = detect_suggested_tool(query)
        if tool_name is not None:
            return RouteDecision(
                intent=IntentLabel.TOOL_CALL,
                language=lang,
                normalized_query=norm_q,
                confidence=0.88,
                suggested_tool=tool_name,
                extracted_tool_args=tool_args,
            )
        return RouteDecision(intent=IntentLabel.RAG_LOOKUP, language=lang, normalized_query=norm_q, confidence=0.84)

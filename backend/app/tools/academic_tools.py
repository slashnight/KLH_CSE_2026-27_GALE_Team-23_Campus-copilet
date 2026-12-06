"""Deterministic allow-listed academic calculators with Pydantic schemas and NL argument parsing."""

from __future__ import annotations

import math
import re
from typing import Any, Callable

from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import get_settings


class CourseGrade(BaseModel):
    course_code: str = Field(..., min_length=3, max_length=20)
    credits: float = Field(..., gt=0, le=12)
    grade_point: float = Field(..., ge=0.0, le=10.0)


class CalculateCGPATargetInput(BaseModel):
    current_cgpa: float | None = Field(default=None, ge=0.0, le=10.0)
    completed_credits: float | None = Field(default=None, gt=0, le=300)
    target_cgpa: float | None = Field(default=None, ge=0.0, le=10.0)
    remaining_credits: float | None = Field(default=None, gt=0, le=200)
    courses: list[CourseGrade] | None = Field(default=None, min_length=1, max_length=60)

    @model_validator(mode="after")
    def validate_mode(self) -> "CalculateCGPATargetInput":
        has_target = all(v is not None for v in (self.current_cgpa, self.completed_credits, self.target_cgpa, self.remaining_credits))
        if not has_target and not self.courses:
            raise ValueError("Provide either (current_cgpa, completed_credits, target_cgpa, remaining_credits) or courses.")
        return self


class CalculateCGPATargetResult(BaseModel):
    mode: str
    current_cgpa: float | None = None
    target_cgpa: float | None = None
    required_sgpa: float | None = None
    achievable: bool = True
    cgpa: float | None = None
    total_credits: float
    total_weighted_points: float | None = None
    course_count: int | None = None
    summary: str


class AttendanceEligibilityInput(BaseModel):
    attended_classes: int = Field(..., ge=0)
    total_classes: int = Field(..., gt=0)
    required_percentage: float = Field(default=75.0, ge=50.0, le=100.0)
    condonation_floor: float = Field(default=65.0, ge=0.0, le=100.0)

    @field_validator("attended_classes")
    @classmethod
    def attended_cannot_exceed_total(cls, v: int, info: Any) -> int:
        total = info.data.get("total_classes")
        if total is not None and v > total:
            raise ValueError("attended_classes cannot exceed total_classes")
        return v


class AttendanceEligibilityResult(BaseModel):
    current_percentage: float
    required_percentage: float
    condonation_floor: float
    status: str
    classes_can_miss: int
    classes_needed_to_recover: int
    summary: str


class ExamScheduleInput(BaseModel):
    course_code: str = Field(..., min_length=3, max_length=20)
    semester: str = Field(default="Even 2025-26")


class ExamScheduleResult(BaseModel):
    found: bool
    course_code: str
    semester: str
    course_title: str | None = None
    exam_date: str | None = None
    session: str | None = None
    venue: str | None = None
    note: str | None = None


_DEFAULT_EXAM_SCHEDULES: dict[str, dict[str, str]] = {
    "25CS2207E": {"course_title": "Generative AI & LLM Engineering (GALE)", "exam_date": "2026-05-12", "session": "FN (09:30 AM - 12:30 PM)", "venue": "R&D Block - Hall 302"},
    "25CS2104R": {"course_title": "Operating Systems", "exam_date": "2026-05-15", "session": "AN (01:30 PM - 04:30 PM)", "venue": "C-Block - Hall 105"},
    "25EC1101": {"course_title": "Digital Logic Design", "exam_date": "2026-05-18", "session": "FN (09:30 AM - 12:30 PM)", "venue": "M-Block - Hall 204"},
    "25CS3102E": {"course_title": "Distributed Systems & Cloud Security", "exam_date": "2026-05-20", "session": "FN (09:30 AM - 12:30 PM)", "venue": "R&D Block - Hall 210"},
}
_COURSE_CODE_RE = re.compile(r"\b(\d{2}[A-Z]{2}\d{4}[A-Z]?)\b", re.I)
_MONGO_EXAM_COL: Any | None = None
_MONGO_EXAM_CHECKED: bool = False


def _get_exam_collection() -> Any | None:
    global _MONGO_EXAM_COL, _MONGO_EXAM_CHECKED
    settings = get_settings()
    if settings.app_env == "test" or not settings.mongodb_uri:
        return None
    if _MONGO_EXAM_CHECKED:
        return _MONGO_EXAM_COL
    _MONGO_EXAM_CHECKED = True
    try:
        from pymongo import MongoClient

        client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=800)
        client.admin.command("ping")
        _MONGO_EXAM_COL = client[settings.mongodb_db]["exam_schedules"]
    except Exception:
        _MONGO_EXAM_COL = None
    return _MONGO_EXAM_COL


def calculate_cgpa_target(payload: CalculateCGPATargetInput) -> CalculateCGPATargetResult:
    if payload.courses:
        total_credits = sum(c.credits for c in payload.courses)
        total_weighted = sum(c.credits * c.grade_point for c in payload.courses)
        cgpa = round(total_weighted / total_credits, 2)
        return CalculateCGPATargetResult(
            mode="weighted_cgpa",
            cgpa=cgpa,
            total_credits=round(total_credits, 2),
            total_weighted_points=round(total_weighted, 2),
            course_count=len(payload.courses),
            summary=f"Weighted CGPA across {len(payload.courses)} courses ({total_credits:g} credits) is {cgpa:.2f}/10.00.",
        )

    assert payload.current_cgpa is not None and payload.completed_credits is not None and payload.target_cgpa is not None and payload.remaining_credits is not None
    total_credits = payload.completed_credits + payload.remaining_credits
    required_sgpa = round((payload.target_cgpa * total_credits - payload.current_cgpa * payload.completed_credits) / payload.remaining_credits, 2)
    achievable = 0.0 <= required_sgpa <= 10.0
    if required_sgpa <= 0.0:
        required_sgpa, achievable = 0.0, True
        summary = f"Target CGPA {payload.target_cgpa:.2f} is already secured with your current CGPA {payload.current_cgpa:.2f} over {payload.completed_credits:g} credits."
    elif achievable:
        summary = f"To reach a {payload.target_cgpa:.2f} CGPA (from {payload.current_cgpa:.2f} over {payload.completed_credits:g} credits), you need an average SGPA of {required_sgpa:.2f} across the remaining {payload.remaining_credits:g} credits."
    else:
        summary = f"Target CGPA {payload.target_cgpa:.2f} is not mathematically achievable on a 10.0 scale (requires {required_sgpa:.2f} SGPA across {payload.remaining_credits:g} remaining credits)."

    return CalculateCGPATargetResult(
        mode="target_sgpa",
        current_cgpa=payload.current_cgpa,
        target_cgpa=payload.target_cgpa,
        required_sgpa=required_sgpa,
        achievable=achievable,
        total_credits=round(total_credits, 2),
        summary=summary,
    )


def check_attendance_eligibility(payload: AttendanceEligibilityInput) -> AttendanceEligibilityResult:
    attended, total = payload.attended_classes, payload.total_classes
    req = payload.required_percentage / 100.0
    pct = round((attended / total) * 100.0, 2)
    if pct >= payload.required_percentage:
        can_miss = max(0, math.floor((attended / req) - total))
        return AttendanceEligibilityResult(
            current_percentage=pct,
            required_percentage=payload.required_percentage,
            condonation_floor=payload.condonation_floor,
            status="eligible",
            classes_can_miss=can_miss,
            classes_needed_to_recover=0,
            summary=f"Attendance is {pct:.2f}% ({attended}/{total}) — ELIGIBLE (>= {payload.required_percentage:g}%). You can miss up to {can_miss} more class(es).",
        )
    needed = max(1, math.ceil(((req * total) - attended) / (1.0 - req))) if req < 1.0 else total - attended
    status = "condonation_zone" if pct >= payload.condonation_floor else "detained"
    label = "CONDONATION ZONE (medical certificate + fee required)" if status == "condonation_zone" else "DETAINED (< 65%)"
    return AttendanceEligibilityResult(
        current_percentage=pct,
        required_percentage=payload.required_percentage,
        condonation_floor=payload.condonation_floor,
        status=status,
        classes_can_miss=0,
        classes_needed_to_recover=needed,
        summary=f"Attendance is {pct:.2f}% ({attended}/{total}) — {label}. Attend {needed} consecutive class(es) to reach {payload.required_percentage:g}%.",
    )


def get_exam_schedule(payload: ExamScheduleInput) -> ExamScheduleResult:
    code = payload.course_code.strip().upper()
    record = None
    col = _get_exam_collection()
    if col is not None:
        try:
            doc = col.find_one({"course_code": code, "semester": payload.semester})
            if doc:
                record = {k: str(doc.get(k, "")) for k in ("course_title", "exam_date", "session", "venue")}
        except Exception:
            pass
    record = record or _DEFAULT_EXAM_SCHEDULES.get(code)
    if not record:
        return ExamScheduleResult(found=False, course_code=code, semester=payload.semester, note=f"Course code {code} was not found in the active {payload.semester} exam schedule. Verify with KLH Exam Cell.")
    return ExamScheduleResult(found=True, course_code=code, semester=payload.semester, **record)


ALLOW_LISTED_TOOLS: dict[str, tuple[type[BaseModel], Callable[[Any], BaseModel]]] = {
    "calculate_cgpa_target": (CalculateCGPATargetInput, calculate_cgpa_target),
    "check_attendance_eligibility": (AttendanceEligibilityInput, check_attendance_eligibility),
    "get_exam_schedule": (ExamScheduleInput, get_exam_schedule),
}


def extract_tool_args_from_query(tool_name: str, query: str) -> dict[str, Any] | None:
    if tool_name == "get_exam_schedule":
        m = _COURSE_CODE_RE.search(query)
        return {"course_code": m.group(1).upper()} if m else None

    if tool_name == "check_attendance_eligibility":
        m = re.search(r"(\d+)\s*(?:out\s*of|/)\s*(\d+)", query, re.I)
        if m and 0 <= int(m.group(1)) <= int(m.group(2)) and int(m.group(2)) > 0:
            return {"attended_classes": int(m.group(1)), "total_classes": int(m.group(2))}
        m_rev = re.search(r"(\d+)\s*(?:classes\s*lo|క్లాసులలో|में\s*से|total\s*classes)[^\d]{0,15}(\d+)", query, re.I)
        if m_rev and 0 <= int(m_rev.group(2)) <= int(m_rev.group(1)) and int(m_rev.group(1)) > 0:
            return {"attended_classes": int(m_rev.group(2)), "total_classes": int(m_rev.group(1))}
        return None

    if tool_name == "calculate_cgpa_target":
        cur = re.search(r"(?:current|present|my)\s*(?:cgpa|gpa)?\s*(?:is|of|:|=)?\s*(\d+(?:\.\d+)?)", query, re.I)
        tgt = re.search(r"(?:target|goal|reach|want)\s*(?:cgpa|gpa)?\s*(?:is|of|:|=)?\s*(\d+(?:\.\d+)?)", query, re.I)
        comp = re.search(r"(?:completed|finished|over|done)\s*(\d+(?:\.\d+)?)\s*credits?", query, re.I) or re.search(r"(\d+(?:\.\d+)?)\s*(?:completed|done)\s*credits?", query, re.I)
        rem = re.search(r"(?:remaining|left|next)\s*(\d+(?:\.\d+)?)\s*credits?", query, re.I) or re.search(r"(\d+(?:\.\d+)?)\s*(?:remaining|left)\s*credits?", query, re.I)
        if cur and tgt and comp and rem:
            return {
                "current_cgpa": float(cur.group(1)),
                "completed_credits": float(comp.group(1)),
                "target_cgpa": float(tgt.group(1)),
                "remaining_credits": float(rem.group(1)),
            }
        cr_m = re.search(r"credits?\s*[:=]?\s*([\d.,\s]+)", query, re.I)
        gp_m = re.search(r"grade\s*points?\s*[:=]?\s*([\d.,\s]+)", query, re.I)
        if cr_m and gp_m:
            crs = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", cr_m.group(1))]
            gps = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", gp_m.group(1))]
            if crs and len(crs) == len(gps):
                return {"courses": [{"course_code": f"COURSE{i+1}", "credits": c, "grade_point": g} for i, (c, g) in enumerate(zip(crs, gps))]}
    return None


def execute_allow_listed_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if tool_name not in ALLOW_LISTED_TOOLS:
        raise ValueError(f"Tool '{tool_name}' is not allow-listed.")
    schema_cls, fn = ALLOW_LISTED_TOOLS[tool_name]
    return fn(schema_cls(**arguments)).model_dump()

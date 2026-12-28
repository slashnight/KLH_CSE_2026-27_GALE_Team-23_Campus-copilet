"""MCP-style live connectors for KLH Academic Calendars, ACM KLH Events, and KL University ERP.

Uses only Python stdlib (urllib + html.parser) so no extra pip dependencies are required.
Never bypasses authentication or CAPTCHAs on login-gated portals like newerp.kluniversity.in.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
import urllib.error
import urllib.request
from datetime import date, datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

from pydantic import BaseModel, Field

from app.config import get_settings

ACADEMIC_CALENDAR_URL = "https://klh.edu.in/academic-calendars/"
ACM_EVENTS_URL = "https://www.acmklh.com/events.html"
ACM_EVENTS_DATA_URL = "https://www.acmklh.com/assets/data.js"
KLU_ERP_URL = "https://newerp.kluniversity.in/"

_CACHE_TTL_SECONDS = 300.0
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


class MCPToolResult(BaseModel):
    tool_name: str
    source_name: str
    source_url: str
    ok: bool = True
    requires_auth: bool = False
    cached: bool = False
    filters_applied: dict[str, Any] = Field(default_factory=dict)
    content: str = ""
    links: list[dict[str, str]] = Field(default_factory=list)
    error: str | None = None


_FILTER_STOPWORDS = {
    "what", "when", "where", "which", "who", "how", "why", "about", "tell",
    "give", "show", "list", "from", "with", "that", "this", "have", "your",
    "our", "their", "was", "were", "has", "had", "did", "been", "being", "also",
    "the", "and", "for", "are", "can", "you", "does", "please", "find", "any",
    "all", "college", "campus", "university", "klh", "klu", "page", "site",
    "website", "link", "links", "check", "open", "read", "using", "there",
    "more", "than", "into", "over", "each", "every", "some", "many",
}


def extract_mcp_filters(query: str) -> dict[str, Any]:
    """Extract structured website filters (year, semester, program, event_type, timeframe, topics, keywords)."""
    filters: dict[str, Any] = {}
    q_low = query.lower()

    yr_range = re.search(r"\b(20\d{2})\s*[-–/]\s*(\d{2,4})\b", query)
    if yr_range:
        filters["year"] = f"{yr_range.group(1)}-{yr_range.group(2)[-2:]}"
    else:
        yr = re.search(r"\b(20\d{2})\b", query)
        if yr:
            filters["year"] = yr.group(1)

    for sem in ("even", "odd", "summer"):
        if re.search(rf"\b{sem}\b", q_low):
            filters["semester"] = sem
            break

    for prog in ("b.tech", "btech", "m.tech", "mtech", "mba", "bba", "bca", "mca", "phd", "ug", "pg"):
        if re.search(rf"\b{re.escape(prog)}\b", q_low):
            filters["program"] = prog.replace(".", "")
            break

    event_types = [
        et for et in ("hackathon", "workshop", "talk", "seminar", "webinar", "outreach", "competition", "contest", "fest")
        if re.search(rf"\b{et}s?\b", q_low)
    ]
    if event_types:
        filters["event_type"] = event_types

    for tf in ("ongoing", "live", "active", "upcoming", "past", "previous", "completed", "today", "recent", "latest", "current"):
        if re.search(rf"\b{tf}\b", q_low):
            filters["timeframe"] = tf
            break

    erp_topics = [
        kw for kw in ("timetable", "sports", "attendance", "results", "fees", "exam")
        if re.search(rf"\b{kw}s?\b", q_low)
    ]
    if re.search(r"\btime\s*table\b", q_low) and "timetable" not in erp_topics:
        erp_topics.append("timetable")
    if re.search(r"\bfee\b", q_low) and "fees" not in erp_topics:
        erp_topics.append("fees")
    if erp_topics:
        filters["topics"] = erp_topics

    keywords = sorted({
        t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query)
        if t.lower() not in _FILTER_STOPWORDS
    })[:8]
    if keywords:
        filters["keywords"] = keywords
    return filters


class _ReadableHTMLParser(HTMLParser):
    """Lightweight HTML -> clean text + link extractor (skips script/style/noscript)."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "nav", "header", "footer"}
    _BLOCK_TAGS = {"p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._text_parts: list[str] = []
        self._current_href: str | None = None
        self._current_link_text: list[str] = []
        self.links: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t in self._BLOCK_TAGS:
            self._text_parts.append("\n")
        if t == "a":
            href = dict(attrs).get("href")
            if href:
                self._current_href = href.strip()
                self._current_link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if t in self._BLOCK_TAGS:
            self._text_parts.append("\n")
        if t == "a" and self._current_href:
            label = re.sub(r"\s+", " ", "".join(self._current_link_text)).strip()
            if label or self._current_href.lower().endswith(".pdf"):
                self.links.append({"label": label or self._current_href, "href": self._current_href})
            self._current_href = None
            self._current_link_text = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if data:
            self._text_parts.append(data)
            if self._current_href is not None:
                self._current_link_text.append(data)

    def get_text(self) -> str:
        raw = "".join(self._text_parts)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        clean = [ln for ln in lines if ln]
        return "\n".join(clean)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every HTTP redirect target against SSRF/private-IP rules."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        if not _is_safe_public_url(newurl):
            raise urllib.error.HTTPError(newurl, 403, "Blocked unsafe redirect target", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_html(url: str, timeout: float = 20.0) -> tuple[str, str]:
    """Fetch a public webpage safely (re-validating redirects) and return (final_url, html_text)."""
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "text/html,*/*"})
    with opener.open(req, timeout=timeout) as resp:
        final_url = str(resp.geturl() or url)
        charset = resp.headers.get_content_charset() or "utf-8"
        body = resp.read(512_000).decode(charset, errors="replace")
    return final_url, body


def _filter_relevant_lines(text: str, query: str, max_chars: int = 2400) -> str:
    if not text:
        return ""
    lines = text.splitlines()
    tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query)}
    stop = {
        "what", "when", "where", "which", "about", "tell", "give", "show", "list",
        "from", "with", "that", "this", "have", "your", "college", "campus",
        "university", "klh", "klu",
    }
    keywords = tokens - stop
    if not keywords:
        return "\n".join(lines)[:max_chars]

    scored: list[tuple[int, int, str]] = []
    for idx, ln in enumerate(lines):
        low = ln.lower()
        hits = sum(1 for kw in keywords if kw in low)
        if hits:
            scored.append((hits, -idx, ln))
    if not scored:
        return "\n".join(lines)[:max_chars]

    scored.sort(reverse=True)
    chosen_indices: set[int] = set()
    for _, neg_idx, _ in scored[:25]:
        i = -neg_idx
        for neighbor in range(max(0, i - 1), min(len(lines), i + 2)):
            chosen_indices.add(neighbor)
    ordered = [lines[i] for i in sorted(chosen_indices)]
    return "\n".join(ordered)[:max_chars]


def _get_cached_page(cache_key: str, url: str) -> tuple[str, list[dict[str, str]], bool]:
    now = time.time()
    hit = _CACHE.get(cache_key)
    if hit and (now - hit[0]) < _CACHE_TTL_SECONDS:
        return str(hit[1]["text"]), list(hit[1]["links"]), True

    final_url, html = _fetch_html(url)
    parser = _ReadableHTMLParser()
    parser.feed(html)
    text = parser.get_text()
    resolved_links = [
        {"label": lnk["label"], "href": urljoin(final_url, lnk["href"])}
        for lnk in parser.links
    ]
    _CACHE[cache_key] = (now, {"text": text, "links": resolved_links})
    return text, resolved_links, False


def _fetch_academic_calendars(arguments: dict[str, Any]) -> MCPToolResult:
    query = str(arguments.get("query", "")).strip()
    extracted = extract_mcp_filters(query) if query else {}
    year_filter = str(arguments.get("year") or extracted.get("year") or "").strip()
    semester_filter = str(arguments.get("semester") or extracted.get("semester") or "").strip()
    program_filter = str(arguments.get("program") or extracted.get("program") or "").strip()
    applied = {k: v for k, v in {"year": year_filter, "semester": semester_filter, "program": program_filter}.items() if v}

    if get_settings().app_env == "test":
        return MCPToolResult(
            tool_name="fetch_academic_calendars",
            source_name="KLH Academic Calendars",
            source_url=ACADEMIC_CALENDAR_URL,
            filters_applied=applied,
            content=f"Academic calendar connector ready (filters={applied or 'none'}; live fetch skipped in test mode).",
            links=[{"label": "KLH Academic Calendars", "href": ACADEMIC_CALENDAR_URL}],
        )
    try:
        text, links, cached = _get_cached_page("academic_calendars", ACADEMIC_CALENDAR_URL)
        pdf_links = [
            lnk for lnk in links
            if ".pdf" in lnk["href"].lower() or "calendar" in lnk["label"].lower()
        ]
        if year_filter:
            yr_token = year_filter.split("-")[0]
            yr_pdfs = [lnk for lnk in pdf_links if year_filter.lower() in (lnk["label"] + " " + lnk["href"]).lower() or yr_token in (lnk["label"] + " " + lnk["href"])]
            if yr_pdfs:
                pdf_links = yr_pdfs
        if semester_filter:
            sem_pdfs = [lnk for lnk in pdf_links if semester_filter.lower() in (lnk["label"] + " " + lnk["href"]).lower()]
            if sem_pdfs:
                pdf_links = sem_pdfs
        if program_filter:
            prog_pdfs = [lnk for lnk in pdf_links if program_filter.lower() in re.sub(r"[^a-z0-9]+", "", (lnk["label"] + " " + lnk["href"]).lower())]
            if prog_pdfs:
                pdf_links = prog_pdfs
        pdf_links = pdf_links[:15]
        filter_terms = " ".join(str(v) for v in applied.values())
        snippet = _filter_relevant_lines(
            text,
            f"{query} {filter_terms} academic calendar".strip(),
            max_chars=1200,
        )
        links_text = "\n".join(f"- {lnk['label']}: {lnk['href']}" for lnk in pdf_links[:10])
        filter_banner = f"Applied Filters: {applied}\n" if applied else ""
        combined = f"{filter_banner}Academic Calendar Page Content:\n{snippet}"
        if links_text:
            combined += f"\n\nFiltered Calendar Links:\n{links_text}"
        return MCPToolResult(
            tool_name="fetch_academic_calendars",
            source_name="KLH Academic Calendars",
            source_url=ACADEMIC_CALENDAR_URL,
            cached=cached,
            filters_applied=applied,
            content=combined[:1900],
            links=pdf_links,
        )
    except Exception as exc:
        return MCPToolResult(
            tool_name="fetch_academic_calendars",
            source_name="KLH Academic Calendars",
            source_url=ACADEMIC_CALENDAR_URL,
            ok=False,
            filters_applied=applied,
            content=f"Could not fetch live academic calendars right now ({exc}). Visit {ACADEMIC_CALENDAR_URL} directly.",
            error=str(exc),
        )


def _parse_acm_events_js(js_text: str) -> list[dict[str, Any]]:
    """Extract structured events from acmklh.com/assets/data.js (`const EVENTS = [...]`)."""
    m = re.search(r"const\s+EVENTS\s*=\s*\[(.*?)\n\];", js_text, re.S)
    if not m:
        return []
    block = m.group(1)
    today = date.today()
    events: list[dict[str, Any]] = []
    # Split on top-level event object starts (`  { id: ...`)
    raw_objs = re.split(r"\n\s*\{\s*(?=id\s*:)", block)
    for obj in raw_objs:
        id_m = re.search(r"id\s*:\s*['\"]([^'\"]+)['\"]", obj)
        title_m = re.search(r"title\s*:\s*['\"]((?:\\.|[^'\"])*)['\"]", obj)
        start_m = re.search(r"start\s*:\s*['\"](\d{4}-\d{2}-\d{2})", obj)
        if not (id_m and title_m and start_m):
            continue
        end_m = re.search(r"end\s*:\s*['\"](\d{4}-\d{2}-\d{2})", obj)
        type_m = re.search(r"type\s*:\s*['\"]([^'\"]+)['\"]", obj)
        venue_m = re.search(r"venue\s*:\s*['\"]((?:\\.|[^'\"])*)['\"]", obj)
        att_m = re.search(r"attendance\s*:\s*['\"]([^'\"]+)['\"]", obj)
        start_dt = datetime.strptime(start_m.group(1), "%Y-%m-%d").date()
        end_dt = datetime.strptime(end_m.group(1), "%Y-%m-%d").date() if end_m else start_dt
        if end_dt < today:
            status = "past"
        elif start_dt <= today <= end_dt:
            status = "ongoing"
        else:
            status = "upcoming"
        title = title_m.group(1).replace("\\'", "'").replace('\\"', '"').strip()
        venue = venue_m.group(1).replace("\\'", "'").replace('\\"', '"').strip() if venue_m else ""
        ev_type = type_m.group(1).strip() if type_m else "Event"
        att = att_m.group(1).strip() if att_m else ""
        date_str = start_m.group(1) if not end_m or end_m.group(1) == start_m.group(1) else f"{start_m.group(1)} to {end_m.group(1)}"
        events.append({
            "id": id_m.group(1).strip(),
            "title": title,
            "date": date_str,
            "year": start_m.group(1)[:4],
            "type": ev_type,
            "venue": venue,
            "attendance": att,
            "status": status,
            "url": f"{ACM_EVENTS_URL}#{id_m.group(1).strip()}",
        })
    return events


def _get_cached_acm_events() -> tuple[list[dict[str, Any]], bool]:
    now = time.time()
    hit = _CACHE.get("acm_events_data")
    if hit and (now - hit[0]) < _CACHE_TTL_SECONDS:
        return list(hit[1]["events"]), True
    _, js_text = _fetch_html(ACM_EVENTS_DATA_URL, timeout=15.0)
    events = _parse_acm_events_js(js_text)
    _CACHE["acm_events_data"] = (now, {"events": events})
    return events, False


def _fetch_campus_events(arguments: dict[str, Any]) -> MCPToolResult:
    query = str(arguments.get("query", "")).strip()
    extracted = extract_mcp_filters(query) if query else {}
    event_types = arguments.get("event_type") or extracted.get("event_type") or []
    if isinstance(event_types, str):
        event_types = [event_types]
    timeframe = str(arguments.get("timeframe") or extracted.get("timeframe") or "").strip().lower()
    if timeframe in {"previous", "completed"}:
        timeframe = "past"
    elif timeframe in {"live", "active", "present", "current"}:
        timeframe = "ongoing"
    year_filter = str(arguments.get("year") or extracted.get("year") or "").strip()
    keywords = [k for k in (extracted.get("keywords") or []) if k not in {"past", "ongoing", "upcoming", "event", "events", "acm", "list"}]

    timeframes_checked = [timeframe] if timeframe in {"past", "ongoing", "upcoming"} else ["upcoming", "ongoing", "past"]
    applied = {
        k: v for k, v in {
            "event_type": event_types,
            "timeframe": timeframe or "all (past, ongoing, upcoming)",
            "timeframes_checked": timeframes_checked,
            "year": year_filter,
        }.items() if v
    }

    if get_settings().app_env == "test":
        return MCPToolResult(
            tool_name="fetch_campus_events",
            source_name="ACM KLH Events",
            source_url=ACM_EVENTS_URL,
            filters_applied=applied,
            content=f"ACM KLH events connector ready (checked={timeframes_checked}, filters={applied}; live fetch skipped in test mode).",
            links=[{"label": "ACM KLH Events", "href": ACM_EVENTS_URL}],
        )
    try:
        all_events, cached = _get_cached_acm_events()
        if all_events:
            filtered = [e for e in all_events if e["status"] in timeframes_checked]
            if year_filter:
                yr_tok = year_filter.split("-")[0]
                filtered = [e for e in filtered if e["year"] == yr_tok]
            if event_types:
                et_lower = [et.lower() for et in event_types]
                matched_et = [
                    e for e in filtered
                    if any(et in e["type"].lower() or et in e["title"].lower() for et in et_lower)
                ]
                if matched_et:
                    filtered = matched_et
            if keywords:
                kw_match = [
                    e for e in filtered
                    if any(kw in (e["title"] + " " + e["type"] + " " + e["venue"]).lower() for kw in keywords)
                ]
                if kw_match:
                    filtered = kw_match

            filtered.sort(key=lambda e: e["date"], reverse=(timeframe == "past"))
            lines = []
            for i, e in enumerate(filtered, start=1):
                meta = [e["date"], e["type"], e["status"].upper()]
                if e["venue"]:
                    meta.append(e["venue"])
                if e["attendance"]:
                    meta.append(f"{e['attendance']} attendees")
                lines.append(f"{i}. {e['title']} ({' | '.join(meta)})")

            counts = {
                st: sum(1 for e in all_events if e["status"] == st)
                for st in ("upcoming", "ongoing", "past")
            }
            header = (
                f"ACM KLH Bachupally Events — Total in database: {len(all_events)} "
                f"(Upcoming: {counts['upcoming']}, Ongoing: {counts['ongoing']}, Past: {counts['past']}). "
                f"Showing {len(filtered)} matching event(s) for filters {applied}:\n"
            )
            body = "\n".join(lines) if lines else "No events match the requested filters."
            links = [{"label": e["title"], "href": e["url"]} for e in filtered[:15]]
            return MCPToolResult(
                tool_name="fetch_campus_events",
                source_name="ACM KLH Events",
                source_url=ACM_EVENTS_URL,
                cached=cached,
                filters_applied=applied,
                content=(header + body)[:4000],
                links=links,
            )

        # Fallback if assets/data.js structure changes
        text, links, cached = _get_cached_page("acm_events", ACM_EVENTS_URL)
        snippet = _filter_relevant_lines(text, query, max_chars=1200)
        return MCPToolResult(
            tool_name="fetch_campus_events",
            source_name="ACM KLH Events",
            source_url=ACM_EVENTS_URL,
            cached=cached,
            filters_applied=applied,
            content=f"ACM KLH Events Page ({ACM_EVENTS_URL}):\n{snippet}"[:1800],
            links=links[:10],
        )
    except Exception as exc:
        return MCPToolResult(
            tool_name="fetch_campus_events",
            source_name="ACM KLH Events",
            source_url=ACM_EVENTS_URL,
            ok=False,
            filters_applied=applied,
            content=f"Could not fetch live ACM KLH events right now ({exc}). Visit {ACM_EVENTS_URL} directly.",
            error=str(exc),
        )


def _fetch_klu_erp_portal(arguments: dict[str, Any]) -> MCPToolResult:
    topics = arguments.get("topics") or []
    if isinstance(topics, str):
        topics = [topics]
    topic = str(arguments.get("topic") or (", ".join(topics) if topics else "general")).strip() or "general"
    applied = {"topics": topics or ([topic] if topic != "general" else [])}
    applied = {k: v for k, v in applied.items() if v}
    base_note = (
        f"KL University ERP Portal ({KLU_ERP_URL}) hosts personal/authenticated campus services including "
        "daily college timetable, student attendance, sports registrations, exam results, exam timings/hall tickets, "
        "and fee payments. Personal records require signing in with your university credentials on the ERP portal "
        "(this copilot does not bypass login or CAPTCHA checks)."
    )
    if get_settings().app_env == "test":
        return MCPToolResult(
            tool_name="fetch_klu_erp_portal",
            source_name="KL University ERP",
            source_url=KLU_ERP_URL,
            requires_auth=True,
            filters_applied=applied,
            content=f"{base_note} (Requested topic: {topic})",
            links=[{"label": "KL University ERP Login", "href": KLU_ERP_URL}],
        )
    try:
        text, links, cached = _get_cached_page("klu_erp", KLU_ERP_URL)
        lowered = text.lower()
        is_login_gated = any(k in lowered for k in ("password", "sign in", "login", "captcha", "user name", "username"))
        snippet = text[:800] if text else ""
        content = base_note
        if snippet and not is_login_gated:
            content += f"\n\nPublic Portal Content:\n{snippet}"
        elif snippet:
            content += f"\n\nPortal Status: Reachable (login required for personal {topic} records)."
        return MCPToolResult(
            tool_name="fetch_klu_erp_portal",
            source_name="KL University ERP",
            source_url=KLU_ERP_URL,
            requires_auth=is_login_gated,
            cached=cached,
            filters_applied=applied,
            content=content[:2600],
            links=[{"label": "Open KL University ERP", "href": KLU_ERP_URL}] + links[:5],
        )
    except Exception as exc:
        return MCPToolResult(
            tool_name="fetch_klu_erp_portal",
            source_name="KL University ERP",
            source_url=KLU_ERP_URL,
            ok=False,
            requires_auth=True,
            filters_applied=applied,
            content=f"{base_note}\n(Live portal check failed: {exc})",
            links=[{"label": "Open KL University ERP", "href": KLU_ERP_URL}],
            error=str(exc),
        )


def _is_safe_public_url(url: str) -> bool:
    """Allow only public http(s) URLs (block localhost, loopback, link-local, and private IP ranges)."""
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        host = parsed.hostname.lower().strip("[]")
        if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
            return False
        try:
            ip = ipaddress.ip_address(host)
            return ip.is_global
        except ValueError:
            # Resolve ALL addresses and fail closed to block DNS rebinding / dual-record SSRF
            try:
                infos = socket.getaddrinfo(host, None)
                if not infos:
                    return False
                return all(ipaddress.ip_address(info[4][0]).is_global for info in infos)
            except Exception:
                return False
    except Exception:
        return False


def _fetch_custom_url(arguments: dict[str, Any]) -> MCPToolResult:
    """Fetch and smart-filter ANY user-provided public URL strictly to the question's requirements."""
    url = str(arguments.get("url", "")).strip()
    query = str(arguments.get("query", "")).strip()
    extracted = extract_mcp_filters(query) if query else {}
    applied = {k: v for k, v in extracted.items() if v}

    if not url:
        return MCPToolResult(
            tool_name="fetch_custom_url",
            source_name="Custom URL",
            source_url="",
            ok=False,
            content="No URL provided.",
            error="Missing URL",
        )
    if get_settings().app_env == "test":
        if not url.startswith(("http://", "https://")) or "127.0.0.1" in url or "localhost" in url:
            return MCPToolResult(
                tool_name="fetch_custom_url",
                source_name="Custom URL",
                source_url=url,
                ok=False,
                filters_applied=applied,
                content="Blocked non-public URL for safety.",
                error="Unsafe URL",
            )
        return MCPToolResult(
            tool_name="fetch_custom_url",
            source_name=urlparse(url).netloc or "Custom URL",
            source_url=url,
            filters_applied=applied,
            content=f"Custom URL connector ready for {url} (filters={applied or 'none'}; live fetch skipped in test mode).",
            links=[{"label": url, "href": url}],
        )
    if not _is_safe_public_url(url):
        return MCPToolResult(
            tool_name="fetch_custom_url",
            source_name="Custom URL",
            source_url=url,
            ok=False,
            filters_applied=applied,
            content="Only public http/https website URLs are allowed (local/private addresses are blocked).",
            error="Unsafe URL",
        )
    try:
        cache_key = f"custom::{url.lower()}"
        text, links, cached = _get_cached_page(cache_key, url)
        snippet = _filter_relevant_lines(text, query, max_chars=1400)
        kws = set(extracted.get("keywords") or [])
        filtered_links = [
            lnk for lnk in links
            if any(kw in (lnk["label"] + " " + lnk["href"]).lower() for kw in kws)
        ][:8] if kws else links[:6]
        links_text = "\n".join(f"- {lnk['label']}: {lnk['href']}" for lnk in filtered_links[:6])
        filter_banner = f"Applied Filters: {applied}\n" if applied else ""
        combined = f"{filter_banner}Filtered Excerpts from {url}:\n{snippet}"
        if links_text:
            combined += f"\n\nMatching Links:\n{links_text}"
        return MCPToolResult(
            tool_name="fetch_custom_url",
            source_name=urlparse(url).netloc or "Custom URL",
            source_url=url,
            cached=cached,
            filters_applied=applied,
            content=combined[:1900],
            links=filtered_links,
        )
    except Exception as exc:
        return MCPToolResult(
            tool_name="fetch_custom_url",
            source_name=urlparse(url).netloc or "Custom URL",
            source_url=url,
            ok=False,
            filters_applied=applied,
            content=f"Could not fetch {url} ({exc}).",
            error=str(exc),
        )


MCP_TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "fetch_custom_url": {
        "name": "fetch_custom_url",
        "description": "Fetches and smart-filters ANY public http/https URL provided by the student to extract only lines and links matching the question.",
        "source_url": "https://*",
        "requires_auth": False,
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http/https URL to inspect."},
                "query": {"type": "string", "description": "Student question used to filter only relevant information."},
            },
            "required": ["url"],
        },
        "handler": _fetch_custom_url,
    },
    "fetch_academic_calendars": {
        "name": "fetch_academic_calendars",
        "description": "Fetches live KLH academic calendar pages and PDF links across years from klh.edu.in.",
        "source_url": ACADEMIC_CALENDAR_URL,
        "requires_auth": False,
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Student question about academic calendar dates or holidays."},
                "year": {"type": "string", "description": "Optional academic year filter (e.g., 2025, 2026)."},
            },
        },
        "handler": _fetch_academic_calendars,
    },
    "fetch_campus_events": {
        "name": "fetch_campus_events",
        "description": "Fetches live campus events, workshops, and hackathons from ACM KLH (acmklh.com/events.html).",
        "source_url": ACM_EVENTS_URL,
        "requires_auth": False,
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Student question about college events, workshops, or hackathons."},
            },
        },
        "handler": _fetch_campus_events,
    },
    "fetch_klu_erp_portal": {
        "name": "fetch_klu_erp_portal",
        "description": "Checks the KL University ERP portal (newerp.kluniversity.in) for timetable, sports, attendance, results, exam timings, and fee queries.",
        "source_url": KLU_ERP_URL,
        "requires_auth": True,
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "ERP topic such as timetable, sports, attendance, results, exams, or fees."},
            },
        },
        "handler": _fetch_klu_erp_portal,
    },
}

_CALENDAR_RE = re.compile(
    r"\b(academic\s*calendar|semester\s*(?:start|end|break|dates?)|holiday\s*(?:list|calendar)|"
    r"working\s*days\s*calendar|even\s*sem(?:ester)?\s*calendar|odd\s*sem(?:ester)?\s*calendar|klh\s*calendar)\b|"
    r"అకాడమిక్\s*క్యాలెండర్|अकादमिक\s*कैलेंडर",
    re.I,
)
_EVENTS_RE = re.compile(
    r"\b(acm\s*klh|acm|campus\s*events?|college\s*events?|upcoming\s*events?|clg\s*events?|"
    r"events?|workshops?|hackathons?|tech\s*fests?|seminars?|webinars?|club\s*events?)\b|"
    r"ఈవెంట్|ఇవెంట్స్|कार्यक्रम|इवेंट",
    re.I,
)
_ERP_RE = re.compile(
    r"\b(newerp|erp\b|(?:daily|college|class|my)?\s*time\s*table|"
    r"sports?(?:\s*(?:events?|registration|portal|schedule|timings?|ground))?|"
    r"(?:exam|semester|my)?\s*results?|fee\s*(?:payment|structure|due|status|receipt)|tuition\s*fee|"
    r"(?:my|check|erp|view|live|portal)\s*attendance|attendance\s*(?:portal|link|website|page|check)|"
    r"kl\s*university\s*portal|university\s*portal|student\s*portal)\b",
    re.I,
)


def list_mcp_tools() -> list[dict[str, Any]]:
    return [
        {k: v for k, v in tool.items() if k != "handler"}
        for tool in MCP_TOOL_DEFINITIONS.values()
    ]


def call_mcp_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> MCPToolResult:
    tool = MCP_TOOL_DEFINITIONS.get(tool_name)
    if tool is None:
        raise ValueError(f"MCP tool '{tool_name}' is not registered.")
    return tool["handler"](arguments or {})


_URL_IN_QUERY_RE = re.compile(r"https?://[^\s<>'\"\])]+", re.I)


def detect_mcp_tool(query: str) -> tuple[str | None, dict[str, Any]]:
    """Detect whether a student question should consult a live campus MCP connector or a user-provided URL."""
    filters = extract_mcp_filters(query)
    url_m = _URL_IN_QUERY_RE.search(query)
    if url_m:
        url = url_m.group(0).rstrip(".,;:!?")
        low_url = url.lower()
        if "klh.edu.in/academic-calendars" in low_url:
            return "fetch_academic_calendars", {
                "query": query,
                "year": filters.get("year", ""),
                "semester": filters.get("semester", ""),
                "program": filters.get("program", ""),
            }
        if "acmklh.com/events" in low_url:
            return "fetch_campus_events", {
                "query": query,
                "event_type": filters.get("event_type", []),
                "timeframe": filters.get("timeframe", ""),
                "year": filters.get("year", ""),
            }
        if "newerp.kluniversity.in" in low_url:
            topics = filters.get("topics") or ["general"]
            return "fetch_klu_erp_portal", {"topic": ", ".join(topics), "topics": topics}
        return "fetch_custom_url", {"url": url, "query": query}

    if _CALENDAR_RE.search(query):
        return "fetch_academic_calendars", {
            "query": query,
            "year": filters.get("year", ""),
            "semester": filters.get("semester", ""),
            "program": filters.get("program", ""),
        }
    if _EVENTS_RE.search(query):
        return "fetch_campus_events", {
            "query": query,
            "event_type": filters.get("event_type", []),
            "timeframe": filters.get("timeframe", ""),
            "year": filters.get("year", ""),
        }
    if _ERP_RE.search(query):
        topics = filters.get("topics") or ["general"]
        return "fetch_klu_erp_portal", {"topic": ", ".join(topics), "topics": topics}
    return None, {}


def search_all_mcp_sources(query: str) -> MCPToolResult | None:
    """Fallback: check all registered campus MCP websites when raw course docs have no match."""
    if get_settings().app_env == "test":
        return None
    stop = {
        "what", "when", "where", "which", "who", "how", "why", "about", "tell",
        "give", "show", "list", "from", "with", "that", "this", "have", "your",
        "the", "and", "for", "are", "can", "you", "does", "please", "find",
    }
    keywords = {t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query) if t.lower() not in stop}
    if not keywords:
        return None

    best_result: MCPToolResult | None = None
    best_hits = 0
    targets = (
        ("fetch_campus_events", {"query": query}),
        ("fetch_academic_calendars", {"query": query}),
        ("fetch_klu_erp_portal", {"topic": "general"}),
    )
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda item: call_mcp_tool(item[0], item[1]), targets))

    for res in results:
        if not res.ok or not res.content:
            continue
        low = res.content.lower()
        hits = sum(1 for kw in keywords if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_result = res
    return best_result if best_hits >= 1 else None

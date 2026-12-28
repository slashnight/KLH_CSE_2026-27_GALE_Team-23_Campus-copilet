"""Multi-format course/folder parser (PDF, DOC/DOCX, PPTX, XLSX, CSV, MD, TXT, JSON) with JSON & MongoDB persistence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import get_settings

SUPPORTED_EXTENSIONS = {".pdf", ".doc", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".md", ".json"}
_IGNORED_FILENAMES = {"readme.md", "knowledge_base.json", "golden_set.json"}
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_COURSE_CODE_RE = re.compile(r"\b\d{2}[A-Z]{2}\d{4}[A-Z]?\b")


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    page: int
    text: str
    course: str = "General"
    regulation_year: str = "2025"
    batch: str = "2025-2029"
    status: str = "active"
    effective_date: str = "2025-07-01"
    source_path: str = ""
    course_codes: list[str] | None = None


def extract_course_codes(text: str) -> list[str]:
    return sorted(set(_COURSE_CODE_RE.findall(text.upper())))


def chunk_text(text: str, chunk_size: int = 180, overlap_ratio: float = 0.20) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - max(1, int(chunk_size * overlap_ratio)))
    chunks: list[str] = []
    for start in range(0, len(words), step):
        seg = " ".join(words[start : start + chunk_size]).strip()
        if seg:
            chunks.append(seg)
        if start + chunk_size >= len(words):
            break
    return chunks


def parse_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
        import fitz  # type: ignore[import-not-found]

    pages: list[tuple[int, str]] = []
    with fitz.open(str(pdf_path)) as doc:
        for idx, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()
            if text:
                pages.append((idx, text))
    return pages


def _parse_ole2_doc_bytes(raw_bytes: bytes) -> list[tuple[int, str]]:
    pk_idx = raw_bytes.find(b"PK\x03\x04")
    body = raw_bytes[:pk_idx] if pk_idx > 4096 else raw_bytes
    runs = [m.decode("cp1252", errors="ignore").strip() for m in re.findall(rb"[\x20-\x7e\r\n\t]{16,}", body)] + [
        m.decode("utf-16-le", errors="ignore").strip() for m in re.findall(rb"(?:[\x20-\x7e]\x00){12,}", body)
    ]
    noise = (
        "Root Entry", "WordDocument", "1Table", "0Table", "CompObj", "SummaryInformation",
        "Microsoft", "Normal", "Heading", "Calibri", "Cambria", "Times New Roman", "Arial",
        "http://", "https://schemas.", "bjbj", "HYPERLINK", "TOC ", "MERGEFORMAT",
    )
    seen: set[str] = set()
    lines: list[str] = []
    for run in runs:
        for seg in re.split(r"[\r\n]+", run):
            cleaned = re.sub(r"\s+", " ", seg).strip()
            if len(cleaned) >= 12 and not cleaned.startswith(noise) and sum(ch.isalnum() for ch in cleaned) >= len(cleaned) * 0.55 and cleaned not in seen:
                seen.add(cleaned)
                lines.append(cleaned)
    return [(1, "\n".join(lines))] if lines else []


def parse_docx_pages(docx_path: Path) -> list[tuple[int, str]]:
    raw_bytes = docx_path.read_bytes()
    if raw_bytes.startswith(_OLE2_MAGIC):
        return _parse_ole2_doc_bytes(raw_bytes)
    try:
        import docx  # type: ignore[import-not-found]

        doc = docx.Document(io.BytesIO(raw_bytes))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for tbl in doc.tables:
            rows = [" | ".join(c.text.strip() for c in r.cells) for r in tbl.rows if any(c.text.strip() for c in r.cells)]
            if rows:
                parts.append("\n".join(rows))
        return [(1, "\n\n".join(parts))] if parts else []
    except Exception:
        pass

    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    paras = [
        "".join(t.text for t in p.iter() if t.tag.endswith("}t") and t.text).strip()
        for p in root.iter()
        if p.tag.endswith("}p")
    ]
    clean_paras = [p for p in paras if p]
    return [(1, "\n".join(clean_paras))] if clean_paras else []


def parse_pptx_pages(pptx_path: Path) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    with zipfile.ZipFile(io.BytesIO(pptx_path.read_bytes())) as zf:
        slides = sorted(
            [n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)],
            key=lambda s: int(re.findall(r"\d+", s)[-1]),
        )
        for idx, name in enumerate(slides, start=1):
            root = ET.fromstring(zf.read(name))
            texts = [el.text.strip() for el in root.iter() if el.tag.endswith("}t") and el.text and el.text.strip()]
            if texts:
                pages.append((idx, "\n".join(texts)))
    return pages


def parse_xlsx_pages(xlsx_path: Path) -> list[tuple[int, str]]:
    import openpyxl

    wb = openpyxl.load_workbook(str(xlsx_path), data_only=True, read_only=True)
    pages: list[tuple[int, str]] = []
    try:
        for idx, name in enumerate(wb.sheetnames, start=1):
            lines = [f"Sheet: {name}"]
            for row in wb[name].iter_rows(values_only=True):
                cells = [str(c).strip() if c is not None else "" for c in row]
                if any(cells):
                    lines.append(" | ".join(cells))
            if len(lines) > 1:
                pages.append((idx, "\n".join(lines)))
    finally:
        wb.close()
    return pages


def parse_document_pages(file_path: Path) -> list[tuple[int, str]]:
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf_pages(file_path)
    if ext in {".doc", ".docx"}:
        return parse_docx_pages(file_path)
    if ext == ".pptx":
        return parse_pptx_pages(file_path)
    if ext == ".xlsx":
        return parse_xlsx_pages(file_path)
    if ext == ".csv":
        with open(file_path, "r", encoding="utf-8-sig", newline="") as f:
            rows = [" | ".join(c.strip() for c in r) for r in csv.reader(f) if any(c.strip() for c in r)]
        return [(1, "\n".join(rows))] if rows else []
    if ext == ".json":
        pretty = json.dumps(json.loads(file_path.read_text(encoding="utf-8", errors="replace")), ensure_ascii=False, indent=2)
        return [(1, pretty)] if pretty.strip() else []
    if ext in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8", errors="replace").strip()
        return [(1, content)] if content else []
    raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")


class DualStoreIngestor:
    """Indexes course folders & files into local `data/knowledge_base.json` and MongoDB (`documents`, `pages`)."""

    def __init__(self, store_path: Path | None = None) -> None:
        self.settings = get_settings()
        self.store_path = store_path or self.settings.resolve_path(self.settings.knowledge_base_path)
        self.in_memory_chunks: list[DocumentChunk] = []
        self.in_memory_docs: list[dict[str, Any]] = []
        self._mongo_db: Any | None = None
        self._mongo_checked: bool = False

    def _compute_doc_id(self, resolved_path: Path) -> str:
        try:
            key = str(resolved_path.relative_to(self.settings.project_root.resolve())).replace("\\", "/").lower()
        except ValueError:
            key = str(resolved_path).lower()
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]

    def load_store(self) -> int:
        if self.store_path.exists():
            try:
                payload = json.loads(self.store_path.read_text(encoding="utf-8"))
                self.in_memory_docs = list(payload.get("documents", []))
                self.in_memory_chunks = [DocumentChunk(**c) for c in payload.get("chunks", [])]
                if self.in_memory_chunks:
                    return len(self.in_memory_chunks)
            except Exception:
                pass

        # In Docker/cloud deployments without local knowledge_base.json, hydrate from MongoDB Atlas
        mongo_db = self._get_mongo_db()
        if mongo_db is not None:
            try:
                docs = list(mongo_db["documents"].find({}, {"_id": 0}))
                raw_chunks = list(mongo_db["chunks"].find({}, {"_id": 0}))
                if docs and raw_chunks:
                    allowed_fields = set(DocumentChunk.__dataclass_fields__.keys())
                    self.in_memory_docs = docs
                    self.in_memory_chunks = [
                        DocumentChunk(**{k: v for k, v in ch.items() if k in allowed_fields})
                        for ch in raw_chunks
                    ]
                    return len(self.in_memory_chunks)
            except Exception:
                pass
        return 0

    def save_store(self) -> None:
        if self.settings.app_env == "test":
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "documents": self.in_memory_docs,
            "chunks": [asdict(c) for c in self.in_memory_chunks],
        }
        self.store_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_documents(self) -> list[dict[str, Any]]:
        return list(self.in_memory_docs)

    def list_courses(self, raw_pdfs_dir: Path | None = None) -> list[dict[str, Any]]:
        course_map: dict[str, dict[str, Any]] = {}
        root_dir = raw_pdfs_dir or self.settings.resolve_path("data/raw_pdfs")
        if root_dir.exists() and root_dir.is_dir():
            for child in sorted(root_dir.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    course_map[child.name] = {"course": child.name, "document_count": 0, "chunk_count": 0, "files": []}
        for doc in self.in_memory_docs:
            c_name = str(doc.get("course") or "General")
            entry = course_map.setdefault(c_name, {"course": c_name, "document_count": 0, "chunk_count": 0, "files": []})
            entry["document_count"] += 1
            entry["chunk_count"] += int(doc.get("chunk_count", 0))
            entry["files"].append(doc.get("doc_title") or doc.get("filename"))
        return list(course_map.values())

    def delete_document(self, doc_id: str) -> bool:
        before = len(self.in_memory_docs)
        self.in_memory_docs = [d for d in self.in_memory_docs if d.get("doc_id") != doc_id]
        self.in_memory_chunks = [c for c in self.in_memory_chunks if c.doc_id != doc_id]
        if len(self.in_memory_docs) < before:
            self.save_store()
            mongo_db = self._get_mongo_db()
            if mongo_db is not None:
                try:
                    mongo_db["documents"].delete_one({"doc_id": doc_id})
                    mongo_db["pages"].delete_many({"doc_id": doc_id})
                    mongo_db["chunks"].delete_many({"doc_id": doc_id})
                except Exception:
                    pass
            return True
        return False

    def prune_missing(self) -> int:
        """Remove documents/chunks whose source_path no longer exists on disk or duplicate doc_titles."""
        if self.settings.app_env.lower().strip() == "production":
            # Never prune MongoDB Atlas records inside ephemeral containers lacking local raw_pdfs
            return 0
        stale_ids: set[str] = set()
        kept_docs: list[dict[str, Any]] = []
        seen_titles: dict[str, dict[str, Any]] = {}

        for doc in self.in_memory_docs:
            doc_id = str(doc.get("doc_id", ""))
            src = str(doc.get("source_path", "")).strip()
            if src and not Path(src).exists():
                stale_ids.add(doc_id)
                continue
            title_key = f"{str(doc.get('course', '')).lower()}::{str(doc.get('doc_title', '')).lower()}"
            if title_key in seen_titles:
                prev = seen_titles[title_key]
                stale_ids.add(str(prev.get("doc_id", "")))
                kept_docs = [d for d in kept_docs if d.get("doc_id") != prev.get("doc_id")]
            seen_titles[title_key] = doc
            kept_docs.append(doc)

        if not stale_ids:
            return 0

        self.in_memory_docs = kept_docs
        self.in_memory_chunks = [c for c in self.in_memory_chunks if c.doc_id not in stale_ids]
        self.save_store()
        mongo_db = self._get_mongo_db()
        if mongo_db is not None:
            try:
                mongo_db["documents"].delete_many({"doc_id": {"$in": list(stale_ids)}})
                mongo_db["pages"].delete_many({"doc_id": {"$in": list(stale_ids)}})
                mongo_db["chunks"].delete_many({"doc_id": {"$in": list(stale_ids)}})
            except Exception:
                pass
        return len(stale_ids)

    def _get_mongo_db(self) -> Any | None:
        if self.settings.app_env == "test" or not self.settings.mongodb_uri:
            return None
        if self._mongo_checked:
            return self._mongo_db
        self._mongo_checked = True
        try:
            from pymongo import MongoClient

            client = MongoClient(self.settings.mongodb_uri, serverSelectionTimeoutMS=1000)
            client.admin.command("ping")
            self._mongo_db = client[self.settings.mongodb_db]
        except Exception:
            self._mongo_db = None
        return self._mongo_db

    def ingest_file(
        self,
        file_path: Path,
        doc_title: str | None = None,
        course: str = "General",
        regulation_year: str = "2025",
        batch: str = "2025-2029",
        status: str = "active",
        effective_date: str = "2025-07-01",
        chunk_size: int = 180,
        persist: bool = True,
    ) -> dict[str, Any]:
        resolved_path = file_path.resolve()
        doc_id = self._compute_doc_id(resolved_path)
        resolved_title = doc_title or file_path.name
        pages = parse_document_pages(file_path)

        chunks_to_store = [
            DocumentChunk(
                chunk_id=f"{doc_id}_p{page_num}_c{c_idx}",
                doc_id=doc_id,
                doc_title=resolved_title,
                page=page_num,
                text=chunk,
                course=course,
                regulation_year=regulation_year,
                batch=batch,
                status=status,
                effective_date=effective_date,
                source_path=str(resolved_path),
                course_codes=extract_course_codes(chunk),
            )
            for page_num, page_text in pages
            for c_idx, chunk in enumerate(chunk_text(page_text, chunk_size=chunk_size))
        ]

        doc_meta = {
            "doc_id": doc_id,
            "doc_title": resolved_title,
            "filename": file_path.name,
            "file_type": file_path.suffix.lower().lstrip("."),
            "course": course,
            "source_path": str(resolved_path),
            "regulation_year": regulation_year,
            "batch": batch,
            "status": status,
            "effective_date": effective_date,
            "page_count": len(pages),
            "chunk_count": len(chunks_to_store),
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }

        self.in_memory_docs = [d for d in self.in_memory_docs if d.get("doc_id") != doc_id] + [doc_meta]
        self.in_memory_chunks = [c for c in self.in_memory_chunks if c.doc_id != doc_id] + chunks_to_store
        if persist:
            self.save_store()

        stored_mongo = False
        mongo_db = self._get_mongo_db()
        if mongo_db is not None:
            mongo_db["documents"].update_one({"doc_id": doc_id}, {"$set": doc_meta}, upsert=True)
            for page_num, page_text in pages:
                mongo_db["pages"].update_one(
                    {"doc_id": doc_id, "page": page_num},
                    {"$set": {"doc_id": doc_id, "doc_title": resolved_title, "course": course, "regulation_year": regulation_year, "batch": batch, "status": status, "page": page_num, "text": page_text}},
                    upsert=True,
                )
            mongo_db["chunks"].delete_many({"doc_id": doc_id})
            if chunks_to_store:
                mongo_db["chunks"].insert_many([asdict(c) for c in chunks_to_store])
            try:
                mongo_db["chunks"].create_index([("doc_id", 1)])
                mongo_db["chunks"].create_index([("course", 1)])
                mongo_db["chunks"].create_index([("chunk_id", 1)], unique=True)
            except Exception:
                pass
            stored_mongo = True

        return {
            "doc_id": doc_id,
            "doc_title": resolved_title,
            "course": course,
            "file_type": doc_meta["file_type"],
            "regulation_year": regulation_year,
            "batch": batch,
            "status": status,
            "pages": len(pages),
            "chunks": len(chunks_to_store),
            "stored_mongo": stored_mongo,
        }

    def ingest_directory(
        self,
        folder_path: Path,
        course_override: str | None = None,
        regulation_year: str = "2025",
        batch: str = "2025-2029",
        status: str = "active",
        chunk_size: int = 180,
    ) -> dict[str, Any]:
        if not folder_path.exists() or not folder_path.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        files = sorted(
            p for p in folder_path.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and p.name.lower() not in _IGNORED_FILENAMES and not p.name.startswith("~$")
        )
        ingested: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for f in files:
            try:
                rel = f.relative_to(folder_path)
                inferred_course = course_override or (rel.parts[0] if len(rel.parts) > 1 else folder_path.name)
                ingested.append(
                    self.ingest_file(
                        f,
                        doc_title=str(rel).replace("\\", "/"),
                        course=inferred_course,
                        regulation_year=regulation_year,
                        batch=batch,
                        status=status,
                        chunk_size=chunk_size,
                        persist=False,
                    )
                )
            except Exception as exc:
                errors.append({"file": str(f), "error": str(exc)})

        if ingested:
            self.prune_missing()
            self.save_store()
        return {
            "folder": str(folder_path.resolve()),
            "files_indexed": len(ingested),
            "total_chunks": sum(int(item["chunks"]) for item in ingested),
            "courses": sorted({str(item["course"]) for item in ingested}),
            "documents": ingested,
            "errors": errors,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest course folders into data/knowledge_base.json & MongoDB")
    parser.add_argument("--docs-dir", "--pdf-dir", dest="docs_dir", type=Path, default=Path("../data/raw_pdfs"))
    parser.add_argument("--course", type=str, default=None)
    parser.add_argument("--chunk-size", type=int, default=180)
    args = parser.parse_args()

    ingestor = DualStoreIngestor()
    ingestor.load_store()
    pruned = ingestor.prune_missing()
    result = ingestor.ingest_directory(args.docs_dir, course_override=args.course, chunk_size=args.chunk_size)
    result["pruned_stale_documents"] = pruned
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

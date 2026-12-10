"""Turn a file into plain text, offline.

- Text-ish files: read directly.
- PDFs: ``pdftotext -layout`` (page breaks kept as form-feeds, so chunking can
  attach a page number to each sentence).
- Office / e-book containers: ``pandoc -t plain``.
- Images: ``tesseract`` OCR, only when ``ocr_images`` is on.
- Audio/video: ``whisper-cli`` transcription, only when ``transcribe_audio``
  is on.

Never raises: a missing tool, timeout or unreadable file yields ``(None, "")``
and indexing moves on. Mirrors tagbrowser's extractor so the two stay in step.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .config import DOC_EXTS, PDF_EXTS, TEXT_EXTENSIONS, Config, classify

MAX_ENRICH_BYTES = 200_000_000  # OCR/ASR on anything bigger is never worth it


def _run(cmd: list[str], timeout: int) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout if res.returncode == 0 else None


def _decode(raw: bytes) -> str:
    """Decode text bytes, handling a BOM and falling back gracefully."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="ignore")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw.decode("utf-8-sig", errors="ignore")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="ignore")


def _looks_text(raw: bytes) -> bool:
    """Heuristic: no NUL bytes and mostly printable -- i.e. probably text."""
    sample = raw[:8192]
    if not sample or b"\x00" in sample:
        return False
    printable = sum(1 for b in sample if 32 <= b < 127 or b in (9, 10, 13))
    return printable / len(sample) > 0.90


def _read_text(path: Path, max_size: int) -> str | None:
    try:
        if path.stat().st_size > max_size:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    return _decode(raw)


def _pdf_text(path: Path) -> str | None:
    # -layout keeps columns/tables readable; \f separates pages.
    return _run(["pdftotext", "-layout", str(path), "-"], timeout=120)


def _doc_text(path: Path) -> str | None:
    return _run(["pandoc", "-t", "plain", "--wrap=none", str(path)], timeout=120)


def _ocr(path: Path, command: str) -> str | None:
    text = _run([command, str(path), "stdout"], timeout=60)
    if not text:
        return None
    return text.replace("\f", " ").strip() or None


def _transcribe(path: Path, model: str, command: str) -> str | None:
    if not model or not Path(model).exists():
        return None
    text = _run([command, "-m", model, "-f", str(path), "-nt", "-np"], timeout=600)
    if not text:
        return None
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l and not (l.startswith("[") and l.endswith("]"))]
    return " ".join(lines).strip() or None


def extract_text(path: Path, config: Config) -> tuple[str | None, str]:
    """Return ``(text, source)`` for a file, or ``(None, "")``."""
    try:
        size = path.stat().st_size
    except OSError:
        return None, ""

    kind = classify(path)
    if kind == "text":
        return _read_text(path, config.max_file_size), "text"
    if kind == "pdf":
        if size > config.max_file_size:
            return None, ""
        return _pdf_text(path), "pdf"
    if kind == "document":
        if size > config.max_file_size:
            return None, ""
        return _doc_text(path), "document"
    if kind == "image" and config.ocr_images:
        if size > MAX_ENRICH_BYTES:
            return None, ""
        return _ocr(path, config.ocr_command), "ocr"
    if kind in ("audio", "video") and config.transcribe_audio:
        if size > MAX_ENRICH_BYTES:
            return None, ""
        return _transcribe(path, config.whisper_model, config.transcribe_command), "transcript"
    if kind == "binary":
        # An extensionless or unknown-extension file may still be text (README,
        # LICENSE, Makefile, ...). Sniff the first bytes and read it if so.
        try:
            if size <= config.max_file_size and _looks_text(path.read_bytes()[:8192]):
                return _read_text(path, config.max_file_size), "text"
        except OSError:
            pass
    return None, ""


def read_tags(path: Path) -> list[str]:
    """Read tags from the file's own metadata (``user.xdg.tags``), if any.

    This is the same xattr KDE Dolphin/Baloo and tagbrowser use, so askfiles
    is tag-aware without depending on tagbrowser's database. A file with no
    xattr simply has no tags -- which is completely normal and never excludes
    it from search.
    """
    try:
        raw = os.getxattr(path, "user.xdg.tags")
    except (OSError, AttributeError):
        return []
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "ignore")
    return [t.strip() for t in raw.split(",") if t.strip()]


def tags_to_str(tags: list[str]) -> str:
    return ",".join(tags)

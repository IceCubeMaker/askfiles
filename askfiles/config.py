"""Configuration, paths and file-kind tables for askfiles.

Honours ``ASKFILES_CONFIG_DIR`` / ``ASKFILES_DATA_DIR`` (and the XDG vars) so
the tool can run against an isolated config/database -- e.g. a scratch index
or a test -- instead of the real ``~/.config`` and ``~/.local/share``.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import tomli_w

_ENV_CONFIG = os.environ.get("ASKFILES_CONFIG_DIR")
_ENV_DATA = os.environ.get("ASKFILES_DATA_DIR")

CONFIG_DIR = (
    Path(_ENV_CONFIG).expanduser()
    if _ENV_CONFIG
    else Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "askfiles"
)
CONFIG_PATH = CONFIG_DIR / "config.toml"
DATA_DIR = (
    Path(_ENV_DATA).expanduser()
    if _ENV_DATA
    else Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "askfiles"
)
DB_PATH = DATA_DIR / "index.db"

# Directories never descended into (build outputs, caches, vendored trees).
DEFAULT_EXCLUDE_DIRS = {
    "node_modules", "__pycache__", "venv", ".venv", "dist", "build",
    "target", ".cache", "cache", "Cache", "caches", "Trash", ".Trash",
}

# File *names* matching any of these are skipped (rotated logs, backups, ...).
DEFAULT_EXCLUDE_PATTERNS = [
    "*.log.[0-9]*", "*.log.[0-9]*.gz", "*.log.gz", "*.tmp", "*.bak", "*.swp",
]

# Plain-text-ish files read directly as UTF-8.
TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".json", ".yaml", ".yml", ".toml", ".csv", ".log", ".sh", ".bash",
    ".zsh", ".rs", ".go", ".java", ".c", ".h", ".cpp", ".hpp", ".html",
    ".css", ".rst", ".ini", ".conf", ".cfg", ".sql", ".xml", ".el",
    ".lua", ".rb", ".php", ".kt", ".swift", ".nix",
}
PDF_EXTS = {".pdf"}
# Office / word-processor / e-book containers whose text lives inside a binary;
# extracted with pandoc. Google Docs exports land as .docx or .pdf.
DOC_EXTS = {".docx", ".doc", ".odt", ".rtf", ".pptx", ".odp", ".epub"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".ico", ".avif"}
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg"}
AUDIO_EXTS = {".mp3", ".flac", ".ogg", ".opus", ".m4a", ".wav", ".aac", ".wma"}

# Files whose *structure* matters. These are chunked as logical blocks carrying
# a breadcrumb of the enclosing keys (e.g. "kde > kwin > decorations") instead
# of as sentences, because a bare line like `border = "rounded";` is meaningless
# without knowing where it sits.
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".java", ".c", ".h",
    ".cpp", ".hpp", ".sh", ".bash", ".zsh", ".lua", ".rb", ".php", ".kt",
    ".swift", ".nix", ".toml", ".yaml", ".yml", ".json", ".ini", ".conf",
    ".cfg", ".sql", ".html", ".xml", ".css",
}


def classify(path: Path) -> str:
    """One of: text, pdf, document, image, video, audio, binary."""
    ext = path.suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return "text"
    if ext in PDF_EXTS:
        return "pdf"
    if ext in DOC_EXTS:
        return "document"
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in AUDIO_EXTS:
        return "audio"
    return "binary"


DEFAULT_CONFIG = """\
# askfiles configuration
#
# Fully offline and Laya-only: no API keys, no network after the model weights
# are cached once (they live in ~/.cache/huggingface; pre-fetch with
# `askfiles warmup`). Retrieval is BM25 + Laya-encoder cosine; the final
# "which passage answers this question" decision is the local Laya model.

# Where to search. Each entry is expanded (`~` etc.) and walked recursively.
# Hidden files/dirs and the usual build/cache dirs are skipped.
roots = ["~"]

# The Laya worker command and model. Same runtime tagbrowser's local backend
# uses; installed by the `laya-worker` package (custom.askfiles.laya.enable).
worker = "laya-worker"
model = "convaiinnovations/laya"   # Hugging Face repo id
subfolder = ""                     # e.g. "multilingual"; "" = English root
device = ""                        # "" = auto (GPU if usable), else "cuda"/"cpu"
finetuned = ""                     # optional local fine-tuned checkpoint dir

# A local, score-only cross-encoder reranker used to reorder candidates. It
# never writes text (answers stay verbatim), runs on-device after a one-time
# weight download, and shares the worker's torch/transformers environment.
reranker_model = "BAAI/bge-reranker-base"
reranker_device = "cpu"            # "cpu" keeps GPU VRAM free for Laya
rerank = true

# Keep the model warm between invocations: a small broker process owns the
# worker and stays up until idle, so `askfiles ask` doesn't reload the model
# every time. Set false to spawn a fresh worker per call.
daemon = true
daemon_idle_seconds = 300          # broker exits after this long with no asks

# How much text to read from one file, and how sentences are kept.
max_file_size = 2000000     # skip files larger than this many bytes
# Skip files whose *name* matches any of these globs (rotated logs, backups, ...).
exclude_patterns = ["*.log.[0-9]*", "*.log.[0-9]*.gz", "*.log.gz", "*.tmp", "*.bak", "*.swp"]
max_passages_per_file = 3000  # take at most this many sentences from one file
min_sentence_chars = 15     # drop passages shorter than this (noise)
max_sentence_chars = 400    # hard-wrap longer runs of text into windows

# Retrieval sizes.
bm25_k = 300                # lexical candidates pulled from the FTS5 index
semantic_k = 200            # passages pulled from the full-corpus semantic scan
shortlist_k = 40            # candidates kept after BM25+cosine fusion
file_k = 8                  # keep candidates from at most this many files

# Web-article search (needs the local SearXNG instance + network).
searxng_url = "http://127.0.0.1:8888"
web_results = 6             # SearXNG results to consider (snippets are free)
web_fetch = 0               # 0 = snippets only (fast); >0 also fetches that many articles
assess = true               # run the Laya bias/quality rubric on web results

# Query understanding.
spelling = true             # fix query typos against the corpus vocabulary
expansion = true            # add terms learned from the passages you picked
noul_k = 12                 # top candidates Laya actually scores (one call each)
results = 5                 # snippets printed / shown (min 3)

# Multi-passage refinement: when the best single passage is weak, Laya is used
# as a yes/no oracle to shrink a window around it down to the minimal set of
# passages that answers -- for questions whose answer spans several sentences
# or config lines.
refine_threshold = 0.5      # only refine when the best passage scores below this
refine_region = 10          # passages on each side of the hit to consider
refine_budget = 40          # max oracle calls per question

# Local, offline enrichment (opt-in; seconds per file). Gives the model text
# to read for files that have none otherwise (scans, screenshots, recordings).
ocr_images = false          # read text in images with tesseract
transcribe_audio = false    # transcribe speech with whisper.cpp
ocr_command = "tesseract"
transcribe_command = "whisper-cli"
# whisper_model is left unset: the packaged askfiles points WHISPER_MODEL at a
# bundled ggml model, which load_config picks up. Set it to use another model.

embed_batch = 32            # passages embedded per worker call while indexing
embed_batch_size = 8        # texts per GPU forward (lower = less GPU memory)
embed_max_length = 256      # encoder token cap per text (lower = less memory)
extract_concurrency = 8     # files read/extracted in parallel while indexing

# Background catch-up: every `askfiles ask` also indexes a few files, so new
# files show up without a full `askfiles index`. Cheap because the model is
# already loaded for the question. It drains a persisted queue of directories a
# little at a time; a new file appears within roughly one full cycle. Set false
# to keep `ask` read-only.
background_index = true
background_index_seconds = 1.0   # time budget per ask
background_index_files = 20      # files indexed per ask
background_index_sentences = 400 # sentences embedded per ask (bounds big files)

# Learning from use (all local). Every question and its results are logged, and
# the one you mark with `askfiles open N` is remembered. Repeated questions are
# answered from a cache, and files you have picked before get a small boost.
# `askfiles finetune` turns your picks into a Laya fine-tuning session.
cache_answers = true
cache_ttl_days = 30
personalization = true
finetune_dir = "~/.local/share/askfiles/finetune"
models_dir = "~/.local/share/askfiles/models"
vault_dir = "~/.local/share/askfiles/vault"   # research vault (markdown tree)
"""


@dataclass
class Config:
    roots: list[str] = field(default_factory=lambda: ["~"])
    worker: str = "laya-worker"
    model: str = "convaiinnovations/laya"
    subfolder: str = ""
    device: str = ""
    finetuned: str = ""
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_device: str = "cpu"
    rerank: bool = True
    daemon: bool = True
    daemon_idle_seconds: int = 300
    max_file_size: int = 2_000_000
    exclude_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDE_PATTERNS))
    max_passages_per_file: int = 3000
    min_sentence_chars: int = 15
    max_sentence_chars: int = 400
    code_block_lines: int = 12
    bm25_k: int = 300
    semantic_k: int = 200
    shortlist_k: int = 40
    file_k: int = 8
    searxng_url: str = "http://127.0.0.1:8888"
    web_results: int = 6
    web_fetch: int = 0
    assess: bool = True
    spelling: bool = True
    expansion: bool = True
    noul_k: int = 12
    results: int = 5
    refine_threshold: float = 0.5
    refine_region: int = 10
    refine_budget: int = 40
    ocr_images: bool = False
    transcribe_audio: bool = False
    ocr_command: str = "tesseract"
    transcribe_command: str = "whisper-cli"
    whisper_model: str = ""
    embed_batch: int = 32
    embed_batch_size: int = 8
    embed_max_length: int = 256
    extract_concurrency: int = 8
    background_index: bool = True
    background_index_seconds: float = 1.0
    background_index_files: int = 20
    background_index_sentences: int = 400
    cache_answers: bool = True
    cache_ttl_days: int = 30
    personalization: bool = True
    finetune_dir: str = "~/.local/share/askfiles/finetune"
    models_dir: str = "~/.local/share/askfiles/models"
    vault_dir: str = "~/.local/share/askfiles/vault"

    @property
    def root_paths(self) -> list[Path]:
        return [Path(r).expanduser() for r in self.roots]


def _as_int(raw: dict, key: str, default: int) -> int:
    try:
        return int(raw.get(key, default))
    except (TypeError, ValueError):
        return default


def _as_float(raw: dict, key: str, default: float) -> float:
    try:
        return float(raw.get(key, default))
    except (TypeError, ValueError):
        return default


def load_config() -> Config:
    """Read the TOML config, writing the default file on first run."""
    if not CONFIG_PATH.exists():
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(DEFAULT_CONFIG)
    raw = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    roots = raw.get("roots") or ["~"]
    if isinstance(roots, str):
        roots = [roots]
    roots = [str(r) for r in roots if str(r).strip()]

    return Config(
        roots=roots or ["~"],
        worker=str(raw.get("worker", "laya-worker")),
        model=str(raw.get("model", "convaiinnovations/laya")),
        subfolder=str(raw.get("subfolder", "")),
        device=str(raw.get("device", "")),
        finetuned=str(raw.get("finetuned", "")),
        reranker_model=str(raw.get("reranker_model", "BAAI/bge-reranker-base")),
        reranker_device=str(raw.get("reranker_device", "cpu")),
        rerank=bool(raw.get("rerank", True)),
        daemon=bool(raw.get("daemon", True)),
        daemon_idle_seconds=_as_int(raw, "daemon_idle_seconds", 300),
        max_file_size=_as_int(raw, "max_file_size", 2_000_000),
        exclude_patterns=[str(p) for p in (raw.get("exclude_patterns") or DEFAULT_EXCLUDE_PATTERNS)],
        max_passages_per_file=_as_int(raw, "max_passages_per_file", 3000),
        min_sentence_chars=_as_int(raw, "min_sentence_chars", 15),
        max_sentence_chars=_as_int(raw, "max_sentence_chars", 400),
        code_block_lines=_as_int(raw, "code_block_lines", 12),
        bm25_k=_as_int(raw, "bm25_k", 300),
        semantic_k=_as_int(raw, "semantic_k", 200),
        shortlist_k=_as_int(raw, "shortlist_k", 40),
        file_k=_as_int(raw, "file_k", 8),
        searxng_url=str(raw.get("searxng_url", "http://127.0.0.1:8888")),
        web_results=_as_int(raw, "web_results", 6),
        web_fetch=_as_int(raw, "web_fetch", 0),
        assess=bool(raw.get("assess", True)),
        spelling=bool(raw.get("spelling", True)),
        expansion=bool(raw.get("expansion", True)),
        noul_k=_as_int(raw, "noul_k", 12),
        results=_as_int(raw, "results", 5),
        refine_threshold=_as_float(raw, "refine_threshold", 0.5),
        refine_region=_as_int(raw, "refine_region", 10),
        refine_budget=_as_int(raw, "refine_budget", 40),
        ocr_images=bool(raw.get("ocr_images", False)),
        transcribe_audio=bool(raw.get("transcribe_audio", False)),
        ocr_command=str(raw.get("ocr_command", "tesseract")),
        transcribe_command=str(raw.get("transcribe_command", "whisper-cli")),
        # The packaged wrapper sets WHISPER_MODEL; an explicit config wins.
        whisper_model=str(raw.get("whisper_model") or os.environ.get("WHISPER_MODEL", "")),
        embed_batch=_as_int(raw, "embed_batch", 32),
        embed_batch_size=_as_int(raw, "embed_batch_size", 8),
        embed_max_length=_as_int(raw, "embed_max_length", 256),
        extract_concurrency=_as_int(raw, "extract_concurrency", 8),
        background_index=bool(raw.get("background_index", True)),
        background_index_seconds=_as_float(raw, "background_index_seconds", 1.0),
        background_index_files=_as_int(raw, "background_index_files", 20),
        background_index_sentences=_as_int(raw, "background_index_sentences", 400),
        cache_answers=bool(raw.get("cache_answers", True)),
        cache_ttl_days=_as_int(raw, "cache_ttl_days", 30),
        personalization=bool(raw.get("personalization", True)),
        finetune_dir=str(raw.get("finetune_dir", "~/.local/share/askfiles/finetune")),
        models_dir=str(raw.get("models_dir", "~/.local/share/askfiles/models")),
        vault_dir=str(raw.get("vault_dir", "~/.local/share/askfiles/vault")),
    )


def save_config(config: Config) -> None:
    """Write the config back (used by the TUI's settings screen later)."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "roots": config.roots,
        "worker": config.worker,
        "model": config.model,
        "subfolder": config.subfolder,
        "device": config.device,
        "finetuned": config.finetuned,
        "reranker_model": config.reranker_model,
        "reranker_device": config.reranker_device,
        "rerank": config.rerank,
        "daemon": config.daemon,
        "daemon_idle_seconds": config.daemon_idle_seconds,
        "max_file_size": config.max_file_size,
        "exclude_patterns": config.exclude_patterns,
        "max_passages_per_file": config.max_passages_per_file,
        "min_sentence_chars": config.min_sentence_chars,
        "max_sentence_chars": config.max_sentence_chars,
        "code_block_lines": config.code_block_lines,
        "bm25_k": config.bm25_k,
        "semantic_k": config.semantic_k,
        "shortlist_k": config.shortlist_k,
        "file_k": config.file_k,
        "searxng_url": config.searxng_url,
        "web_results": config.web_results,
        "web_fetch": config.web_fetch,
        "assess": config.assess,
        "spelling": config.spelling,
        "expansion": config.expansion,
        "noul_k": config.noul_k,
        "results": config.results,
        "refine_threshold": config.refine_threshold,
        "refine_region": config.refine_region,
        "refine_budget": config.refine_budget,
        "ocr_images": config.ocr_images,
        "transcribe_audio": config.transcribe_audio,
        "ocr_command": config.ocr_command,
        "transcribe_command": config.transcribe_command,
        "whisper_model": config.whisper_model,
        "embed_batch": config.embed_batch,
        "embed_batch_size": config.embed_batch_size,
        "embed_max_length": config.embed_max_length,
        "extract_concurrency": config.extract_concurrency,
        "background_index": config.background_index,
        "background_index_seconds": config.background_index_seconds,
        "background_index_files": config.background_index_files,
        "background_index_sentences": config.background_index_sentences,
        "cache_answers": config.cache_answers,
        "cache_ttl_days": config.cache_ttl_days,
        "personalization": config.personalization,
        "finetune_dir": config.finetune_dir,
        "models_dir": config.models_dir,
        "vault_dir": config.vault_dir,
    }
    CONFIG_PATH.write_text(tomli_w.dumps(data), encoding="utf-8")

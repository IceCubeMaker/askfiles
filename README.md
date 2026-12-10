# askfiles

Ask a question in plain language and get back the **sentence from your own
files that answers it**, with a link to exactly where it came from. The goal is
to read as little as possible, as quickly as possible.

```
$ askfiles ask "what is the name of the character with red hair"

Q: what is the name of the character with red hair

 ▶ 0.77  /home/franz/stories/lantern.md:3
     Her best friend in the village was Zara,
the girl with the red hair who never stopped talking.
```

It is **fully offline** and **Laya-only**: no LLM, no API keys, no network
after the model weights are cached once. Retrieval is plain algorithms; the
only model call is the local Laya decision model judging which candidate
passage answers the question.

## Install

```bash
nix run github:IceCubeMaker/askfiles          # no install
nix profile install github:IceCubeMaker/askfiles
pip install .                                  # textual, tomli-w, numpy, trafilatura
```

The Nix package puts `pdftotext`, `pandoc`, `tesseract` and `whisper-cli` on
`PATH` and points `WHISPER_MODEL` at a bundled model. The **Laya decision
model is separate**: it is a multi-GB torch/CUDA closure (`laya-worker`) that
this package deliberately does not pull in — install it only if you want the
model call locally, and put `laya-worker` on `PATH`. On NixOS the accompanying
module (`custom.askfiles.laya.enable`) does that for you.

The example below shows an absolute path from a real library; the index and
config live in `~/.config/askfiles` and `~/.local/share/askfiles`.

## How it works (the funnel)

Algorithms do all the O(corpus) work; Laya only ever sees a small shortlist.

1. **Index (offline).** Walk the roots, extract text (text files directly;
   `pdftotext` for PDFs; `pandoc` for office/e-book; opt-in `tesseract` OCR and
   `whisper.cpp` transcription), split into **single sentences**, and store each
   with its character offset, line, page and source. Each sentence is also
   embedded with Laya's own encoder (via the worker's `embed` command) -- no
   second model is downloaded.
2. **Lexical retrieval.** The question becomes a safe FTS5 `MATCH` (content
   terms OR'd) and BM25 pulls a few hundred candidates. Pure SQLite, no model.
3. **Semantic re-rank.** The question is embedded once; cosine against the
   candidates' vectors. BM25 and cosine rankings are fused with Reciprocal
   Rank Fusion.
4. **Laya judgment.** Each of the top `noul_k` candidates is scored by Laya as
   a `noul` (yes/no) question -- *"This text answers the question: ..."* -- with
   the passage as the `state`, so it gets the full context budget. The highest
   calibrated probability wins.
5. **Answer.** The winning sentence is returned **verbatim** (extractive, so it
   cannot be hallucinated), trimmed to a window around the question's terms,
   with those terms highlighted, plus `path:line` / page.

## Code and configs (context)

A bare config line (`border = "rounded";`) is meaningless on its own, so
code/config files (`.nix`, `.toml`, `.yaml`, `.json`, `.py`, …) are chunked as
**logical blocks carrying a breadcrumb** of the enclosing keys. The breadcrumb
is embedded with the text, fed to Laya, and shown above the snippet
(`in custom.kde.kwin`), so "which line sets the window border" resolves to the
right line even though that line never says "window". Prose keeps sentence
chunking, with the enclosing markdown heading as context.

## Multi-sentence answers

Candidates from retrieval are folded together by a pairwise Laya `choice`
tournament: each new sentence is compared against the current best, and Laya
picks the new one, the best so far, or their **combination** -- so it judges how
well a *set* of sentences answers the question, not each sentence on its own.
The result is shown as one answer with one confidence: sentences from the same
file as a single block in reading order (with `[...]` where sentences are
skipped), and different files kept separate.

## Encodings and odd files

Text is decoded with BOM / UTF-16 / latin-1 handling, and extensionless files
(README, LICENSE, Makefile) are sniffed for text content rather than skipped.

## Speed

The model load dominates the cost of a single `askfiles ask`, so repeated
one-shot CLI calls are the slow path. The TUI (later) keeps one long-lived
worker process warm, making each question a fast retrieval + a couple of
model passes.

## Tags

If a file carries tags in its own metadata (`user.xdg.tags`, the same xattr KDE
Dolphin/Baloo and tagbrowser use), askfiles reads them directly -- it does not
depend on tagbrowser's database. Tags are used only as a **gentle prior**: a
passage whose file has a tag named in the question gets a small bump. A file
with **no tags is never penalised and never excluded**; content is the
substrate, tags are a bonus.

## Commands

```
askfiles index [--rebuild] [--root PATH ...]   # build/refresh the index
askfiles ask "question" [-n N] [--json]        # find the answering sentence
askfiles warmup                                # pre-load the Laya model
askfiles stats                                 # what's indexed
askfiles tui                                   # interactive TUI
askfiles config-path                           # where the config lives
```

Config lives at `~/.config/askfiles/config.toml`; the index database at
`~/.local/share/askfiles/index.db`. Set `ASKFILES_CONFIG_DIR` /
`ASKFILES_DATA_DIR` to run against an isolated config/database (used by the
tests and for a scratch index).

## Cancelling

Indexing is **resumable**. `Ctrl-C` saves everything indexed so far -- the
in-flight batch is flushed before exiting -- and a later `askfiles index`
skips files that are already done. A file left without vectors by an
interruption is re-embedded on the next run rather than skipped, so the index
heals itself.

## Staying fresh (background catch-up)

`askfiles index` is incremental -- it only re-does changed files -- but it
still stats every file, which costs a walk. So every `askfiles ask` also
indexes a *few* files in the background (`background_index = true`), reusing
the model already loaded for the question. It drains a persisted queue of
directories a little at a time, so new files are picked up over successive
asks without a long blocking run.

- A new file becomes searchable on the **next** ask after the one that indexed
  it (the answer is computed before the catch-up runs).
- A new file is found once its directory comes up in the cycle -- roughly one
  full cycle after it is added, not instantly.
- **In-place edits** to existing files are only caught by a full
  `askfiles index`, because a directory's mtime does not change when a file
  inside it is edited.
- `askfiles ask --no-index` skips the catch-up for that one call.
- If the index is empty, `ask` says so instead of silently grinding.
- A cross-process lock means a catch-up never runs while a full index does.

```toml
background_index = true
background_index_seconds = 1.0   # time budget per ask
background_index_files = 20      # files indexed per ask
background_index_sentences = 400 # sentences embedded per ask (bounds big files)
```

A slice stops at whichever of those limits is hit first; a single large file
that would blow the sentence budget is deferred to a later ask (except when
nothing has been done yet, so every ask still makes some progress).

## Answers

Candidates from retrieval are ranked by a pairwise Laya `choice` tournament
(each sentence vs the current best vs their combination). The winner is shown
with one sentence either side for context, as one block in reading order.

The number of alternatives shown adapts to confidence: if the top answer is
confident (`>= 0.75`) it is shown alone; a shaky one gets up to `results`
candidates, each from a **different file**, so there's a better chance one is
right. `askfiles open N` records which one answered (used for personalisation
and fine-tuning).

## Notable settings

```toml
roots = ["~"]               # where to search (recursive; hidden/build dirs skipped)
exclude_patterns = ["*.log.[0-9]*", "*.log.gz", "*.tmp", "*.bak", "*.swp"]
max_passages_per_file = 3000  # cap sentences taken from any one file
noul_k = 12                 # candidates Laya compares per question
shortlist_k = 40            # candidates kept after BM25+semantic fusion
bm25_k = 300                # lexical candidates pulled from FTS5
semantic_k = 200            # passages pulled from the full-corpus semantic scan
file_k = 8                  # keep candidates from at most this many files
spelling = true             # fix query typos against the corpus vocabulary
expansion = true            # add terms learned from the passages you picked
extract_concurrency = 8     # files read/extracted in parallel while indexing
code_block_lines = 12       # max lines per code/config passage
refine_budget = 40          # max choice comparisons per question
ocr_images = false          # read text in images with tesseract
transcribe_audio = false    # transcribe speech with whisper.cpp
```

## Status / not yet done

- Semantic recall is bounded by the BM25 candidate set (the two-stage funnel).
  A full vector scan or an ANN index (`sqlite-vec`) is the future upgrade if
  the lexical stage ever misses.
- The worker scores candidates one `noul` call at a time; a batched
  `predict_many` in the worker would cut that to a single forward pass.

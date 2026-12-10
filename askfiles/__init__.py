"""askfiles -- ask a question, get the sentence from your files that answers it.

Fully offline and Laya-only: retrieval is plain algorithms (SQLite FTS5/BM25
plus Laya-encoder cosine similarity), and the final "which passage answers
this question" decision is made by the local Laya decision model through the
``laya-worker`` process. No LLM, no network, no second model.

See tools/askfiles/README.md for the architecture and the NixOS option.
"""

__version__ = "0.1.0"

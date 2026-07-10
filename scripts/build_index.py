"""Build (and sanity-check) the FAISS index over the document knowledge base.

The vector tool builds the index lazily at query time, so this script is mainly to
verify indexing works and report how many chunks were indexed.

    python scripts/build_index.py --docs-dir data/documents
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic.config import load_config  # noqa: E402
from agentic.tools.vectorstore import VectorStore, _load_documents  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--docs-dir", default=None)
    parser.add_argument("--query", default="remote work policy")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.docs_dir:
        config.tools.setdefault("vectorstore", {})["docs_dir"] = args.docs_dir

    pairs = _load_documents(config.docs_dir)
    print(f"Indexing {len(pairs)} chunks from {config.docs_dir} …")
    store = VectorStore(config)
    result = store.retrieve(args.query)
    print(f"\nSample query: {args.query!r}\n{result[:400]}")


if __name__ == "__main__":
    main()

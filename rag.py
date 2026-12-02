# rag.py -- Block 4: retrieval over the club's own rule documents in docs/.
# Each "## " section of a document is one chunk with a stable id such as limits.md#1, which the agent cites.
import json
import math

import config


def chunk_docs(docs_dir=None) -> list:
    """Split every docs/*.md file into chunks at its '## ' headings. Returns [{'id', 'text'}]."""
    docs_dir = docs_dir or config.DOCS_DIR
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name in config.STAFF_ONLY_DOCS:
            continue
        sections = path.read_text(encoding="utf-8").split("\n## ")[1:]      # [0] is the '# title' line
        for n, section in enumerate(sections, start=1):
            heading, _, body = section.partition("\n")
            text = f"{heading.strip()}: {' '.join(body.split())}"
            chunks.append({"id": f"{path.name}#{n}", "text": text})
    return chunks


def build_index(client) -> dict:
    """Embed every chunk once and save the vectors to index/rules.json."""
    chunks = chunk_docs()
    vectors, tokens = client.embed([config.DOC_PREFIX + c["text"] for c in chunks])
    for c, v in zip(chunks, vectors):
        c["vector"] = v
    config.INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.INDEX_PATH.write_text(json.dumps({"model": config.EMBED_MODEL, "chunks": chunks}), encoding="utf-8")
    return {"chunks": len(chunks), "tokens": tokens}


def load_index(client):
    if not config.INDEX_PATH.exists():
        build_index(client)
    return json.loads(config.INDEX_PATH.read_text(encoding="utf-8"))["chunks"]


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def search(query: str, client, k: int = None, min_sim: float = None):
    """Top-k chunks with similarity >= min_sim. Returns (hits, embedding_tokens)."""
    k = k or config.RAG_TOP_K
    min_sim = config.RAG_MIN_SIMILARITY if min_sim is None else min_sim
    chunks = load_index(client)
    vecs, tokens = client.embed([config.QUERY_PREFIX + query])
    scored = sorted(((cosine(vecs[0], c["vector"]), c) for c in chunks), key=lambda t: t[0], reverse=True)
    hits = [{"id": c["id"], "text": c["text"], "score": round(s, 3)} for s, c in scored[:k] if s >= min_sim]
    return hits, tokens

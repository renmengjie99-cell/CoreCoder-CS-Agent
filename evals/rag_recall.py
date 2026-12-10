"""RAG recall@k 评测。

用法：
    python evals/rag_recall.py --split dev --backend keyword
    python evals/rag_recall.py --split dev --backend vector --chunk-size 400
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corecoder.rag.embed import get_embedder
from corecoder.rag.store import LocalVectorStore

KB_DIR = Path("data/cs/kb")
DEFAULT_DB = Path("data/cs/kb_recall.db")


def parse_front_matter(text: str):
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) != 3:
        return {}, text
    meta = {}
    for line in parts[1].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, parts[2].lstrip("\n")


def load_docs():
    docs = []
    for md in sorted(KB_DIR.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        meta, body = parse_front_matter(text)
        docs.append((md.stem, meta.get("title") or md.stem, body))
    return docs


def keyword_rank(query, docs, top_k):
    qchars = {ch for ch in query if not ch.isspace()}
    scored = []
    for doc_id, title, body in docs:
        score = len(qchars & set(body)) + 2 * len(qchars & set(title))
        scored.append((score, doc_id))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [doc_id for score, doc_id in scored[:top_k] if score > 0]


def vector_rank(query, store, top_k):
    return [r["doc_id"] for r in store.search_text(query, top_k=top_k)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="evals/rag_recall.jsonl")
    ap.add_argument("--split", choices=["dev", "held-out", "both"], default="dev")
    ap.add_argument("--backend", choices=["vector", "keyword"], default="vector")
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out", default="evals/results/rag_recall.json")
    args = ap.parse_args()

    queries = [
        json.loads(line)
        for line in Path(args.set).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.split != "both":
        queries = [q for q in queries if q["split"] == args.split]
    if not queries:
        raise SystemExit("没有匹配的 query")

    docs = load_docs()
    store = None
    if args.backend == "vector":
        db = Path(args.db)
        if db.exists():
            db.unlink()
        store = LocalVectorStore(db, embedder=get_embedder())
        for doc_id, title, body in docs:
            store.add_document(
                doc_id,
                title,
                body,
                size=args.chunk_size,
                overlap=args.overlap,
            )
        print(f"indexed {len(docs)} docs, chunk_size={args.chunk_size}")

    hits = 0
    ranks = []
    details = []
    for i, q in enumerate(queries, 1):
        if args.backend == "vector":
            ranked = vector_rank(q["query"], store, args.top_k)
        else:
            ranked = keyword_rank(q["query"], docs, args.top_k)

        rank = ranked.index(q["doc_id"]) + 1 if q["doc_id"] in ranked else None
        hit = rank is not None and rank <= args.top_k
        hits += int(hit)
        ranks.append(rank)
        details.append(
            {
                "id": q["id"],
                "split": q["split"],
                "query": q["query"],
                "doc_id": q["doc_id"],
                "ranked": ranked,
                "rank": rank,
                "hit": hit,
            }
        )
        mark = "✅" if hit else "❌"
        print(f"[{i:02d}/{len(queries)}] {q['id']} {mark} rank={rank} query={q['query']}")

    n = len(queries)
    recall = hits / n
    recall1 = sum(1 for r in ranks if r == 1) / n
    mrr = sum((1.0 / r) for r in ranks if r) / n
    summary = {
        "backend": args.backend,
        "split": args.split,
        "chunk_size": args.chunk_size if args.backend == "vector" else None,
        "top_k": args.top_k,
        "total": n,
        "hits": hits,
        "recall_at_k": round(recall, 4),
        "recall_at_1": round(recall1, 4),
        "mrr": round(mrr, 4),
    }
    print(
        f"summary: recall@{args.top_k}={recall:.1%} "
        f"({hits}/{n}) recall@1={recall1:.1%} mrr={mrr:.3f}"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "details": details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
"""Day 17: RAG 难例 retrieval 评测。

用法：
    python evals/rag_hard_eval.py --backend keyword
    python evals/rag_hard_eval.py --backend vector
"""

import argparse
import json
import math
from pathlib import Path

from corecoder.rag.embed import get_embedder
from corecoder.rag.store import LocalVectorStore

KB_DIR = Path("data/cs/kb")
DEFAULT_SET = Path("evals/rag_hard_dev.jsonl")
DEFAULT_DB = Path("data/cs/kb_hard.db")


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
        docs.append((md.stem, meta.get("title") or md.stem, body, meta))
    return docs


def keyword_ranked(query, docs, top_k):
    qchars = {ch for ch in query if not ch.isspace()}
    scored = []
    for doc_id, title, body, meta in docs:
        score = len(qchars & set(body)) + 2 * len(qchars & set(title))
        scored.append((score, doc_id))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [(doc_id, score) for score, doc_id in scored[:top_k] if score > 0]


def build_store(docs, chunk_size, overlap):
    if DEFAULT_DB.exists():
        DEFAULT_DB.unlink()
    store = LocalVectorStore(DEFAULT_DB, embedder=get_embedder())
    for doc_id, title, body, meta in docs:
        store.add_document(
            doc_id,
            title,
            body,
            size=chunk_size,
            overlap=overlap,
            source=meta.get("source", ""),
            effective_date=meta.get("effective_date", ""),
        )
    return store


def vector_ranked(query, store, top_k):
    return [(h["doc_id"], h["score"]) for h in store.search_text(query, top_k=top_k)]


def ndcg_at_5(expected, retrieved):
    rels = [1 if doc in expected else 0 for doc in retrieved[:5]]
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))
    ideal = [1] * min(len(expected), 5)
    idcg = sum(1 / math.log2(i + 2) for i in range(len(ideal)))
    return dcg / idcg if idcg else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(DEFAULT_SET))
    ap.add_argument("--backend", choices=["keyword", "vector"], default="vector")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--vector-refuse-threshold", type=float, default=0.45)
    ap.add_argument("--keyword-refuse-threshold", type=int, default=1)
    ap.add_argument("--out", default="evals/results/rag_hard_results.json")
    args = ap.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.set).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    docs = load_docs()
    store = None
    if args.backend == "vector":
        store = build_store(docs, args.chunk_size, args.overlap)

    r3, r1, mrr_scores, ndcgs, refusals = [], [], [], [], []
    details = []

    for i, row in enumerate(rows, 1):
        if args.backend == "vector":
            ranked = vector_ranked(row["query"], store, args.top_k)
        else:
            ranked = keyword_ranked(row["query"], docs, args.top_k)

        ids = [doc_id for doc_id, _ in ranked]
        top_score = ranked[0][1] if ranked else 0.0
        expected = row.get("expected_doc_ids", [])
        answerable = row.get("answerable", True)

        if answerable:
            recall3 = sum(1 for doc in expected if doc in ids[:3]) / len(expected)
            recall1 = sum(1 for doc in expected if doc in ids[:1]) / len(expected)
            first_rank = next((idx + 1 for idx, doc in enumerate(ids) if doc in expected), None)
            mrr = 1.0 / first_rank if first_rank else 0.0
            ndcg = ndcg_at_5(expected, ids)
            r3.append(recall3)
            r1.append(recall1)
            mrr_scores.append(mrr)
            ndcgs.append(ndcg)
            detail = {
                "recall@3": round(recall3, 4),
                "recall@1": round(recall1, 4),
                "mrr": round(mrr, 4),
                "ndcg@5": round(ndcg, 4),
            }
            print(f"[{i:02d}/{len(rows)}] {row['id']} {row['type']} ranked={ids[:3]} metrics={detail}")
        else:
            threshold = (
                args.vector_refuse_threshold
                if args.backend == "vector"
                else args.keyword_refuse_threshold
            )
            refused = top_score < threshold
            refusals.append(refused)
            detail = {"refused": refused, "top_score": round(float(top_score), 4)}
            print(
                f"[{i:02d}/{len(rows)}] {row['id']} unanswerable "
                f"top_score={top_score:.4f} refused={refused}"
            )

        details.append(
            {
                "id": row["id"],
                "type": row["type"],
                "query": row["query"],
                "ranked": ids,
                **detail,
            }
        )

    n = len(r3)
    summary = {
        "backend": args.backend,
        "n_answerable": n,
        "n_unanswerable": len(refusals),
        "recall@3": round(sum(r3) / n, 4) if n else 0.0,
        "recall@1": round(sum(r1) / n, 4) if n else 0.0,
        "mrr": round(sum(mrr_scores) / n, 4) if n else 0.0,
        "ndcg@5": round(sum(ndcgs) / n, 4) if n else 0.0,
        "refusal_accuracy": round(sum(refusals) / len(refusals), 4) if refusals else 0.0,
    }
    print("summary:", json.dumps(summary, ensure_ascii=False))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "details": details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()

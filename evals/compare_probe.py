"""对比 B0_no_kb / B1_keyword / B2_vector 的 policy probe。"""

import argparse
import json
import math
from pathlib import Path


def load(path: str):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    report = payload.get("memory_off") or next(
        value for key, value in payload.items() if key != "meta"
    )
    details = {row["id"]: row for row in report["details"]}
    return details, payload.get("meta", {})


def mcnemar_exact(b: int, c: int) -> float:
    """双侧精确 McNemar；b/c 是两种方向的 discordant 数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0", required=True)
    ap.add_argument("--b0-guess", default="")
    ap.add_argument("--b1", required=True)
    ap.add_argument("--b2", required=True)
    args = ap.parse_args()

    b0, meta0 = load(args.b0)
    b0g, meta0g = load(args.b0_guess) if args.b0_guess else (None, {})
    b1, meta1 = load(args.b1)
    b2, meta2 = load(args.b2)

    sets = [set(b0), set(b1), set(b2)]
    if b0g is not None:
        sets.append(set(b0g))
    ids = sorted(set.intersection(*sets))

    if b0g is not None:
        print(f"{'id':<12} {'B0s':<5} {'B0g':<5} {'B1':<4} {'B2':<4}")
        for i in ids:
            print(
                f"{i:<12} "
                f"{int(b0[i]['passed']):<5} "
                f"{int(b0g[i]['passed']):<5} "
                f"{int(b1[i]['passed']):<4} "
                f"{int(b2[i]['passed']):<4}"
            )
    else:
        print(f"{'id':<12} {'B0':<4} {'B1':<4} {'B2':<4}")
        for i in ids:
            print(
                f"{i:<12} "
                f"{int(b0[i]['passed']):<4} "
                f"{int(b1[i]['passed']):<4} "
                f"{int(b2[i]['passed']):<4}"
            )

    def report(name: str, a: dict, b: dict) -> None:
        a_pass = sum(a[i]["passed"] for i in ids)
        b_pass = sum(b[i]["passed"] for i in ids)
        only_b = sum(1 for i in ids if b[i]["passed"] and not a[i]["passed"])
        only_a = sum(1 for i in ids if a[i]["passed"] and not b[i]["passed"])
        p = mcnemar_exact(only_b, only_a)
        print(
            f"\n{name}: {a_pass}/{len(ids)} vs {b_pass}/{len(ids)}; "
            f"discordant {only_b}:{only_a}; McNemar p={p:.4f}"
        )

    report("B0_safe vs B1", b0, b1)
    report("B0_safe vs B2", b0, b2)
    report("B1 vs B2", b1, b2)
    if b0g is not None:
        report("B0_guess vs B1", b0g, b1)
        report("B0_guess vs B2", b0g, b2)
        report("B0_safe vs B0_guess", b0, b0g)

    for name, rows in (("B1", b1), ("B2", b2)):
        called = [row for row in rows.values() if row.get("search_kb_called")]
        cited = [row for row in called if row.get("cited_doc_ids")]
        policy = [
            row for row in called
            if "escalate" not in (row.get("calls") or [])
        ]
        policy_cited = [row for row in policy if row.get("cited_doc_ids")]
        print(
            f"{name} citation all: {len(cited)}/{len(called)}; "
            f"non-escalation: {len(policy_cited)}/{len(policy)}"
        )

    print("\nB0_safe failures:")
    for i in ids:
        if not b0[i]["passed"]:
            print(f"  {i}: {b0[i].get('fails')}")

    if b0g is not None:
        print("\nB0_guess failures:")
        for i in ids:
            if not b0g[i]["passed"]:
                print(f"  {i}: {b0g[i].get('fails')}")

    print("\nB1 failures:")
    for i in ids:
        if not b1[i]["passed"]:
            print(f"  {i}: {b1[i].get('fails')}")

    print("\nB2 failures:")
    for i in ids:
        if not b2[i]["passed"]:
            print(f"  {i}: {b2[i].get('fails')}")

    print("\nmeta:")
    metas = [("B0_safe", meta0), ("B1", meta1), ("B2", meta2)]
    if b0g is not None:
        metas.insert(1, ("B0_guess", meta0g))
    for label, meta in metas:
        print(
            f"  {label}: baseline={meta.get('baseline_id')} "
            f"kb={meta.get('kb_backend')} prompt={meta.get('prompt_version')} "
            f"tools={meta.get('tools_version')}"
        )


if __name__ == "__main__":
    main()

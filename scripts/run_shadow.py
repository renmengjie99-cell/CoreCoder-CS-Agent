"""Day24: shadow 统计（只记录，不改回答）。

用法：
    python scripts/run_shadow.py \
      --guards guards/candidates \
      --scenarios evals/scenarios.jsonl \
      --split dev \
      --positive-ids tau-007 \
      --out shadow_stats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from guards.loader import GuardRegistry


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guards", default="guards/candidates")
    ap.add_argument("--scenarios", default="evals/scenarios.jsonl")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--positive-ids", default="")
    ap.add_argument("--all-positive", action="store_true")
    ap.add_argument("--out", default="shadow_stats.json")
    args = ap.parse_args()

    positives = {x.strip() for x in args.positive_ids.split(",") if x.strip()}
    rows = [
        row
        for row in _load_jsonl(Path(args.scenarios))
        if not args.split or row.get("split") == args.split
    ]
    registry = GuardRegistry(
        directory=args.guards,
        mode="shadow",
        stats_path=args.out,
    )

    details = []
    for row in rows:
        text = "\n".join(
            turn
            for session in row.get("sessions", [])
            for turn in session
        )
        expected = args.all_positive or row.get("id") in positives
        hits = registry.evaluate(text, expected=expected)
        details.append(
            {
                "id": row.get("id"),
                "expected": expected,
                "triggered": bool(hits),
                "guards": [hit["guard_id"] for hit in hits],
            }
        )

    stats = dict(registry.stats)
    stats.update(
        {
            "guards_dir": args.guards,
            "split": args.split,
            "positive_ids": sorted(positives),
            "all_positive": args.all_positive,
            "support": len(rows) if args.all_positive else len(positives),
            "extra_token_estimate": 0,
            "extra_tool_calls": 0,
            "over_escalation": 0,
            "note": "shadow only records; it does not change prompt/tool or answer.",
        }
    )
    registry.stats = stats
    registry.write_stats()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"wrote {registry.stats_path}")


if __name__ == "__main__":
    main()

"""Day24: tool suite 的 oracle / empty 判分 sanity check。

这不是模型评测，也不是 CS Agent 工具评测：
- oracle 直接执行 expected_actions，应该 100%；
- empty 什么都不做，应该 0%；
- 两者用来验证 tool suite 的判分器和数据 schema。

用法：
    python scripts/run_public_tool_oracle.py \
      --suite evals/public_suite/scenarios_public_tool.jsonl \
      --out evals/results/oracle_public.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _action_key(action: dict) -> tuple[str, str]:
    return (
        str(action.get("name") or ""),
        json.dumps(action.get("arguments") or {}, sort_keys=True, ensure_ascii=False),
    )


def _match(expected: list[dict], predicted: list[dict]) -> bool:
    if not expected:
        return False
    return [_action_key(a) for a in expected] == [_action_key(a) for a in predicted]


def run(rows: list[dict]) -> dict:
    details = []
    by_split = defaultdict(lambda: {"total": 0, "oracle": 0, "empty": 0})
    schema_errors = []

    for row in rows:
        expected = row.get("expected_actions") or []
        split = str(row.get("split") or "unknown")
        for action in expected:
            if not isinstance(action, dict) or not action.get("name"):
                schema_errors.append(
                    {"id": row.get("id"), "error": "action missing name"}
                )
                break
            if not isinstance(action.get("arguments"), dict):
                schema_errors.append(
                    {"id": row.get("id"), "error": "arguments is not object"}
                )
                break

        oracle_ok = _match(expected, expected)
        empty_ok = _match(expected, [])
        by_split[split]["total"] += 1
        by_split[split]["oracle"] += int(oracle_ok)
        by_split[split]["empty"] += int(empty_ok)
        details.append(
            {
                "id": row.get("id"),
                "split": split,
                "source": row.get("source"),
                "expected_actions": len(expected),
                "oracle_ok": oracle_ok,
                "empty_ok": empty_ok,
            }
        )

    total = len(details)
    oracle_hits = sum(1 for d in details if d["oracle_ok"])
    empty_hits = sum(1 for d in details if d["empty_ok"])
    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": "tool suite judge/oracle sanity check; not a model eval",
            "not_cs_agent_eval": True,
            "note": "tau2-bench tools are not mapped to our CS tools yet.",
        },
        "summary": {
            "total": total,
            "oracle_correct": oracle_hits,
            "oracle_accuracy": round(oracle_hits / total, 4) if total else 0.0,
            "empty_correct": empty_hits,
            "empty_accuracy": round(empty_hits / total, 4) if total else 0.0,
            "schema_errors": len(schema_errors),
            "schema_error_examples": schema_errors[:5],
        },
        "by_split": {
            key: {
                **value,
                "oracle_accuracy": round(value["oracle"] / value["total"], 4)
                if value["total"]
                else 0.0,
                "empty_accuracy": round(value["empty"] / value["total"], 4)
                if value["total"]
                else 0.0,
            }
            for key, value in sorted(by_split.items())
        },
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        default="evals/public_suite/scenarios_public_tool.jsonl",
    )
    ap.add_argument("--out", default="evals/results/oracle_public.json")
    args = ap.parse_args()

    rows = _load_jsonl(Path(args.suite))
    report = run(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(json.dumps(report["by_split"], ensure_ascii=False, indent=2))
    print(f"wrote {out}")
    raise SystemExit(0 if report["summary"]["oracle_accuracy"] == 1.0 else 1)


if __name__ == "__main__":
    main()

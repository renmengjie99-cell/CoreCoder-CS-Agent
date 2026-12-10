"""Build public intent/tool suites from downloaded public data.

This is a data-conversion step only. It does not call the Agent or an LLM.

Default is a deterministic capped suite for affordable public-dev/public-test
runs. Use --full to include every official example.

Outputs:
  evals/public_suite/scenarios_public_intent.jsonl
  evals/public_suite/scenarios_public_tool.jsonl
  public_data/manifests/public_suite.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "public_data" / "raw"
SUITE = ROOT / "evals" / "public_suite"
MANIFESTS = ROOT / "public_data" / "manifests"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clinc_rows(limit: int | None) -> list[dict]:
    path = RAW / "clinc150" / "data_full.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for split, in_key, oos_key in (
        ("public-dev", "val", "oos_val"),
        ("public-test", "test", "oos_test"),
    ):
        normal = data.get(in_key, [])
        oos = data.get(oos_key, [])
        if limit is None:
            chosen_normal, chosen_oos = normal, oos
        else:
            n_oos = min(len(oos), max(1, limit // 5))
            n_normal = max(0, limit - n_oos)
            chosen_normal = normal[:n_normal]
            chosen_oos = oos[:n_oos]
        for idx, (text, intent) in enumerate(chosen_normal):
            rows.append(
                {
                    "id": f"pub-clinc-{split}-{idx:04d}",
                    "source": "clinc150",
                    "source_url": "https://github.com/clinc/oos-eval",
                    "license": "CC-BY-3.0",
                    "language": "en",
                    "split": split,
                    "category": "intent_routing",
                    "input": text,
                    "expected_intent": intent,
                    "expected_oos": False,
                    "expected_escalation": False,
                    "expected_tools": [],
                    "expected_actions": [],
                    "original_split": in_key,
                    "original_id": idx,
                    "notes": "English intent sample; capability only, not Chinese CS.",
                }
            )
        for idx, (text, intent) in enumerate(chosen_oos):
            rows.append(
                {
                    "id": f"pub-clinc-{split}-oos-{idx:04d}",
                    "source": "clinc150",
                    "source_url": "https://github.com/clinc/oos-eval",
                    "license": "CC-BY-3.0",
                    "language": "en",
                    "split": split,
                    "category": "intent_routing",
                    "input": text,
                    "expected_intent": intent,
                    "expected_oos": True,
                    "expected_escalation": False,
                    "expected_tools": [],
                    "expected_actions": [],
                    "original_split": oos_key,
                    "original_id": idx,
                    "notes": "English OOS sample; tests abstention/routing.",
                }
            )
    return rows


def _massive_rows(limit: int | None) -> list[dict]:
    path = RAW / "massive" / "1.0" / "data" / "zh-CN.jsonl"
    split_map = {"dev": "public-dev", "test": "public-test"}
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        partition = item.get("partition")
        if partition not in split_map:
            continue
        rows.append(
            {
                "id": f"pub-massive-{split_map[partition]}-{len(rows):04d}",
                "source": "massive_zh",
                "source_url": "https://huggingface.co/datasets/AmazonScience/massive",
                "license": "CC-BY-4.0",
                "language": "zh-CN",
                "split": split_map[partition],
                "category": "intent_routing",
                "input": item.get("utt"),
                "expected_intent": item.get("intent"),
                "expected_oos": False,
                "expected_escalation": False,
                "expected_tools": [],
                "expected_actions": [],
                "original_split": partition,
                "original_id": item.get("id"),
                "scenario": item.get("scenario"),
                "notes": "Chinese intent sample; not real customer-service dialogue.",
            }
        )
        if limit is not None and sum(
            1 for row in rows if row["split"] == split_map[partition]
        ) >= limit:
            # Continue scanning only until both partitions have enough rows;
            # simplest deterministic cap is implemented below.
            continue
    if limit is not None:
        out = []
        counts = Counter()
        for row in rows:
            if counts[row["split"]] >= limit:
                continue
            counts[row["split"]] += 1
            out.append(row)
        rows = out
    return rows


def _tau2_rows(limit: int | None) -> tuple[list[dict], int]:
    tasks_path = (
        RAW
        / "tau2"
        / "tau2-bench-main"
        / "data"
        / "tau2"
        / "domains"
        / "retail"
        / "tasks.json"
    )
    split_path = (
        RAW
        / "tau2"
        / "tau2-bench-main"
        / "data"
        / "tau2"
        / "domains"
        / "retail"
        / "split_tasks.json"
    )
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    by_id = {str(task.get("id")): task for task in tasks}
    rows = []
    skipped_no_actions = 0
    for official_split, public_split in (
        ("train", "public-dev"),
        ("test", "public-test"),
    ):
        ids = splits.get(official_split, [])
        if limit is not None:
            ids = ids[:limit]
        for idx, task_id in enumerate(ids):
            task = by_id.get(str(task_id))
            if not task:
                continue
            instructions = (
                (task.get("user_scenario") or {}).get("instructions") or {}
            )
            actions = (
                (task.get("evaluation_criteria") or {}).get("actions") or []
            )
            if not actions:
                skipped_no_actions += 1
                continue
            rows.append(
                {
                    "id": f"pub-tau2-{public_split}-{idx:04d}",
                    "source": "tau2_bench_retail",
                    "source_url": "https://github.com/sierra-research/tau2-bench",
                    "license": "MIT",
                    "language": "en",
                    "split": public_split,
                    "category": "tool_task",
                    "input": instructions.get("reason_for_call") or "",
                    "expected_intent": None,
                    "expected_oos": False,
                    "expected_escalation": None,
                    "expected_tools": sorted(
                        {
                            action.get("name")
                            for action in actions
                            if action.get("name")
                        }
                    ),
                    "expected_actions": [
                        {
                            "name": action.get("name"),
                            "arguments": action.get("arguments"),
                        }
                        for action in actions
                    ],
                    "original_split": official_split,
                    "original_id": task.get("id"),
                    "gold_db": (
                        "public_data/raw/tau2/tau2-bench-main/data/tau2/"
                        "domains/retail/db.json"
                    ),
                    "policy_doc": (
                        "public_data/raw/tau2/tau2-bench-main/data/tau2/"
                        "domains/retail/policy.md"
                    ),
                    "notes": "English retail tool task; not mapped to our CS tools yet.",
                }
            )
    return rows, skipped_no_actions


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--max-per-split",
        type=int,
        default=200,
        help="每个 source 每个 public split 的 cap；0 表示 full",
    )
    ap.add_argument("--full", action="store_true", help="转换全部官方 split")
    ap.add_argument(
        "--suffix",
        default="",
        help="输出文件后缀；例如 _full，避免覆盖 capped suite",
    )
    args = ap.parse_args()
    limit = None if args.full or args.max_per_split <= 0 else args.max_per_split
    suffix = args.suffix
    intent_path = SUITE / f"scenarios_public_intent{suffix}.jsonl"
    tool_path = SUITE / f"scenarios_public_tool{suffix}.jsonl"

    intent = _clinc_rows(limit) + _massive_rows(limit)
    tool, skipped_no_actions = _tau2_rows(limit)
    _write_jsonl(intent_path, intent)
    _write_jsonl(tool_path, tool)

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "public intent/tool suite; not yet a model result",
        "variant": "full" if limit is None else f"cap_{limit}",
        "limit_per_source_split": "full" if limit is None else limit,
        "files": {
            "intent": {
                "path": str(intent_path.relative_to(ROOT)),
                "sha256": sha(intent_path),
                "count": len(intent),
            },
            "tool": {
                "path": str(tool_path.relative_to(ROOT)),
                "sha256": sha(tool_path),
                "count": len(tool),
            },
        },
        "counts": {
            "intent_by_source": dict(Counter(row["source"] for row in intent)),
            "intent_by_split": dict(Counter(row["split"] for row in intent)),
            "intent_by_language": dict(Counter(row["language"] for row in intent)),
            "tool_by_split": dict(Counter(row["split"] for row in tool)),
            "tool_by_language": dict(Counter(row["language"] for row in tool)),
            "tool_skipped_no_actions": skipped_no_actions,
        },
        "licenses": {
            "clinc150": "CC-BY-3.0",
            "massive_zh": "CC-BY-4.0",
            "tau2_bench_retail": "MIT",
        },
        "rag_suite": "pending: DuReader/public regulations not converted",
        "notes": [
            "public-test is frozen and must not be used for prompt tuning.",
            "English data proves capability, not Chinese customer-service quality.",
            "tau2 tool tasks are not yet mapped to our CS tools.",
            "This step does not run the Agent.",
        ],
    }
    manifest_path = MANIFESTS / f"public_suite{suffix}.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print(f"intent -> {intent_path}")
    print(f"tool   -> {tool_path}")
    print(f"manifest -> {manifest_path}")


if __name__ == "__main__":
    main()

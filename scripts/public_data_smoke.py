"""Day 22 · public-data smoke checks.

只验证公开数据能否被解析、字段是否完整、语言/来源是否分开；
不调用 Agent、不调用 LLM、不跑正式 benchmark。

运行：
    python scripts/public_data_smoke.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


REQUIRED = {
    "id",
    "source",
    "license",
    "language",
    "split",
    "category",
    "input",
    "expected_intent",
    "expected_oos",
    "expected_actions",
    "expected_tools",
}


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_raw(manifest: dict, manifest_path: Path) -> tuple[dict, list[dict]]:
    root = manifest_path.resolve().parents[2]
    results = {}
    errors = []
    for name, item in (manifest.get("files") or {}).items():
        path = root / item["path"]
        if not path.exists():
            errors.append({"file": name, "error": "missing"})
            continue
        actual = _sha(path)
        ok = actual == item.get("sha256")
        parsed = None
        if path.suffix == ".json":
            try:
                json.loads(path.read_text(encoding="utf-8"))
                parsed = "json_ok"
            except Exception as exc:  # noqa: BLE001
                errors.append({"file": name, "error": f"json_parse:{type(exc).__name__}"})
        elif path.suffix == ".jsonl":
            try:
                count = sum(
                    1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
                )
                parsed = f"jsonl_ok:{count}"
            except Exception as exc:  # noqa: BLE001
                errors.append({"file": name, "error": f"jsonl_parse:{type(exc).__name__}"})
        results[name] = {
            "path": str(path),
            "sha256_ok": ok,
            "parsed": parsed,
        }
        if not ok:
            errors.append({"file": name, "error": "sha256_mismatch"})
    return results, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        default="evals/public_suite/scenarios_public_smoke.jsonl",
    )
    ap.add_argument(
        "--manifest",
        default="public_data/manifests/datasets.json",
    )
    ap.add_argument(
        "--out",
        default="evals/results/public/public_data_smoke.json",
    )
    args = ap.parse_args()

    suite_path = Path(args.suite)
    rows = _load_jsonl(suite_path)
    errors = []
    ids = set()

    for row in rows:
        missing = sorted(REQUIRED - set(row))
        if missing:
            errors.append({"id": row.get("id"), "error": f"missing={missing}"})
        if row.get("id") in ids:
            errors.append({"id": row.get("id"), "error": "duplicate_id"})
        ids.add(row.get("id"))
        if not str(row.get("input") or "").strip():
            errors.append({"id": row.get("id"), "error": "empty_input"})
        if row.get("source") == "tau2_bench_retail" and not row.get("expected_actions"):
            errors.append({"id": row.get("id"), "error": "tau2_no_actions"})

    by_source = Counter(row.get("source") for row in rows)
    by_language = Counter(row.get("language") for row in rows)
    by_category = Counter(row.get("category") for row in rows)
    labels = {
        row.get("source"): {
            "expected_intent_nonempty": sum(
                1
                for item in rows
                if item.get("source") == row.get("source")
                and item.get("expected_intent")
            ),
            "expected_actions_nonempty": sum(
                1
                for item in rows
                if item.get("source") == row.get("source")
                and item.get("expected_actions")
            ),
        }
        for row in rows
    }

    manifest_path = Path(args.manifest)
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    raw_files, raw_errors = _check_raw(manifest, manifest_path)
    errors.extend(raw_errors)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "suite": str(suite_path),
        "manifest": str(manifest_path),
        "status": "pass" if not errors else "fail",
        "total": len(rows),
        "by_source": dict(by_source),
        "by_language": dict(by_language),
        "by_category": dict(by_category),
        "labels": labels,
        "manifest_files": {
            key: value.get("sha256")
            for key, value in (manifest.get("files") or {}).items()
        },
        "raw_files": raw_files,
        "errors": errors,
        "notes": [
            "This is a data-plumbing smoke, not a model benchmark.",
            "English data proves capability only, not Chinese customer-service quality.",
            "JDDC / real customer-service dialogue is not included.",
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"status={report['status']} total={report['total']}")
    print(f"by_source={report['by_source']}")
    print(f"by_language={report['by_language']}")
    print(f"errors={len(errors)}")
    if errors:
        for error in errors[:20]:
            print(f"  {error}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

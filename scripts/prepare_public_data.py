"""Build a small public-data smoke suite from downloaded CLINC150/MASSIVE/tau2.

This script only reads JSON/JSONL samples. It does not run the Agent and does
not call an LLM.

Inputs (already downloaded):
  public_data/raw/clinc150/data_full.json
  public_data/raw/massive/1.0/data/zh-CN.jsonl
  public_data/raw/tau2/tau2-bench-main/data/tau2/domains/retail/tasks.json

Outputs:
  public_data/manifests/datasets.json
  public_data/processed/public_smoke.jsonl
  evals/public_suite/scenarios_public_smoke.jsonl
  PUBLIC_DATA_CARD.md
  public_data/licenses/*
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "public_data" / "raw"
PROCESSED = ROOT / "public_data" / "processed"
SUITE = ROOT / "evals" / "public_suite"
LICENSES = ROOT / "public_data" / "licenses"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clinc_samples(limit: int) -> list[dict]:
    path = RAW / "clinc150" / "data_full.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for split_name, source_split in (("test", "test"), ("oos_test", "oos")):
        for text, intent in data.get(split_name, [])[:limit]:
            suffix = "oos" if source_split == "oos" else "in"
            rows.append(
                {
                    "id": f"pub-clinc-{len(rows)+1:04d}-{suffix}",
                    "source": "clinc150",
                    "source_url": "https://github.com/clinc/oos-eval",
                    "license": "CC-BY-3.0",
                    "language": "en",
                    "split": "public-smoke",
                    "category": "intent_routing",
                    "input": text,
                    "expected_intent": intent,
                    "expected_oos": source_split == "oos",
                    "expected_actions": [],
                    "expected_tools": [],
                    "original_split": split_name,
                    "notes": "English intent/OOS sample; capability only, not Chinese CS.",
                }
            )
    return rows


def massive_samples(limit: int) -> list[dict]:
    path = RAW / "massive" / "1.0" / "data" / "zh-CN.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("partition") != "test":
            continue
        rows.append(
            {
                "id": f"pub-massive-zh-{len(rows)+1:04d}",
                "source": "massive_zh",
                "source_url": "https://huggingface.co/datasets/AmazonScience/massive",
                "license": "CC-BY-4.0",
                "language": "zh-CN",
                "split": "public-smoke",
                "category": "intent_routing",
                "input": item.get("utt"),
                "expected_intent": item.get("intent"),
                "expected_oos": False,
                "expected_actions": [],
                "expected_tools": [],
                "original_id": item.get("id"),
                "scenario": item.get("scenario"),
                "notes": "Chinese intent sample; not real customer-service dialogue.",
            }
        )
        if len(rows) >= limit:
            break
    return rows


def tau2_samples(limit: int) -> list[dict]:
    path = (
        RAW
        / "tau2"
        / "tau2-bench-main"
        / "data"
        / "tau2"
        / "domains"
        / "retail"
        / "tasks.json"
    )
    tasks = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for task in tasks[:limit]:
        instructions = (
            (task.get("user_scenario") or {}).get("instructions") or {}
        )
        actions = (
            (task.get("evaluation_criteria") or {}).get("actions") or []
        )
        rows.append(
            {
                "id": f"pub-tau2-retail-{len(rows)+1:04d}",
                "source": "tau2_bench_retail",
                "source_url": "https://github.com/sierra-research/tau2-bench",
                "license": "MIT",
                "language": "en",
                "split": "public-smoke",
                "category": "tool_task",
                "input": instructions.get("reason_for_call") or "",
                "expected_intent": None,
                "expected_oos": False,
                "expected_actions": [
                    {
                        "name": action.get("name"),
                        "arguments": action.get("arguments"),
                    }
                    for action in actions
                ],
                "expected_tools": sorted(
                    {action.get("name") for action in actions if action.get("name")}
                ),
                "original_id": task.get("id"),
                "notes": "English retail tool task; capability only, not Chinese CS.",
            }
        )
    return rows


def copy_licenses() -> None:
    LICENSES.mkdir(parents=True, exist_ok=True)
    copies = [
        (RAW / "massive" / "1.0" / "LICENSE", "massive-LICENSE.txt"),
        (RAW / "massive" / "1.0" / "NOTICE.md", "massive-NOTICE.md"),
        (RAW / "tau2" / "tau2-bench-main" / "LICENSE", "tau2-LICENSE.txt"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copyfile(src, LICENSES / dst)
    (LICENSES / "clinc150.md").write_text(
        "# CLINC150 license record\n\n"
        "Source: https://github.com/clinc/oos-eval\n"
        "License: CC BY 3.0 (verify at the official repository before redistribution).\n"
        "This project stores only small smoke samples; raw data is ignored by git.\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clinc-limit", type=int, default=8)
    ap.add_argument("--massive-limit", type=int, default=8)
    ap.add_argument("--tau2-limit", type=int, default=5)
    args = ap.parse_args()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    SUITE.mkdir(parents=True, exist_ok=True)
    MANIFEST = ROOT / "public_data" / "manifests"
    MANIFEST.mkdir(parents=True, exist_ok=True)

    rows = (
        clinc_samples(args.clinc_limit)
        + massive_samples(args.massive_limit)
        + tau2_samples(args.tau2_limit)
    )

    out_lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    (PROCESSED / "public_smoke.jsonl").write_text(
        "\n".join(out_lines) + "\n", encoding="utf-8"
    )
    (SUITE / "scenarios_public_smoke.jsonl").write_text(
        "\n".join(out_lines) + "\n", encoding="utf-8"
    )

    files = {
        "clinc150": RAW / "clinc150" / "data_full.json",
        "massive_zh": RAW / "massive" / "1.0" / "data" / "zh-CN.jsonl",
        "tau2_retail_tasks": (
            RAW
            / "tau2"
            / "tau2-bench-main"
            / "data"
            / "tau2"
            / "domains"
            / "retail"
            / "tasks.json"
        ),
        "tau2_retail_db": (
            RAW
            / "tau2"
            / "tau2-bench-main"
            / "data"
            / "tau2"
            / "domains"
            / "retail"
            / "db.json"
        ),
    }
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "public data smoke; not a final benchmark",
        "files": {
            name: {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha(path),
            }
            for name, path in files.items()
        },
        "smoke_counts": dict(Counter(row["source"] for row in rows)),
        "languages": dict(Counter(row["language"] for row in rows)),
        "source_urls": {
            "clinc150": "https://github.com/clinc/oos-eval",
            "massive_zh": "https://huggingface.co/datasets/AmazonScience/massive",
            "tau2_bench_retail": "https://github.com/sierra-research/tau2-bench",
        },
        "licenses": {
            "clinc150": "CC-BY-3.0",
            "massive_zh": "CC-BY-4.0",
            "tau2_bench_retail": "MIT",
        },
        "raw_in_git": False,
        "notes": [
            "Only small samples are converted.",
            "English data proves capability, not Chinese customer-service quality.",
            "No JDDC / real customer-service dialogue is included.",
        ],
    }
    (MANIFEST / "datasets.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    copy_licenses()
    card = f"""# PUBLIC_DATA_CARD · CoreCoder-CS-Agent

- 生成日期：2026-12-09
- 用途：Day22 public-data smoke，不是最终 public benchmark
- 状态：smoke only；raw 数据不进 git

## Sources

| Source | URL | Language | License | Local file | Smoke rows |
|---|---|---|---|---:|---:|
| CLINC150 | https://github.com/clinc/oos-eval | en | CC-BY-3.0 | `public_data/raw/clinc150/data_full.json` | {len(clinc_samples(args.clinc_limit))} |
| MASSIVE zh-CN | https://huggingface.co/datasets/AmazonScience/massive | zh-CN | CC-BY-4.0 | `public_data/raw/massive/1.0/data/zh-CN.jsonl` | {len(massive_samples(args.massive_limit))} |
| τ²-bench retail | https://github.com/sierra-research/tau2-bench | en | MIT | `public_data/raw/tau2/.../retail/tasks.json` | {len(tau2_samples(args.tau2_limit))} |

## Smoke output

- `evals/public_suite/scenarios_public_smoke.jsonl`
- `public_data/processed/public_smoke.jsonl`
- `public_data/manifests/datasets.json`
- `evals/results/public/public_data_smoke.json`

## 口径

- CLINC150 只测英文 intent/OOS；
- MASSIVE zh-CN 只测中文 intent；
- τ²-bench retail 只测英文 tool/task 结构；
- 不把英文数据冒充中文客服；
- 不合成一个总分；
- 没有 JDDC 真实客服对话，这是当前缺口。

## 已知缺口

- 未跑 public model eval；
- 未做 public intent/tool/RAG suite 全量转换；
- 未接入 DuReader 和公开法规 KB；
- raw 文件未纳入版本控制。
"""
    (ROOT / "PUBLIC_DATA_CARD.md").write_text(card, encoding="utf-8")
    print(f"wrote {len(rows)} smoke rows")
    print(f"counts: {dict(Counter(row['source'] for row in rows))}")
    print(f"manifest: {MANIFEST / 'datasets.json'}")
    print(f"suite: {SUITE / 'scenarios_public_smoke.jsonl'}")


if __name__ == "__main__":
    main()

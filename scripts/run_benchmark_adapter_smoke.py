"""Day25: τ²/BFCL adapter smoke（不调用模型）。

τ² 已有公开数据 → 校验 10 条 schema。
BFCL 未下载 → 明确标 pending，不伪造。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _load(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def check_tau2(limit: int = 10) -> dict:
    path = Path("evals/public_suite/scenarios_public_tool_cs.jsonl")
    rows = _load(path)[:limit]
    errors = []
    for row in rows:
        for key in ("id", "input", "expected_tools_cs", "expected_actions"):
            if not row.get(key):
                errors.append(f"{row.get('id')}: missing {key}")
                break
    return {
        "suite": "tau2_retail",
        "path": str(path),
        "status": "pass" if not errors else "fail",
        "checked": len(rows),
        "errors": errors,
    }


def check_bfcl() -> dict:
    path = Path("public_data/raw/bfcl")
    if not path.exists():
        return {
            "suite": "bfcl",
            "path": str(path),
            "status": "pending",
            "reason": "BFCL raw data not downloaded; adapter schema not validated.",
        }
    return {
        "suite": "bfcl",
        "path": str(path),
        "status": "present",
        "reason": "data present; run adapter smoke in a later step.",
    }


def main() -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "not_model_eval": True,
        "results": [check_tau2(), check_bfcl()],
    }
    out = Path("evals/results/public/benchmarks/adapter_smoke.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

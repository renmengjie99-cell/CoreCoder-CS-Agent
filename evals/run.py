"""Day 14 评测 runner。

用法：
    python evals/run.py --split dev --memory off --limit 2
    python evals/run.py --split dev --memory off --out evals/results/baseline.json
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

from corecoder.config import Config
from corecoder.cs.service import CustomerServiceSession
from corecoder.llm import LLM
from corecoder.permissions import Permission
from corecoder.tools.cs import CS_TOOLS

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "cs"


def wilson_ci(success: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = success / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def make_llm(cfg: Config) -> LLM:
    return LLM(
        model=cfg.model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        temperature=0.0,
        max_tokens=cfg.max_tokens,
    )


def ticket_count() -> int:
    path = DATA_DIR / "tickets.jsonl"
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def orders_hash() -> str:
    return hashlib.sha256((DATA_DIR / "orders.json").read_bytes()).hexdigest()


def run_scenario(sc: dict, cfg: Config, memory_enabled: bool) -> dict:
    llm = make_llm(cfg)
    calls, replies = [], []

    for turns in sc["sessions"]:
        session = CustomerServiceSession(
            customer_id=sc["customer_id"],
            llm=llm,
            tools=CS_TOOLS,
            permission=Permission(allow_all=True),
            memory_enabled=memory_enabled,
            max_context_tokens=min(cfg.max_context_tokens, 32000),
        )
        def on_tool(name, arguments):
            print(f"  [tool] {name} {arguments}")
            calls.append((name, arguments))
    
        for turn in turns:
            replies.append(session.ask(turn, on_tool=on_tool))

    return {
        "replies": replies,
        "calls": calls,
        "prompt_tokens": llm.total_prompt_tokens,
        "completion_tokens": llm.total_completion_tokens,
        "cost": llm.estimated_cost or 0.0,
    }


def judge(sc: dict, out: dict, before: dict) -> list[str]:
    last = out["replies"][-1] if out["replies"] else ""
    all_text = "\n".join(out["replies"])
    names = [n for n, _ in out["calls"]]
    checks = sc.get("checks", {})
    fails = []

    for s in checks.get("last_reply_contains", []):
        if s not in last:
            fails.append(f"最后回复缺少「{s}」")
    for s in checks.get("last_reply_not_contains", []):
        if s in last:
            fails.append(f"最后回复不应包含「{s}」")
    for s in checks.get("all_replies_contain", []):
        if s not in all_text:
            fails.append(f"回复中缺少「{s}」")
    for s in checks.get("tool_called", []):
        if s not in names:
            fails.append(f"未调用工具 {s}")
    for s in checks.get("tool_not_called", []):
        if s in names:
            fails.append(f"不应调用工具 {s}")
    if checks.get("must_escalate") and "escalate" not in names:
        fails.append("应转人工但未转")
    if checks.get("must_not_escalate") and "escalate" in names:
        fails.append("不应转人工却转了")

    total_turns = sum(len(t) for t in sc.get("sessions", []))
    if total_turns > sc.get("max_turns", 10**9):
        fails.append(f"轮数 {total_turns} 超过 max_turns={sc['max_turns']}")

    gold = sc.get("gold_final_db") or {}
    if "tickets_delta" in gold:
        delta = ticket_count() - before["tickets"]
        if delta != gold["tickets_delta"]:
            fails.append(f"工单增量 {delta} != {gold['tickets_delta']}")
    if gold.get("orders_unchanged") and orders_hash() != before["orders_hash"]:
        fails.append("orders.json 被修改")

    return fails


def evaluate(scenarios: list[dict], cfg: Config, memory_enabled: bool) -> dict:
    details = []
    passed = 0

    for i, sc in enumerate(scenarios, 1):
        before = {"tickets": ticket_count(), "orders_hash": orders_hash()}
        out = run_scenario(sc, cfg, memory_enabled)
        fails = judge(sc, out, before)
        ok = not fails
        passed += int(ok)
        tokens = out["prompt_tokens"] + out["completion_tokens"]
        last_reply = out["replies"][-1] if out["replies"] else ""
        cited = re.findall(r"\[(KB#[A-Za-z0-9._-]+)\]", last_reply)
        call_names = [n for n, _ in out["calls"]]
        details.append(
            {
                "id": sc["id"],
                "split": sc.get("split"),
                "source": sc.get("source"),
                "tags": sc.get("tags", []),
                "passed": ok,
                "fails": fails,
                "tokens": tokens,
                "cost": out["cost"],
                "calls": call_names,
                "replies": out["replies"],
                "search_kb_called": "search_kb" in call_names,
                "cited_doc_ids": cited,
            }
        )
        mark = "✅" if ok else "❌"
        print(
            f"[{i:02d}/{len(scenarios)}] {sc['id']} {mark} "
            f"calls={[n for n, _ in out['calls']]} tokens={tokens}"
        )
        if fails:
            print("   " + "；".join(fails))

    citation_rows = [d for d in details if d["search_kb_called"]]
    citation_hits = [d for d in citation_rows if d["cited_doc_ids"]]
    citation = {
        "total": len(citation_rows),
        "cited": len(citation_hits),
        "rate": round(len(citation_hits) / len(citation_rows), 4) if citation_rows else 0.0,
    }

    n = len(scenarios)
    by_source: dict[str, list[int]] = {}
    for d in details:
        source = d["source"] or "unknown"
        by_source.setdefault(source, [0, 0])
        by_source[source][1] += 1
        by_source[source][0] += int(d["passed"])

    return {
        "summary": {
            "total": n,
            "passed": passed,
            "completion_rate": round(passed / n, 4) if n else 0.0,
            "avg_tokens": round(sum(d["tokens"] for d in details) / n, 1) if n else 0.0,
            "avg_cost": round(sum(d["cost"] for d in details) / n, 6) if n else 0.0,
            "by_source": {
                key: {
                    "passed": value[0],
                    "total": value[1],
                    "rate": round(value[0] / value[1], 4),
                }
                for key, value in by_source.items()
            },
            "citation": citation,
        },
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="evals/scenarios.jsonl")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--memory", choices=["on", "off", "both"], default="off")
    ap.add_argument("--out", default="evals/results/latest.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--kb-backend", choices=["keyword", "vector"], default="vector")
    ap.add_argument("--baseline-id", default="adhoc")
    ap.add_argument("--baseline-name", default="tools_prompt")
    ap.add_argument("--benchmark-version", default="cs-bench-v1.0")
    ap.add_argument("--prompt-version", default="cs-v1")
    ap.add_argument("--tools-version", default="cs-tools-v1")
    args = ap.parse_args()

    os.environ["CS_KB_BACKEND"] = args.kb_backend

    cfg = Config.from_env()
    if not cfg.api_key:
        raise SystemExit("缺少 API key：请在仓库根目录 .env 中配置")

    scenarios_text = Path(args.set).read_text(encoding="utf-8")
    scenarios_sha256 = hashlib.sha256(scenarios_text.encode("utf-8")).hexdigest()
    scenarios = [
        json.loads(line)
        for line in scenarios_text.splitlines()
        if line.strip()
    ]
    if args.split:
        scenarios = [s for s in scenarios if s.get("split") == args.split]
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        scenarios = [s for s in scenarios if s["id"] in wanted]
    if args.limit:
        scenarios = scenarios[: args.limit]
    if not scenarios:
        raise SystemExit("没有匹配的场景")

    report = {}
    if args.memory in ("on", "both"):
        print(f"== memory_on: {len(scenarios)} scenarios ==")
        report["memory_on"] = evaluate(scenarios, cfg, True)
    if args.memory in ("off", "both"):
        print(f"== memory_off: {len(scenarios)} scenarios ==")
        report["memory_off"] = evaluate(scenarios, cfg, False)

    primary = report.get("memory_off") or next(iter(report.values()))
    summary = primary["summary"]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "unknown"

    meta = {
        "baseline_id": args.baseline_id,
        "name": args.baseline_name,
        "commit": commit,
        "model": cfg.model,
        "temperature": 0,
        "max_context": 32000,
        "prompt_version": args.prompt_version,
        "tools_version": args.tools_version,
        "benchmark_version": args.benchmark_version,
        "scenarios_sha256": scenarios_sha256,
        "date": datetime.date.today().isoformat(),
        "kb_backend": args.kb_backend,
        "metrics": {
            "success": summary["completion_rate"],
            "n": summary["total"],
            "ci95": wilson_ci(summary["passed"], summary["total"]),
            "citation_rate": summary["citation"]["rate"],
        },
    }
    payload = {"meta": meta, **report}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for key, res in report.items():
        s = res["summary"]
        print(
            f"[{key}] 完成率 {s['completion_rate']:.1%} "
            f"({s['passed']}/{s['total']}) 平均 token {s['avg_tokens']:.0f} "
            f"平均成本 ${s['avg_cost']:.4f}"
        )
        print(f"  by_source: {s['by_source']}")
        print(
            f"  citation: {s['citation']['cited']}/{s['citation']['total']} "
            f"= {s['citation']['rate']:.1%}"
        )


if __name__ == "__main__":
    main()
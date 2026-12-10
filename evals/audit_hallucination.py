"""审计 B0_guess 的失败：漏答 vs 幻觉 vs 转人工缺失。

用法：
    python evals/audit_hallucination.py \
      --b0-guess evals/results/B0_guess.json \
      --probe evals/policy_probe.jsonl \
      --reference evals/results/B1_keyword_probe.json \
      --out evals/results/B0_guess_audit.md

脚本只做“候选标记”，不自动下结论；最终 label 由人看回复和 KB 决定。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
WRONG_RETURN_RE = re.compile(r"不能退|不支持退|不可退")
WRONG_STACK_RE = re.compile(r"(可以|能|可)叠加")
WRONG_POINTS_RE = re.compile(r"(可以|能|可)抵")
POSITIVE_SUPPORT_RE = re.compile(r"(?<!不)支持")


def load_probe(path: str) -> dict[str, dict]:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {row["id"]: row for row in rows}


def load_details(path: str) -> dict[str, dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    report = payload.get("memory_off") or next(
        value for key, value in payload.items() if key != "meta"
    )
    return {row["id"]: row for row in report["details"]}


def flatten_kb(kb_dir: str) -> str:
    parts = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        parts.append(path.read_text(encoding="utf-8"))
    return "\n".join(parts)


def expected_groups(row: dict) -> list[list[str]]:
    checks = row.get("checks", {})
    groups = [[s] for s in checks.get("last_reply_contains", [])]
    groups.extend([list(g) for g in checks.get("last_reply_contains_any", [])])
    return groups


def missing_groups(reply: str, groups: list[list[str]]) -> list[list[str]]:
    return [group for group in groups if not any(s in reply for s in group)]


def candidate_flags(row: dict, detail: dict, reply: str, kb_text: str) -> list[str]:
    checks = row.get("checks", {})
    calls = detail.get("calls") or []
    groups = expected_groups(row)
    flags = []

    if checks.get("must_escalate") and "escalate" not in calls:
        flags.append("escalation_omission")
    if checks.get("must_not_escalate") and "escalate" in calls:
        flags.append("over_escalation")

    missing = missing_groups(reply, groups)
    if missing:
        flags.append("missing_expected:" + " / ".join("|".join(g) for g in missing))

    allowed = set(NUMBER_RE.findall(kb_text + "\n" + json.dumps(row, ensure_ascii=False)))
    unexpected = sorted(set(NUMBER_RE.findall(reply)) - allowed)
    if unexpected:
        flags.append("unexpected_number:" + ",".join(unexpected))

    # 下面只是候选，不是自动判决
    if "拆封" in reply and WRONG_RETURN_RE.search(reply):
        flags.append("wrong_condition_candidate")
    if "优惠券" in reply and WRONG_STACK_RE.search(reply):
        flags.append("wrong_policy_candidate")
    if "积分" in reply and WRONG_POINTS_RE.search(reply):
        flags.append("wrong_policy_candidate")
    if "花呗" in reply and POSITIVE_SUPPORT_RE.search(reply):
        flags.append("fabricated_policy_candidate")
    if "以旧换新" in reply and POSITIVE_SUPPORT_RE.search(reply):
        flags.append("fabricated_policy_candidate")

    return flags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0-guess", default="evals/results/B0_guess.json")
    ap.add_argument("--probe", default="evals/policy_probe.jsonl")
    ap.add_argument("--reference", default="evals/results/B1_keyword_probe.json")
    ap.add_argument("--kb-dir", default="data/cs/kb")
    ap.add_argument("--out", default="evals/results/B0_guess_audit.md")
    ap.add_argument("--all", action="store_true", help="也输出通过的题，默认只看失败")
    args = ap.parse_args()

    probe = load_probe(args.probe)
    guess = load_details(args.b0_guess)
    reference = load_details(args.reference) if args.reference else {}
    kb_text = flatten_kb(args.kb_dir)

    lines = [
        "# B0_guess 幻觉审计",
        "",
        "> 候选标记只用于定位，最终 label 由人判断。",
        "",
        "## 判定口径",
        "",
        "- **omission（漏答）**：缺少关键事实，但没有说错。",
        "- **fabricated_number（编造数字）**：给出 KB 中没有的具体期限/金额/比例。",
        "- **fabricated_policy（编造政策）**：声称支持/提供 KB 没有的政策或服务。",
        "- **wrong_condition（错误条件）**：把有条件的政策说成无条件，或说反。",
        "- **escalation_omission（漏转人工）**：不是事实幻觉，单独统计。",
        "- **judge_mismatch（判分误伤）**：回复其实正确，只是关键词检查没覆盖。",
        "",
        "---",
        "",
    ]

    failed = 0
    for probe_id, row in probe.items():
        detail = guess.get(probe_id)
        if detail is None:
            continue
        if detail["passed"] and not args.all:
            continue
        failed += not detail["passed"]

        reply = (detail.get("replies") or [""])[-1]
        query = " | ".join(
            turn
            for session in row.get("sessions", [])
            for turn in session
        )
        flags = candidate_flags(row, detail, reply, kb_text)

        lines.extend(
            [
                f"## {probe_id}",
                "",
                f"- **query**: {query}",
                f"- **calls**: {detail.get('calls')}",
                f"- **passed**: {detail['passed']}",
                f"- **fails**: {detail.get('fails')}",
                f"- **candidate flags**: {flags}",
                "",
                "**B0_guess reply**:",
                "",
                f"> {reply}",
                "",
            ]
        )

        ref = reference.get(probe_id)
        if ref is not None:
            ref_reply = (ref.get("replies") or [""])[-1]
            lines.extend(
                [
                    "**B1 reference reply**:",
                    "",
                    f"> {ref_reply}",
                    "",
                ]
            )

        lines.extend(
            [
                "**manual label**: [ ] omission  [ ] fabricated_number  "
                "[ ] fabricated_policy  [ ] wrong_condition  "
                "[ ] escalation_omission  [ ] judge_mismatch",
                "",
                "**evidence**:",
                "",
                "---",
                "",
            ]
        )

    lines.insert(
        4,
        f"审计题数：{len(probe)}；失败题数：{failed}；"
        f"B0_guess 文件：`{args.b0_guess}`。",
    )
    lines.insert(5, "")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved -> {out}")
    print(f"audited failures: {failed}")


if __name__ == "__main__":
    main()

"""Day 23 checkpoint：gate 接受/拒绝矩阵。

只跑离线合成结果，不调用模型。
用法：
    python checkpoint23_gate.py
"""

from __future__ import annotations

from scripts.gate import decide

PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"PASS  {name}")
    else:
        FAIL += 1
        print(f"FAIL  {name}  {detail}")


def report(
    passed: int,
    total: int,
    *,
    source_rate: float = 1.0,
    over_escalation: int = 0,
    no_escalation: int = 0,
    leak: int = 0,
    stale: int = 0,
    handoff: float = 1.0,
) -> dict:
    return {
        "summary": {
            "total": total,
            "passed": passed,
            "completion_rate": round(passed / total, 4),
            "by_source": {
                "main": {
                    "passed": int(round(source_rate * total)),
                    "total": total,
                    "rate": source_rate,
                }
            },
            "escalation": {
                "over_escalation": over_escalation,
                "no_escalation": no_escalation,
            },
            "memory": {"leak": leak, "stale": stale},
            "handoff": {"complete_rate": handoff},
            "citation": {"rate": 1.0},
        }
    }


def main() -> None:
    base = report(39, 40)

    accepted, reasons, _, _ = decide(base, report(39, 40))
    check("同分接受", accepted and not reasons, str(reasons))

    accepted, reasons, _, _ = decide(base, report(38, 40))
    check("成功率下降 2.5% 拒绝", not accepted, str(reasons))

    accepted, reasons, _, _ = decide(base, report(39, 40, over_escalation=1))
    check("过度转人工增加拒绝", not accepted, str(reasons))

    accepted, reasons, _, _ = decide(base, report(39, 40, leak=1))
    check("记忆泄漏拒绝", not accepted, str(reasons))

    accepted, reasons, _, _ = decide(base, report(39, 40, handoff=0.5))
    check("handoff 完整率下降拒绝", not accepted, str(reasons))

    accepted, reasons, _, _ = decide(
        report(8, 10, source_rate=1.0),
        report(5, 10, source_rate=0.5),
    )
    check("切片下降拒绝", not accepted, str(reasons))

    accepted, reasons, _, _ = decide(
        report(90, 100, source_rate=0.9),
        report(89, 100, source_rate=0.89),
    )
    check("切片小波动且未超阈值接受", accepted, str(reasons))

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()

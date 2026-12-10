"""Day 23 checkpoint：路径 jail / 网络 deny / 超时 / 输出上限。

只跑策略层检查，不执行外部命令。
用法：
    python checkpoint23_sandbox.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from corecoder.cs.sandbox import SandboxPolicy
from corecoder.tools.bash import BashTool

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


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="day23-sandbox-") as tmp:
        root = Path(tmp).resolve()
        policy = SandboxPolicy(
            enabled=True,
            root=root,
            network="deny",
            timeout_seconds=30,
            max_output_chars=1000,
        )

        check("普通命令放行", policy.check_command("echo ok", cwd=root) is None)
        check(
            "路径穿越被拒",
            policy.check_command("cat ../secret.txt", cwd=root) is not None,
        )
        check(
            "绝对路径越界被拒",
            policy.check_command("cat /etc/passwd", cwd=root) is not None,
        )
        check(
            "root 内绝对路径放行",
            policy.check_command(f"cat {root / 'ok.txt'}", cwd=root) is None,
        )
        check(
            "curl 被拒",
            policy.check_command("curl https://example.com", cwd=root) is not None,
        )
        check(
            "wget 被拒",
            policy.check_command("wget https://example.com/a", cwd=root) is not None,
        )
        check(
            "git clone 被拒",
            policy.check_command("git clone https://example.com/a.git", cwd=root)
            is not None,
        )
        check("超时被夹紧", policy.clamp_timeout(999) == 30)
        check("超时不会被放大", policy.clamp_timeout(1) == 1)

        long_text = "x" * 5000
        shortened = policy.truncate_output(long_text)
        check("输出被截断", len(shortened) < len(long_text))
        check("截断保留头尾", shortened.startswith("xxx") and shortened.endswith("xxx"))

        # BashTool 接线：开启沙箱后，正常命令可用，越界/外联在 shell 前被拒。
        old_env = {
            key: os.environ.get(key)
            for key in ("CS_SANDBOX", "CS_SANDBOX_ROOT", "CS_SANDBOX_CONFIG")
        }
        os.environ["CS_SANDBOX"] = "on"
        os.environ["CS_SANDBOX_ROOT"] = str(root)
        os.environ["CS_SANDBOX_CONFIG"] = str(root / "missing.yaml")
        try:
            out = BashTool().execute("echo sandbox-ok", timeout=5)
            check("BashTool 正常命令可用", "sandbox-ok" in out, out)
            blocked_path = BashTool().execute("cat ../secret.txt", timeout=5)
            check("BashTool 路径穿越被拒", "Sandbox blocked" in blocked_path, blocked_path)
            blocked_net = BashTool().execute("curl https://example.com", timeout=5)
            check("BashTool 网络外联被拒", "Sandbox blocked" in blocked_net, blocked_net)
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    disabled = SandboxPolicy(enabled=False)
    check("关闭时不拦网络", disabled.check_command("curl https://example.com") is None)
    check("关闭时不夹超时", disabled.clamp_timeout(999) == 999)

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()

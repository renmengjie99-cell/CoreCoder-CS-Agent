"""Day25 checkpoint：Streamlit 页面能发一条消息并显示 demo 回复。

脚本自己启动/关闭 FastAPI demo，不调用真实模型。
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent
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


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    port = free_port()
    env = dict(os.environ)
    env["CS_WEB_DEMO"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "interfaces.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        ready = False
        for _ in range(30):
            try:
                r = httpx.post(
                    f"{url}/chat",
                    json={"customer_id": "C001", "message": "ping"},
                    timeout=2,
                )
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        check("demo API 启动", ready)
        if not ready:
            return

        os.environ["CS_API_URL"] = url
        at = AppTest.from_file(str(ROOT / "interfaces" / "web.py"), default_timeout=30).run()
        check("Streamlit 页面无异常", len(at.exception) == 0)
        check("标题存在", any("客服 Demo" in t.value for t in at.title))
        check("有 chat_input", len(at.chat_input) == 1)

        at.chat_input[0].set_value("你好").run()
        check("发送后无异常", len(at.exception) == 0)
        texts = [m.value for m in at.markdown]
        check("显示用户消息", any("你好" in t for t in texts), str(texts)[:300])
        check("显示 demo 回复", any("demo 回复" in t for t in texts), str(texts)[:300])
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()

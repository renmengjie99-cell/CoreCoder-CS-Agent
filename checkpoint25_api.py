"""Day25 checkpoint：FastAPI /chat + SSE，demo LLM，不调用真实 API。"""

from __future__ import annotations

import os

from fastapi.testclient import TestClient

from interfaces.api import app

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
    os.environ["CS_WEB_DEMO"] = "1"
    client = TestClient(app)

    resp = client.post("/chat", json={"customer_id": "C001", "message": "你好"})
    check("/chat 200", resp.status_code == 200, resp.text[:200])
    check("/chat 有 reply", "reply" in resp.json(), str(resp.json())[:200])

    with client.stream(
        "POST", "/chat/stream", json={"customer_id": "C001", "message": "你好"}
    ) as stream:
        check("SSE 200", stream.status_code == 200)
        text = "".join(stream.iter_text())
    check("SSE 有 data:", "data:" in text, text[:200])
    check("SSE 有 DONE", "[DONE]" in text, text[:200])
    payload = "".join(
        line[len("data: ") :]
        for line in text.splitlines()
        if line.startswith("data: ") and "[DONE]" not in line
    )
    check("SSE 可重组回复", "demo" in payload, payload[:200])

    print(f"\n{PASS} passed, {FAIL} failed")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()

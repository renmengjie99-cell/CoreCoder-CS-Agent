"""Day25: FastAPI /chat + SSE 骨架。

默认 demo 模式不调用真实模型；设置 CS_WEB_DEMO=0 才走真实 LLM。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corecoder.cs.service import CustomerServiceSession
from corecoder.llm import LLM, LLMResponse
from corecoder.permissions import Permission
from corecoder.tools.cs import CS_TOOLS


class DemoLLM:
    model = "demo"
    total_prompt_tokens = 0
    total_completion_tokens = 0
    estimated_cost = None

    def chat(self, messages, tools=None, on_token=None, on_reasoning=None):
        content = "这是 demo 回复：已收到您的问题，请提供订单号。"
        if on_token:
            on_token(content)
        return LLMResponse(content=content)


def make_service(customer_id: str = "C001"):
    demo = os.getenv("CS_WEB_DEMO", "1") != "0"
    if demo:
        llm = DemoLLM()
        tools = []
        allow_kb = False
    else:
        from corecoder.config import Config

        cfg = Config.from_env()
        llm = LLM(model=cfg.model, api_key=cfg.api_key, base_url=cfg.base_url)
        tools = CS_TOOLS
        allow_kb = True
    return CustomerServiceSession(
        customer_id=customer_id,
        llm=llm,
        tools=tools,
        permission=Permission(allow_all=True),
        memory_enabled=False,
        allow_kb=allow_kb,
        session_id=customer_id,
    )


app = FastAPI(title="CoreCoder CS Demo")


@app.post("/chat")
def chat(payload: dict):
    service = make_service(payload.get("customer_id", "C001"))
    reply = service.ask(payload.get("message", ""))
    return {"reply": reply}


@app.post("/chat/stream")
def chat_stream(payload: dict):
    service = make_service(payload.get("customer_id", "C001"))

    def gen():
        reply = service.ask(payload.get("message", ""))
        for i in range(0, len(reply), 8):
            chunk = reply[i : i + 8]
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")

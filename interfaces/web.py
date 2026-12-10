"""Day25: Streamlit 单页 demo 骨架。

运行：
    streamlit run interfaces/web.py
通过 FastAPI /chat 接同一 service，不在页面里重写 Agent。
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.getenv("CS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="CoreCoder 客服 Demo", page_icon="💬")
st.title("CoreCoder 客服 Demo")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

text = st.chat_input("输入客户问题")
if text:
    st.session_state.messages.append({"role": "user", "content": text})
    with st.chat_message("user"):
        st.write(text)
    try:
        resp = httpx.post(
            f"{API}/chat",
            json={"customer_id": "C001", "message": text},
            timeout=60,
        )
        reply = resp.json().get("reply", resp.text)
    except Exception as exc:  # noqa: BLE001
        reply = f"请求失败：{type(exc).__name__}: {exc}"
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.write(reply)

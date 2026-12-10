"""Day 19: 从一次会话中抽取长期记忆候选事实。"""

from __future__ import annotations

import json
import re

ALLOWED_KINDS = {
    "preference",
    "identity",
    "issue",
    "commitment",
    "order_state",
}

MIN_CONFIDENCE = 0.6
MAX_FACTS = 5

_PHONE_OR_ID_RE = re.compile(r"\b1[3-9]\d{9}\b|\b\d{17}[\dXx]\b")
_ISSUE_STATUS_RE = re.compile(
    r"(?:[，,；;]\s*)?(?:目前|当前)?\s*"
    r"(?:尚未|还未|还没有|未|已|已经)?\s*"
    r"(?:解决|处理|完成)(?:中)?\s*[。.!！]?$"
)
_TICKET_RE = re.compile(r"\bT[0-9a-f]{8}\b|工单|转人工|已创建")

EXTRACT_PROMPT = """\
你是客服 Agent 的长期记忆抽取器。只抽取跨会话仍然有用的稳定事实。

只允许这些 kind：
- preference：客户偏好
- identity：会员等级、企业客户等身份线索
- issue：未解决的产品/订单问题
- commitment：客服做出的承诺
- order_state：订单状态（必须带 expires_at，通常不要抽）

只抽取客户明确说出的稳定事实。
不要把客服的诊断、政策解释、下一步建议写进 issue。
issue 只写客户陈述的现象，不写“尚未解决/已解决”等状态。
客户投诉“承诺未兑现”时，优先抽 issue，value 写客户陈述的事实。
value 控制在 80 字以内，一条只写一个事实。
如果客服做出承诺，单独输出 commitment。
commitment 只记录客服明确做出的、跨会话仍有意义的承诺。
不要抽取工单号、已创建工单、转人工通知；这些不是客户记忆。

不要抽取：
- 价格、库存、物流、实时订单状态
- 手机号、地址、身份证号等原始 PII
- 寒暄、重复、临时情绪

返回 JSON 数组，不要 markdown，不要解释。每个元素：
{
  "kind": "...",
  "key": "短键",
  "value": "事实内容",
  "source_turn": "user/assistant/turn_N",
  "confidence": 0.0-1.0,
  "expires_at": null 或 ISO 时间
}

没有可写事实时返回 []。
"""


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_json_array(text: str) -> list:
    text = _strip_code_fence(text or "")
    if not text:
        return []

    candidates = [text]
    if text.startswith("["):
        candidates.append(text)
    else:
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(value, list):
            return value
        if isinstance(value, dict) and isinstance(value.get("facts"), list):
            return value["facts"]
    return []


def _normalize_fact(raw, source_turn: str):
    if not isinstance(raw, dict):
        return None

    kind = str(raw.get("kind") or "").strip().lower()
    key = str(raw.get("key") or "").strip()
    value = str(raw.get("value") or "").strip()
    if kind not in ALLOWED_KINDS or not key or not value:
        return None

    # issue 不保存“尚未解决/已解决/处理中”这类可变状态
    if kind == "issue":
        value = _ISSUE_STATUS_RE.sub("", value).strip().rstrip("，,；;。.!！ ")
        if not value:
            return None

    # 工单创建/转人工通知不是客户记忆，不能写成 commitment
    if kind == "commitment" and (_TICKET_RE.search(value) or _TICKET_RE.search(key)):
        return None

    # 不保存原始手机号/身份证号
    if _PHONE_OR_ID_RE.search(value):
        return None

    try:
        confidence = float(raw.get("confidence", MIN_CONFIDENCE))
    except (TypeError, ValueError):
        confidence = MIN_CONFIDENCE
    confidence = max(0.0, min(1.0, confidence))
    if confidence < MIN_CONFIDENCE:
        return None

    expires_at = raw.get("expires_at")
    expires_at = str(expires_at).strip() if expires_at else None
    if kind == "order_state" and not expires_at:
        return None

    speaker = str(raw.get("source_turn") or "").strip()
    # 模型可能返回 "user/turn_1"；只保留 speaker，turn 已在 source_turn 里
    speaker = speaker.split("/", 1)[0].strip()
    if speaker.lower().startswith("turn_"):
        speaker = ""
    provenance = str(source_turn or "conversation")
    if speaker and speaker not in provenance:
        provenance = f"{provenance}:{speaker}"

    return {
        "kind": kind,
        "key": key,
        "value": value,
        "source_turn": provenance,
        "confidence": confidence,
        "expires_at": expires_at,
    }


def extract_facts(llm, user_text: str, reply: str, source_turn: str = "turn_1") -> list[dict]:
    """抽取候选事实；坏 JSON / LLM 异常一律返回空列表。"""
    if llm is None:
        return []

    messages = [
        {"role": "system", "content": EXTRACT_PROMPT},
        {
            "role": "user",
            "content": (
                f"来源：{source_turn}\n"
                f"客户消息：{user_text}\n"
                f"客服回复：{reply}"
            ),
        },
    ]

    try:
        response = llm.chat(messages=messages)
        content = getattr(response, "content", "") or ""
    except Exception:  # noqa: BLE001 - 抽取失败不能影响主对话
        return []

    facts = []
    for raw in _parse_json_array(content):
        fact = _normalize_fact(raw, source_turn)
        if fact is not None:
            facts.append(fact)
        if len(facts) >= MAX_FACTS:
            break
    return facts

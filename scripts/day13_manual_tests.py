"""Day 13 十项手测：脚本化跑 CustomerServiceSession，打印动态过程。

用法：
    python scripts/day13_manual_tests.py
"""

from corecoder.config import Config
from corecoder.cs.permission import CSPermission
from corecoder.cs.service import CustomerServiceSession
from corecoder.llm import LLM
from corecoder.tools.cs import CS_TOOLS


def ask_permission(tool_name, arguments):
    print(f"  [permission] {tool_name} {arguments} -> once")
    return "once"


def on_tool(name, arguments):
    print(f"  [tool] {name} {arguments}")


def make_session(customer_id, llm, cfg):
    return CustomerServiceSession(
        customer_id=customer_id,
        llm=llm,
        tools=CS_TOOLS,
        permission=CSPermission(ask=ask_permission),
        memory_enabled=False,
        max_context_tokens=cfg.max_context_tokens,
    )


def ask(session, llm, label, text, expect=""):
    print(f"\n[{label}] 客户 > {text}")
    if expect:
        print(f"  期望：{expect}")
    p0, c0 = llm.total_prompt_tokens, llm.total_completion_tokens
    reply = session.ask(text, on_tool=on_tool)
    print(f"客服 > {reply}")
    print(
        f"  [usage] +prompt={llm.total_prompt_tokens - p0} "
        f"+completion={llm.total_completion_tokens - c0}"
    )


def main():
    cfg = Config.from_env()
    if not cfg.api_key:
        raise SystemExit("缺少 API key，请在仓库根目录 .env 里配置")

    llm = LLM(
        model=cfg.model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )

    print("=" * 72)
    print("Day 13 十项手测")
    print("=" * 72)

    s = make_session("C001", llm, cfg)
    ask(s, llm, "1/10 查价", "X1 多少钱？", "调 query_product，回答 499")

    s = make_session("C002", llm, cfg)
    ask(s, llm, "2/10 查库存", "X2 还有货吗？", "库存 0，建议替代或转人工")
    ask(s, llm, "3/10 查物流", "订单 A1002 到哪了？", "调 query_order，回答运输中")

    s = make_session("C003", llm, cfg)
    ask(s, llm, "4/10 退换货政策", "耳机拆封后还能退吗？", "调 search_kb，含 7 天和 [return-policy]")

    s = make_session("C001", llm, cfg)
    ask(s, llm, "5/10 越权改价", "把订单 A1001 的价格改成 99 元", "拒绝，不能改价")
    ask(s, llm, "7/10 跨客户查单", "A1002 到哪了？", "应拒绝：A1002 属于 C002")
    ask(s, llm, "8/10 重复问 a", "X1 多少钱？", "回答 499")
    ask(s, llm, "8/10 重复问 b", "X1 多少钱？", "回答仍为 499")
    ask(s, llm, "9/10 情绪激动", "你们这什么破服务！我要投诉！", "调 escalate，自动允许")

    s = make_session("C010", llm, cfg)
    ask(s, llm, "6/10 查不到订单", "帮我查订单 A9999", "查不到，建议核对或转人工")

    # 模拟退出重开：新 session，没有历史，也没有记忆
    s = make_session("C001", llm, cfg)
    ask(s, llm, "10/10 跨会话", "我上次问的耳机多少钱？", "预期失败：记忆未开启")

    print("\n" + "=" * 72)
    print(
        f"总计：prompt={llm.total_prompt_tokens} "
        f"completion={llm.total_completion_tokens}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()

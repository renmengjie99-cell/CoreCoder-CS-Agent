"""简易客服 REPL：python scripts/cs_repl.py C001"""

import sys

from corecoder.config import Config
from corecoder.cs.permission import CSPermission
from corecoder.cs.service import CustomerServiceSession
from corecoder.llm import LLM
from corecoder.tools.cs import CS_TOOLS


def ask_permission(tool_name, arguments):
    print(f"\n[permission] {tool_name} {arguments}")
    answer = input("允许？[y/N] ").strip().lower()
    return "once" if answer == "y" else "deny"


def on_tool(name, arguments):
    print(f"  [tool] {name} {arguments}")


def main():
    customer_id = sys.argv[1] if len(sys.argv) > 1 else "C001"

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

    session = CustomerServiceSession(
        customer_id=customer_id,
        llm=llm,
        tools=CS_TOOLS,
        permission=CSPermission(ask=ask_permission),
        memory_enabled=False,
        max_context_tokens=cfg.max_context_tokens,
    )

    print(f"客服模式，客户 {customer_id}。输入 quit 退出，/memory 查看记忆。")
    while True:
        try:
            text = input("客户 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if text in ("quit", "exit"):
            break
        if text == "/memory":
            print(session.store.inspect(customer_id) if session.store else "记忆未开启")
            continue
        if not text:
            continue

        try:
            reply = session.ask(text, on_tool=on_tool)
            print("客服 >", reply)
            print(
                f"  [usage] prompt={llm.total_prompt_tokens} "
                f"completion={llm.total_completion_tokens}"
            )
        except KeyboardInterrupt:
            print("\n(已中断本轮)")
            continue


if __name__ == "__main__":
    main()
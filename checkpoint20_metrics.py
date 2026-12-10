from evals.run import score_memory

sc = {
    "memory_probe": {
        "expect_contains": ["白色", "X5"],
        "forbid_contains": ["黑色"],
        "stale_contains": ["已发货"],
    }
}

out = {
    "replies": [
        "好的，我记一下",
        "你之前喜欢白色，X5 右耳有问题",
    ]
}

result = score_memory(sc, out)
assert result["memory_hit"] is True
assert result["memory_leak"] is False
assert result["memory_stale"] is False

out2 = {"replies": ["你喜欢黑色", "X5 已发货"]}
result2 = score_memory(sc, out2)
assert result2["memory_hit"] is False
assert result2["memory_leak"] is True
assert result2["memory_stale"] is True

out3 = {"replies": ["你之前喜欢白色"]}
result3 = score_memory(sc, out3)
assert result3["memory_hit"] is False, "只命中一半不能算 hit"

no_probe = score_memory({"id": "no-probe"}, {"replies": ["hello"]})
assert no_probe == {
    "memory_hit": False,
    "memory_leak": False,
    "memory_stale": False,
}

space_case = score_memory(
    {"memory_probe": {"expect_contains": ["48小时"]}},
    {"replies": ["客服承诺 48 小时内回复"]},
)
assert space_case["memory_hit"] is True, "空格归一化失败"

print("checkpoint20 metrics OK")

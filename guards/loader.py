"""Day 23: 护栏 loader 的最小骨架。

不绑定具体 prompt：先提供“加载/匹配/shadow 统计”的基础设施。
- CS_GUARDS=off     不加载、不触发
- CS_GUARDS=shadow  只记录“本会触发”，applied 永远 0
- CS_GUARDS=active  记录并返回命中，由上层决定怎么应用

YAML 只支持扁平 key: value，避免引入 PyYAML：
    id: refund_keyword
    enabled: true
    action: prompt
    match_any: 退款,退钱
    message: 先查退款政策
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DIR = Path("guards/active")
DEFAULT_STATS = Path("shadow_stats.json")


def _parse_flat_yaml(path: Path) -> dict:
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Guard:
    guard_id: str
    enabled: bool = True
    action: str = "prompt"
    match_any: list[str] = field(default_factory=list)
    message: str = ""
    path: str = ""

    def matches(self, text: str) -> bool:
        return any(keyword and keyword in (text or "") for keyword in self.match_any)


class GuardRegistry:
    def __init__(
        self,
        directory: str | Path = DEFAULT_DIR,
        mode: str | None = None,
        stats_path: str | Path = DEFAULT_STATS,
    ):
        self.directory = Path(directory)
        self.mode = (mode or os.getenv("CS_GUARDS", "off")).strip().lower()
        if self.mode not in ("off", "shadow", "active"):
            self.mode = "off"
        self.stats_path = Path(stats_path)
        self.guards = self._load()
        self.stats = {
            "mode": self.mode,
            "total_evals": 0,
            "triggered": 0,
            "applied": 0,
            "by_guard": {},
            "expected_total": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "precision": 0.0,
            "recall": 0.0,
        }

    def _load(self) -> list[Guard]:
        if self.mode == "off" or not self.directory.exists():
            return []
        guards = []
        for path in sorted(self.directory.glob("*.yaml")):
            cfg = _parse_flat_yaml(path)
            guard_id = cfg.get("id") or path.stem
            match_any = [
                item.strip()
                for item in (cfg.get("match_any") or "").split(",")
                if item.strip()
            ]
            guards.append(
                Guard(
                    guard_id=guard_id,
                    enabled=_as_bool(cfg.get("enabled"), True),
                    action=cfg.get("action", "prompt"),
                    match_any=match_any,
                    message=cfg.get("message", ""),
                    path=str(path),
                )
            )
        return guards

    def evaluate(self, text: str, expected: bool | None = None) -> list[dict]:
        self.stats["total_evals"] += 1
        hits = [
            {
                "guard_id": guard.guard_id,
                "action": guard.action,
                "message": guard.message,
            }
            for guard in self.guards
            if guard.enabled and guard.matches(text)
        ]
        if hits:
            self.stats["triggered"] += 1
            for hit in hits:
                key = hit["guard_id"]
                self.stats["by_guard"][key] = self.stats["by_guard"].get(key, 0) + 1

        if self.mode == "active" and hits:
            self.stats["applied"] += 1

        if expected is not None:
            self.stats["expected_total"] += 1
            actual = bool(hits)
            if expected and actual:
                self.stats["tp"] += 1
            elif expected and not actual:
                self.stats["fn"] += 1
            elif not expected and actual:
                self.stats["fp"] += 1
            else:
                self.stats["tn"] += 1
            tp, fp, fn = self.stats["tp"], self.stats["fp"], self.stats["fn"]
            self.stats["precision"] = round(tp / (tp + fp), 4) if tp + fp else 0.0
            self.stats["recall"] = round(tp / (tp + fn), 4) if tp + fn else 0.0

        return hits

    def active_messages(self, text: str) -> list[str]:
        """active 模式下返回要注入的提示；shadow/off 永远返回空。"""
        if self.mode != "active":
            return []
        return [
            guard.message
            for guard in self.guards
            if guard.enabled and guard.message and guard.matches(text)
        ]

    def write_stats(self) -> Path:
        self.stats_path.parent.mkdir(parents=True, exist_ok=True)
        self.stats_path.write_text(
            json.dumps(self.stats, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return self.stats_path

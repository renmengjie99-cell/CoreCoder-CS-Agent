"""Day 23: 工程沙箱的最小策略层。

它不是内核级沙箱，而是执行前的结构化拒绝：
- 路径 jail：命令里出现的绝对路径/.. 不能逃出 root；
- 网络 deny：默认拒绝 curl/wget/ssh/git clone 等外联命令；
- 超时/输出上限：由 BashTool 执行时收紧。

配置可用 `configs/sandbox.yaml`（扁平 key: value）或环境变量：
    CS_SANDBOX=on
    CS_SANDBOX_ROOT=.
    CS_SANDBOX_NETWORK=deny
    CS_SANDBOX_TIMEOUT=30
    CS_SANDBOX_MAX_OUTPUT=15000
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

_NETWORK_RE = re.compile(
    r"\b(?:curl|wget|ssh|scp|sftp|ftp|nc|netcat|telnet|ping|"
    r"git\s+(?:clone|fetch|pull|push)|pip\s+install|npm\s+install|"
    r"apt(?:-get)?\s+install)\b",
    re.IGNORECASE,
)
_ABS_PATH_RE = re.compile(
    r"""(?<![\w.-])((?:[A-Za-z]:[\\/]|/|\.\./)[^\s;&|<>()'"]+)""",
)
_SAFE_ABS = {"/dev/null", "/dev/stdout", "/dev/stderr"}


def _parse_flat_yaml(path: Path) -> dict:
    """只解析扁平的 key: value，避免为一个配置文件引入 PyYAML。"""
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
class SandboxPolicy:
    enabled: bool = False
    root: Path = Path(".").resolve()
    network: str = "deny"
    timeout_seconds: int = 30
    max_output_chars: int = 15_000

    @classmethod
    def from_env(cls, config_path: str | Path | None = None) -> "SandboxPolicy":
        cfg: dict[str, str] = {}
        path = Path(config_path or os.getenv("CS_SANDBOX_CONFIG", "configs/sandbox.yaml"))
        if path.exists():
            cfg = _parse_flat_yaml(path)

        enabled = _as_bool(os.getenv("CS_SANDBOX"), _as_bool(cfg.get("enabled")))
        root_value = os.getenv("CS_SANDBOX_ROOT") or cfg.get("root") or "."
        network = (os.getenv("CS_SANDBOX_NETWORK") or cfg.get("network") or "deny").lower()
        try:
            timeout = int(
                os.getenv("CS_SANDBOX_TIMEOUT")
                or cfg.get("timeout_seconds")
                or 30
            )
        except ValueError:
            timeout = 30
        try:
            max_output = int(
                os.getenv("CS_SANDBOX_MAX_OUTPUT")
                or cfg.get("max_output_chars")
                or 15_000
            )
        except ValueError:
            max_output = 15_000

        return cls(
            enabled=enabled,
            root=Path(root_value).expanduser().resolve(),
            network=network,
            timeout_seconds=max(1, timeout),
            max_output_chars=max(500, max_output),
        )

    def is_within_root(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.root)
            return True
        except (OSError, ValueError):
            return False

    def check_command(self, command: str, cwd: str | Path | None = None) -> str | None:
        """返回拒绝原因；None 表示放行。"""
        if not self.enabled:
            return None

        if self.network == "deny" and _NETWORK_RE.search(command or ""):
            return "network access is denied by sandbox policy"

        base = Path(cwd or self.root).resolve()
        for match in _ABS_PATH_RE.finditer(command or ""):
            raw = match.group(1).rstrip(".,;:)]}")
            if raw in _SAFE_ABS:
                continue
            # URL 的 //host/path 不是文件路径；网络是否放行由 network 规则管。
            if "://" in (command or "")[max(0, match.start() - 8) : match.start()]:
                continue
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = base / candidate
            if not self.is_within_root(candidate):
                return f"path escapes sandbox root: {raw}"
        return None

    def clamp_timeout(self, timeout: int) -> int:
        try:
            timeout = int(timeout)
        except (TypeError, ValueError):
            timeout = self.timeout_seconds
        if not self.enabled:
            return timeout
        return max(1, min(timeout, self.timeout_seconds))

    def truncate_output(self, output: str) -> str:
        limit = self.max_output_chars if self.enabled else 15_000
        if len(output) <= limit:
            return output
        head = max(1, int(limit * 0.4))
        tail = max(1, limit - head)
        return (
            output[:head]
            + f"\n\n... truncated ({len(output)} chars total) ...\n\n"
            + output[-tail:]
        )

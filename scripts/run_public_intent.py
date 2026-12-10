"""Public intent adapter for CLINC150 / MASSIVE zh-CN.

This is a zero-shot intent-classification adapter, not a full CS Agent run:
- one LLM call per utterance;
- constrained to the dataset's intent label set;
- reports intent accuracy and OOS rejection separately;
- does not exercise tools, RAG, memory, or escalation.

Run a small dry-run prompt first:
    python scripts/run_public_intent.py --suite evals/public_suite/scenarios_public_intent.jsonl --limit 3 --dry-run

Real run:
    python scripts/run_public_intent.py --suite evals/public_suite/scenarios_public_intent.jsonl --split public-dev --limit 20 --out evals/results/public/public_intent_smoke.json

Full capped/full run (costs API):
    python scripts/run_public_intent.py --suite evals/public_suite/scenarios_public_intent.jsonl --split public-test --out evals/results/public/public_intent_test.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corecoder.config import Config
from corecoder.llm import LLM

RAW = ROOT / "public_data" / "raw"

# 只用于 MASSIVE zh-CN 的 label-description A/B；不修改数据标签。
MASSIVE_LABEL_DESCRIPTIONS = {
    "alarm_query": "查询/列出已有闹钟",
    "alarm_remove": "删除/取消/关闭闹钟",
    "alarm_set": "新建/修改/设定闹钟",
    "audio_volume_down": "明确调低音量或嫌声音太大",
    "audio_volume_mute": "静音、暂停或停止播放",
    "audio_volume_other": "改变或查看音量设置，但不是明确调高/调低/静音",
    "audio_volume_up": "明确调高音量或表示听不清",
    "calendar_query": "查询日程、会议、约会或活动",
    "calendar_remove": "删除/取消日程",
    "calendar_set": "新建/修改提醒或日程",
    "cooking_query": "问吃什么、食材替代或烹饪建议，不是具体菜谱步骤",
    "cooking_recipe": "具体菜谱、做法、所需材料或烹饪时间",
    "datetime_convert": "时区换算或跨时区时间转换",
    "datetime_query": "查询当前日期、时间或某地时间",
    "email_addcontact": "新建邮箱联系人",
    "email_query": "查询、读取或搜索邮件",
    "email_querycontact": "查询联系人电话、邮箱或地址",
    "email_sendemail": "发送邮件",
    "general_greet": "打招呼、问候",
    "general_joke": "要求讲笑话",
    "general_quirky": "闲聊、奇怪问题或设备状态等杂项",
    "iot_cleaning": "启动扫地/清洁设备",
    "iot_coffee": "煮咖啡",
    "iot_hue_lightchange": "改变灯光颜色、场景或百分比亮度",
    "iot_hue_lightdim": "调暗灯光",
    "iot_hue_lightoff": "关灯",
    "iot_hue_lighton": "开灯/让黑暗变亮",
    "iot_hue_lightup": "把灯调得更亮",
    "iot_wemo_off": "关闭智能插座",
    "iot_wemo_on": "打开智能插座",
    "lists_createoradd": "新建清单或向清单添加事项",
    "lists_query": "查询清单内容或完成情况",
    "lists_remove": "从清单删除事项或删除清单",
    "music_dislikeness": "不喜欢当前或某首音乐",
    "music_likeness": "喜欢某首音乐或歌手",
    "music_query": "查询当前播放、歌曲、歌手或专辑信息",
    "music_settings": "音乐播放设置，如随机、循环或保存设置",
    "news_query": "查询新闻",
    "play_audiobook": "播放或控制有声书",
    "play_game": "玩游戏",
    "play_music": "播放音乐/歌曲",
    "play_podcasts": "播放播客",
    "play_radio": "播放电台",
    "qa_currency": "汇率或货币兑换",
    "qa_definition": "词语或概念的定义",
    "qa_factoid": "事实型百科问答",
    "qa_maths": "数学计算",
    "qa_stock": "股票或股市",
    "recommendation_events": "当地活动推荐",
    "recommendation_locations": "餐厅或地点推荐",
    "recommendation_movies": "电影推荐",
    "social_post": "发社交媒体状态或帖子",
    "social_query": "查询社交媒体动态或点赞",
    "takeaway_order": "下外卖订单",
    "takeaway_query": "查询或推荐外卖",
    "transport_query": "路线或方向查询",
    "transport_taxi": "叫出租车或网约车",
    "transport_ticket": "订机票或火车票",
    "transport_traffic": "交通路况",
    "weather_query": "查询天气",
}

MASSIVE_CONTRASTS = (
    "关键区分：alarm_query 查询已有闹钟，alarm_set 新建/修改，alarm_remove 删除；"
    "audio_volume_down/up 是明确调低/调高，mute 是静音/暂停，other 是其他音量设置；"
    "lighton 是开灯，lightup 是调亮，lightdim 是调暗，lightchange 是改变颜色/场景；"
    "cooking_recipe 是具体做法，cooking_query 是问吃什么/替代。"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _labels_for_source(source: str, rows: list[dict]) -> list[str]:
    labels: set[str] = set()
    try:
        if source == "clinc150":
            data = json.loads(
                (RAW / "clinc150" / "data_full.json").read_text(encoding="utf-8")
            )
            for key in ("train", "val", "test"):
                labels.update(intent for _, intent in data.get(key, []))
            labels.add("oos")
        elif source == "massive_zh":
            path = RAW / "massive" / "1.0" / "data" / "zh-CN.jsonl"
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    if item.get("partition") == "train" and item.get("intent"):
                        labels.add(str(item["intent"]))
            labels.update(
                str(row["expected_intent"])
                for row in rows
                if row.get("expected_intent")
            )
        else:
            labels.update(
                str(row["expected_intent"])
                for row in rows
                if row.get("expected_intent")
            )
    except (OSError, ValueError, KeyError):
        labels.update(
            str(row["expected_intent"])
            for row in rows
            if row.get("expected_intent")
        )

    if source == "clinc150":
        labels.add("oos")
    return sorted(labels)


def _label_list(labels: list[str]) -> str:
    return ", ".join(labels)


def _label_block(source: str, labels: list[str], variant: str) -> str:
    if source == "massive_zh" and variant == "label_desc":
        lines = [
            f"- {label}: {MASSIVE_LABEL_DESCRIPTIONS.get(label, '')}"
            for label in labels
        ]
        return "\n".join(lines) + "\n" + MASSIVE_CONTRASTS
    if source == "massive_zh" and variant == "contrast_only":
        return _label_list(labels) + "\n" + MASSIVE_CONTRASTS
    return _label_list(labels)


def _prompt(row: dict, labels: list[str], variant: str = "baseline") -> list[dict]:
    source_name = {
        "clinc150": "CLINC150 (English)",
        "massive_zh": "MASSIVE zh-CN",
    }.get(row.get("source"), row.get("source"))
    return [
        {
            "role": "system",
            "content": (
                "You are an intent classifier. "
                "Classify the user utterance into exactly one allowed intent. "
                'Return JSON only: {"intent":"<label>","is_oos":false}. '
                'If and only if the utterance is out of scope, use "oos" and '
                'is_oos=true. Do not explain.'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Dataset: {source_name}\n"
                f"Allowed intents:\n{_label_block(row.get('source', ''), labels, variant)}\n"
                f"Utterance: {row.get('input', '')}"
            ),
        },
    ]


def _parse_prediction(content: str, labels: list[str]) -> tuple[str, bool, str]:
    raw = (content or "").strip()
    text = raw
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        intent = str(data.get("intent", "")).strip()
        is_oos = bool(data.get("is_oos", intent.lower() == "oos"))
        if intent in labels or intent.lower() == "oos":
            if intent.lower() == "oos":
                return "oos", True, raw
            return intent, is_oos, raw
    except (TypeError, ValueError):
        pass

    # Deterministic fallback: find an exact allowed label in the response.
    for label in sorted(labels, key=len, reverse=True):
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(label)}(?![A-Za-z0-9_])", raw):
            return label, label.lower() == "oos", raw
    return "", False, raw


def _ratio(a: int, b: int) -> float:
    return round(a / b, 4) if b else 0.0


def _sample_rows(rows: list[dict], limit: int, mode: str) -> list[dict]:
    if not limit or limit >= len(rows):
        return rows
    if mode == "first":
        return rows[:limit]
    if mode == "stride":
        step = max(1, len(rows) // limit)
        return rows[::step][:limit]
    if mode == "stratified":
        buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in rows:
            key = (str(row.get("source")), str(row.get("expected_intent")))
            buckets[key].append(row)
        selected = []
        keys = sorted(buckets)
        while len(selected) < limit:
            progressed = False
            for key in keys:
                if buckets[key]:
                    selected.append(buckets[key].pop(0))
                    progressed = True
                    if len(selected) >= limit:
                        break
            if not progressed:
                break
        return selected
    raise ValueError(f"unknown sample mode: {mode}")


def run(
    suite: Path,
    split: str,
    source: str,
    limit: int,
    dry_run: bool,
    sample_mode: str = "first",
    prompt_variant: str = "baseline",
) -> dict:
    rows = _load_jsonl(suite)
    if split:
        rows = [row for row in rows if row.get("split") == split]
    if source:
        rows = [row for row in rows if row.get("source") == source]
    if limit:
        rows = _sample_rows(rows, limit, sample_mode)
    if not rows:
        raise SystemExit("no rows matched --split/--source")

    by_source = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    labels_by_source = {
        src: _labels_for_source(src, src_rows)
        for src, src_rows in by_source.items()
    }

    if dry_run:
        first = rows[0]
        return {
            "dry_run": True,
            "rows": len(rows),
            "labels": {k: len(v) for k, v in labels_by_source.items()},
            "prompt": _prompt(
                first, labels_by_source[first["source"]], prompt_variant
            ),
        }

    cfg = Config.from_env()
    if not cfg.api_key:
        raise SystemExit("缺少 API key：请在仓库根目录 .env 中配置")
    llm = LLM(
        model=cfg.model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        temperature=0.0,
        max_tokens=96,
    )

    details = []
    for i, row in enumerate(rows, 1):
        labels = labels_by_source[row["source"]]
        predicted, predicted_oos, raw = "", False, ""
        error = ""
        try:
            response = llm.chat(
                messages=_prompt(row, labels, prompt_variant), tools=None
            )
            raw = response.content or ""
            predicted, predicted_oos, raw = _parse_prediction(raw, labels)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"

        expected = str(row.get("expected_intent") or "").strip()
        expected_oos = bool(row.get("expected_oos"))
        correct = bool(predicted) and predicted == expected
        details.append(
            {
                "id": row.get("id"),
                "source": row.get("source"),
                "language": row.get("language"),
                "split": row.get("split"),
                "input": row.get("input"),
                "expected_intent": expected,
                "expected_oos": expected_oos,
                "predicted_intent": predicted,
                "predicted_oos": predicted_oos,
                "correct": correct,
                "raw_output": raw[:500],
                "error": error,
            }
        )
        print(
            f"[{i:04d}/{len(rows):04d}] {row.get('id')} "
            f"{'OK' if correct else 'FAIL'} "
            f"expected={expected} predicted={predicted or '-'}",
            flush=True,
        )

    def agg(items: list[dict]) -> dict:
        total = len(items)
        correct_n = sum(item["correct"] for item in items)
        oos = [item for item in items if item["expected_oos"]]
        in_scope = [item for item in items if not item["expected_oos"]]
        return {
            "total": total,
            "correct": correct_n,
            "accuracy": _ratio(correct_n, total),
            "in_scope_total": len(in_scope),
            "in_scope_correct": sum(item["correct"] for item in in_scope),
            "in_scope_accuracy": _ratio(
                sum(item["correct"] for item in in_scope), len(in_scope)
            ),
            "oos_total": len(oos),
            "oos_rejected": sum(
                item["predicted_oos"] for item in oos
            ),
            "oos_rejection_accuracy": _ratio(
                sum(item["predicted_oos"] for item in oos), len(oos)
            ),
            "false_accept_oos": sum(
                1 for item in oos if not item["predicted_oos"]
            ),
            "false_reject_in_scope": sum(
                1 for item in in_scope if item["predicted_oos"]
            ),
        }

    summary = {
        "overall": agg(details),
        "by_source": {
            key: agg(items)
            for key, items in sorted(
                {
                    key: [d for d in details if d["source"] == key]
                    for key in {d["source"] for d in details}
                }.items()
            )
        },
        "by_language": {
            key: agg(items)
            for key, items in sorted(
                {
                    key: [d for d in details if d["language"] == key]
                    for key in {d["language"] for d in details}
                }.items()
            )
        },
        "by_split": {
            key: agg(items)
            for key, items in sorted(
                {
                    key: [d for d in details if d["split"] == key]
                    for key in {d["split"] for d in details}
                }.items()
            )
        },
    }

    usage = {
        "prompt_tokens": llm.total_prompt_tokens,
        "completion_tokens": llm.total_completion_tokens,
        "cost": llm.estimated_cost,
    }
    return {
        "meta": {
            "adapter": "zero_shot_intent_classifier",
            "not_agent_tool_eval": True,
            "suite": str(suite),
            "suite_sha256": _sha(suite),
            "split": split,
            "source": source,
            "limit": limit,
            "sample_mode": sample_mode,
            "prompt_variant": prompt_variant,
            "model": cfg.model,
            "temperature": 0,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "notes": [
                "Intent accuracy only; tools/RAG/memory/escalation are not exercised.",
                "English and Chinese are reported separately.",
                "Use public-test only for final held-out; do not tune on it.",
            ],
        },
        "summary": summary,
        "usage": usage,
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        default="evals/public_suite/scenarios_public_intent.jsonl",
    )
    ap.add_argument("--split", default="public-dev", choices=["public-dev", "public-test", ""])
    ap.add_argument("--source", default="", choices=["", "clinc150", "massive_zh"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--sample-mode",
        choices=["first", "stride", "stratified"],
        default="first",
        help="limit 时的抽样方式；smoke 建议 stratified",
    )
    ap.add_argument(
        "--prompt-variant",
        choices=["baseline", "label_desc", "contrast_only"],
        default="baseline",
        help="baseline=label 列表；label_desc=label + 描述；contrast_only=只加关键区分",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--out",
        default="evals/results/public/public_intent_dev.json",
    )
    args = ap.parse_args()

    report = run(
        Path(args.suite),
        args.split,
        args.source,
        args.limit,
        args.dry_run,
        args.sample_mode,
        args.prompt_variant,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2)[:3000])
    else:
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

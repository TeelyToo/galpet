"""整理前的确定性本地 OCR 预筛选。

在把新事件交给大模型整理之前，先用可复现的本地规则过滤确定性的：
- ocr_error：不含任何可读中日文、字母或数字的纯乱码/标点；
- ui_noise：整条仅由已知游戏界面按钮/快捷键组成；
- duplicate：同分支、同说话人、30 秒内的重复识别（带数字/否定词防误删保护）；
- truncated_prefix：同分支、同说话人、15 秒内逐字打印/滚动导致的严格前缀残片，
  保留完整代表行，把残片标记为 duplicate 并指向完整行。

任何不确定的内容都保守保留，交给大模型结合语境判断。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from galpet.ocr import same_dialogue, text_key

_HAS_READABLE = re.compile(r"[\u3400-\u9fff\u3040-\u30ffA-Za-z0-9]")
_UI_TOKEN_SPLIT = re.compile(r"[\s/|·•・,，、\[\]()（）【】]+")
_UI_TOKENS = frozenset({
    "跳过", "自动", "自动播放", "继续", "菜单", "返回", "确认", "取消",
    "回顾", "对话记录", "隐藏", "隐藏界面", "相机", "拍照", "暂离",
    "快捷轮盘", "设置", "加速", "倍速", "暂停", "关闭", "详情",
    "skip", "auto", "log", "menu", "back", "next", "hide", "esc",
    "space", "tab", "ctrl", "alt", "shift", "enter", "f", "e", "q", "r",
    "1x", "2x", "x1", "x2",
})


@dataclass(frozen=True)
class PrefilterResult:
    kept: list[Any]
    local_deletions: list[dict[str, Any]]
    stats: dict[str, int] = field(default_factory=dict)


def _is_ocr_line(row: Any) -> bool:
    return (
        row["kind"] == "line"
        and "ocr" in str(row["source"] or "").lower()
    )


def _is_ocr_error(text: str) -> bool:
    cleaned = text_key(text)
    if not cleaned:
        return True
    return _HAS_READABLE.search(cleaned) is None


def is_ui_noise(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    tokens = [t.casefold() for t in _UI_TOKEN_SPLIT.split(raw) if t]
    if len(tokens) < 2:
        return False
    return all(token in _UI_TOKENS for token in tokens)


def is_truncated_prefix(earlier: str, later: str) -> bool:
    prev_key = text_key(earlier)
    cur_key = text_key(later)
    return len(prev_key) >= 2 and len(cur_key) > len(prev_key) and cur_key.startswith(prev_key)


def prefilter_events(
    events: Sequence[Any],
    *,
    branch_id: str = "",
    duplicate_window_seconds: float = 30.0,
    prefix_window_seconds: float = 15.0,
) -> PrefilterResult:
    """对单批待整理事件做保守的确定性本地筛选。"""
    deletions: dict[int, dict[str, Any]] = {}
    stats = {"ocr_error": 0, "ui_noise": 0, "duplicate": 0, "truncated_prefix": 0}
    candidates: list[Any] = []

    for row in events:
        if not _is_ocr_line(row):
            candidates.append(row)
            continue
        if branch_id and row["branch_id"] != branch_id:
            candidates.append(row)
            continue
        text = str(row["text"] or "")
        if _is_ocr_error(text):
            deletions[row["id"]] = {
                "id": row["id"],
                "category": "ocr_error",
                "duplicate_of": None,
                "text": row["text"],
                "reason": "本地预筛选：无可读字符",
            }
            stats["ocr_error"] += 1
            continue
        if is_ui_noise(text):
            deletions[row["id"]] = {
                "id": row["id"],
                "category": "ui_noise",
                "duplicate_of": None,
                "text": row["text"],
                "reason": "本地预筛选：界面按钮组合",
            }
            stats["ui_noise"] += 1
            continue
        candidates.append(row)

    # 第二遍：同说话人短窗口内的前缀截断与重复识别。
    kept: list[Any] = []
    for row in candidates:
        if not _is_ocr_line(row) or (branch_id and row["branch_id"] != branch_id):
            kept.append(row)
            continue
        if kept and _is_ocr_line(kept[-1]) and (not branch_id or kept[-1]["branch_id"] == branch_id):
            prev = kept[-1]
            same_speaker = text_key(prev["speaker"] or "") == text_key(row["speaker"] or "")
            dt = float(row["ts"] or 0.0) - float(prev["ts"] or 0.0)
            if same_speaker and 0.0 <= dt <= duplicate_window_seconds:
                prev_key = text_key(prev["text"] or "")
                cur_key = text_key(row["text"] or "")
                # 逐字打印/滚动导致的严格前缀：保留后面的完整行，删前面的残片。
                if dt <= prefix_window_seconds and is_truncated_prefix(prev["text"] or "", row["text"] or ""):
                    deletions[prev["id"]] = {
                        "id": prev["id"],
                        "category": "duplicate",
                        "duplicate_of": row["id"],
                        "text": prev["text"],
                        "reason": "本地预筛选：滚动截断前缀",
                    }
                    stats["truncated_prefix"] += 1
                    kept[-1] = row
                    continue
                # 相邻重复识别：保留较完整的一条。
                if same_dialogue(prev["text"] or "", row["text"] or ""):
                    if len(cur_key) > len(prev_key):
                        deletions[prev["id"]] = {
                            "id": prev["id"],
                            "category": "duplicate",
                            "duplicate_of": row["id"],
                            "text": prev["text"],
                            "reason": "本地预筛选：同屏重复识别",
                        }
                        kept[-1] = row
                    else:
                        deletions[row["id"]] = {
                            "id": row["id"],
                            "category": "duplicate",
                            "duplicate_of": prev["id"],
                            "text": row["text"],
                            "reason": "本地预筛选：同屏重复识别",
                        }
                    stats["duplicate"] += 1
                    continue
        kept.append(row)

    ordered_deletions = [deletions[e["id"]] for e in events if e["id"] in deletions]
    return PrefilterResult(kept=kept, local_deletions=ordered_deletions, stats=stats)


__all__ = ["PrefilterResult", "is_truncated_prefix", "is_ui_noise", "prefilter_events"]

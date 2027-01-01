"""决定桌宠何时主动开口。

支持多类确定性信号与节奏感知：
- intensity：高能台词 / 选项 / 场景切换 / 强情绪转折；
- new_character：新命名角色首次登场；
- story_beat：连续看过若干句新对白后的自然停顿（接住剧情节拍）；
- idle：单页长时间停留（同一句不重复搭话，避免挂机骚扰）。

同时支持自适应退避：玩家连续未回应主动搭话时自动拉长冷却，玩家开口后立即恢复。
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

from galpet.config import TriggerSettings
from galpet.core.events import GameEvent

_UNKNOWN_SPEAKER = re.compile(r"^[?？….\s]+$")


@dataclass(frozen=True)
class Trigger:
    kind: str
    reason: str
    score: float
    at: float
    event_ids: tuple[int, ...] = ()


@dataclass
class _Signal:
    kind: str
    score: float
    reason: str
    event_id: int | None = None
    at: float = 0.0


# 话痨度：1 低 / 2 中 / 3 高 / 4 超高。数值越大，等得越短、冷却越短、
# 每 10 分钟允许的次数越多，高段还会让场景切换更容易触发。
_COOLDOWN_SCALE = {1: 1.8, 2: 1.0, 3: 0.65, 4: 0.30}
_IDLE_SCALE = {1: 1.5, 2: 1.0, 3: 0.75, 4: 0.35}
_INTENSITY_SHIFT = {1: 0.10, 2: 0.0, 3: -0.05, 4: -0.15}
_MAX_PER_10MIN_SCALE = {1: 0.66, 2: 1.0, 3: 1.6, 4: 3.0}
# 超高话痨度下不再要求鼠标键盘完全静止 3 秒；1 秒足够区分“在操作”和“在看”。
_INPUT_IDLE = {4: 1.0}


@dataclass
class TriggerEngine:
    config: TriggerSettings = field(default_factory=TriggerSettings)
    # 运行时覆盖；None 表示使用 config.toml 的 chattiness。
    chattiness_override: int | None = None
    _last_line: str = ""
    _last_line_at: float = 0.0
    _last_event_id: int | None = None
    _last_triggered_event_id: int | None = None
    _lines_since_trigger: int = 0
    _observed_lines: int = 0
    _last_speaker: str = ""
    _same_speaker_streak: int = 0
    _seen_speakers: set[str] = field(default_factory=set)
    _ignored_streak: int = 0
    _last_stable_at: float | None = None
    _last_scene: str = ""
    _stable: bool = False
    _last_event_at: float = 0.0
    _last_trigger_at: float = -1.0e9
    _user_spoke_at: float = -1.0e9
    _pending: list[_Signal] = field(default_factory=list)
    _trigger_times: deque[float] = field(default_factory=deque)
    _muted_until: float = 0.0
    # 最近一次没触发的原因，供 live 日志/调试台观察。
    last_block: str = ""

    def seed_speakers(self, speakers: Iterable[str]) -> None:
        """启动时注入已知角色名，避免老存档恢复时把熟人当新角色。"""
        for speaker in speakers:
            cleaned = self._clean_speaker(speaker)
            if cleaned:
                self._seen_speakers.add(cleaned)

    @staticmethod
    def _clean_speaker(speaker: str | None) -> str:
        name = str(speaker or "").strip().strip("「」")
        if not name or name in {"旁白", "系统"} or _UNKNOWN_SPEAKER.fullmatch(name):
            return ""
        return name

    def observe(self, event: GameEvent, event_id: int | None = None, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self._last_event_at = now
        if event.kind == "game_exit":
            self._stable = False
            self._pending.clear()
        if event.kind == "page_stable":
            # waiting_input=False 表示还在自动播放/演出中，不算“等玩家”。
            self._stable = True if event.waiting_input is None else bool(event.waiting_input)
            if self._stable:
                self._last_stable_at = now
            if event.text:
                self._last_line = event.text
                self._last_line_at = now
                if event_id is not None:
                    self._last_event_id = event_id
        elif event.is_line:
            self._last_line = event.text or ""
            self._last_line_at = now
            if event_id is not None:
                self._last_event_id = event_id
            self._observed_lines += 1
            self._lines_since_trigger += 1
            self._stable = bool(event.waiting_input)
            if self._stable:
                self._last_stable_at = now

            speaker = self._clean_speaker(event.speaker)
            prev_streak = self._same_speaker_streak
            speaker_changed = bool(speaker and self._last_speaker and speaker != self._last_speaker)
            if speaker:
                if speaker == self._last_speaker:
                    self._same_speaker_streak += 1
                else:
                    self._last_speaker = speaker
                    self._same_speaker_streak = 1
                # 新命名角色首次登场：跳过开局第一句（还没建立基准），之后自然给反应。
                if speaker not in self._seen_speakers:
                    self._seen_speakers.add(speaker)
                    if self.config.new_character_enabled and self._observed_lines >= 2:
                        self._pending.append(_Signal(
                            "new_character", 0.72, f"new_character:{speaker}", event_id, now,
                        ))

            scene = event.scene_label or ""
            if scene and self._last_scene and scene != self._last_scene:
                self._pending.append(_Signal(
                    "scene", 0.65, f"scene_change:{scene}", event_id, now,
                ))
            if scene:
                self._last_scene = scene

            score, reason = self._text_intensity(event.text or "")
            # 长独白后突然换人打断并带强标点，提升剧情张力分。
            if speaker_changed and prev_streak >= 4 and any(ch in (event.text or "") for ch in "！!？?"):
                score = min(1.0, score + 0.20)
                reason = f"{reason}+turn_shift" if reason else "turn_shift"
            if score > 0:
                self._pending.append(_Signal("text", score, reason, event_id, now))

        if event.is_intensity_signal:
            score = {
                "choice": 1.0,
                "jump": 0.85,
                "end": 0.75,
                "scene": 0.65,
                "bgm": 0.5,
                "sprite": 0.45,
            }.get(event.kind, 0.4)
            self._pending.append(_Signal(
                event.kind, score, f"{event.kind}:{event_id or '-'}", event_id, now,
            ))

    def _text_intensity(self, text: str) -> tuple[float, str]:
        """从台词里估一个“激烈程度”，只做保守的启发式。

        单独一个关键词不会越过默认阈值；关键词 + 强烈标点/停顿才会。
        """
        if not text:
            return 0.0, ""
        score = 0.0
        reasons: list[str] = []
        marks = sum(text.count(ch) for ch in "！!？?")
        if marks >= 2:
            score += 0.25
            reasons.append(f"marks={marks}")
        if "……" in text or "..." in text or "——" in text:
            score += 0.15
            reasons.append("pause")
        keywords = [kw for kw in self.config.intensity_keywords if kw and kw in text]
        if keywords:
            score += min(0.7, 0.55 + 0.15 * (len(keywords) - 1))
            reasons.append("keywords=" + ",".join(keywords[:3]))
        return min(1.0, score), "+".join(reasons)

    def note_user_activity(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self._user_spoke_at = now
        self._last_line_at = now  # treat interaction as a reset for idle
        self._ignored_streak = 0  # 玩家主动互动，重置自适应退避
        self._lines_since_trigger = 0
        self._pending.clear()  # 玩家刚动过，别把之前的强度信号补放出来

    def mute_for(self, seconds: float, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self._muted_until = max(self._muted_until, now + max(0.0, seconds))
        self._pending.clear()

    @property
    def chattiness(self) -> int:
        if self.chattiness_override is not None:
            return self.chattiness_override
        return max(0, min(4, int(self.config.chattiness)))

    def set_chattiness(self, level: int) -> None:
        """运行时调整话痨度；0 关闭主动搭话，1-4 依次更频繁。"""
        self.chattiness_override = max(0, min(4, int(level)))

    def _effective_cooldown(self) -> float:
        level = self.chattiness
        cooldown = self.config.cooldown_seconds * _COOLDOWN_SCALE.get(level, 1.0)
        if self.config.adaptive_backoff and self._ignored_streak > 1:
            backoff = min(2.0, 1.0 + 0.35 * (self._ignored_streak - 1))
            cooldown *= backoff
        return cooldown

    def _cooldown_ok(self, now: float) -> bool:
        level = self.chattiness
        if level <= 0:
            return False
        if now < self._muted_until:
            return False
        if now - self._last_trigger_at < self._effective_cooldown():
            return False
        cutoff = now - 600.0
        while self._trigger_times and self._trigger_times[0] < cutoff:
            self._trigger_times.popleft()
        limit = max(
            1,
            round(self.config.max_unsolicited_per_10min * _MAX_PER_10MIN_SCALE.get(level, 1.0)),
        )
        return len(self._trigger_times) < limit

    def _mark(self, trigger: Trigger, now: float) -> Trigger:
        self._last_trigger_at = now
        self._trigger_times.append(now)
        self._last_triggered_event_id = self._last_event_id
        self._lines_since_trigger = 0
        self._ignored_streak = min(4, self._ignored_streak + 1)
        return trigger

    def _release_pending(self, now: float) -> Trigger | None:
        if not self._pending:
            return None
        ttl = self.config.pending_ttl_seconds
        if self.chattiness >= 4:
            ttl = max(ttl, 30.0)
        if ttl > 0:
            self._pending = [signal for signal in self._pending if now - signal.at <= ttl]
        if not self._pending:
            return None
        # 等页面稳定后再释放，避免在选项/演出中抢话。
        if not self._stable:
            return None
        if not self._cooldown_ok(now):
            return None
        signal = max(self._pending, key=lambda item: item.score)
        self._pending.clear()
        threshold = self.config.intensity_threshold + _INTENSITY_SHIFT.get(
            self.chattiness, 0.0,
        )
        threshold = max(0.0, min(1.0, threshold))
        if signal.score < threshold:
            return None
        ids = tuple(item.event_id for item in (signal,) if item.event_id is not None)
        kind = "new_character" if signal.kind == "new_character" else "intensity"
        return self._mark(Trigger(kind, signal.reason, signal.score, now, ids), now)

    def tick(
        self,
        *,
        foreground: bool,
        input_idle_seconds: float,
        now: float | None = None,
    ) -> Trigger | None:
        now = time.monotonic() if now is None else now
        if not foreground:
            self.last_block = "游戏不在前台"
            return None
        if now - self._user_spoke_at < 8.0:
            self.last_block = "玩家刚操作过"
            return None

        intensity = self._release_pending(now)
        if intensity is not None:
            self.last_block = ""
            return intensity

        if not self._stable or self._last_stable_at is None:
            self.last_block = "页面未稳定（自动播放/演出/选项）"
            return None
        # 同一条对白已经主动搭过话，不再反复骚扰挂机玩家。
        if self._last_event_id is not None and self._last_event_id == self._last_triggered_event_id:
            self.last_block = "当前对白已搭过话，等待新剧情"
            return None
        # 玩家正在操作时不插话；超高话痨度下把门槛放宽到 1 秒。
        required_input_idle = _INPUT_IDLE.get(self.chattiness, 3.0)
        if input_idle_seconds < required_input_idle:
            self.last_block = f"键鼠仍在操作（{input_idle_seconds:.1f}s < {required_input_idle:.0f}s）"
            return None

        idle_for = now - max(self._last_line_at, self._last_stable_at)
        idle_scale = _IDLE_SCALE.get(self.chattiness, 1.0)
        ids = (self._last_event_id,) if self._last_event_id is not None else ()

        # 剧情节拍触发：连续看过足够多的新台词后，在玩家短暂停顿消化时自然接话。
        beat_threshold = self.config.beat_pause_seconds * idle_scale
        if self._lines_since_trigger >= self.config.beat_min_lines and idle_for >= beat_threshold:
            if not self._cooldown_ok(now):
                self.last_block = "冷却或 10 分钟次数上限"
                return None
            self.last_block = ""
            lines = self._lines_since_trigger
            return self._mark(
                Trigger(
                    "story_beat",
                    f"read {lines} lines, paused {idle_for:.0f}s / threshold {beat_threshold:.0f}s",
                    0.65,
                    now,
                    ids,
                ),
                now,
            )

        chars = len(self._last_line)
        reading_extra = min(
            self.config.reading_extra_max_seconds,
            chars * self.config.reading_seconds_per_char,
        )
        threshold = (self.config.idle_seconds + reading_extra) * idle_scale
        if idle_for < threshold:
            self.last_block = f"停留 {idle_for:.0f}s < {threshold:.0f}s"
            return None
        if not self._cooldown_ok(now):
            self.last_block = "冷却或 10 分钟次数上限"
            return None
        self.last_block = ""
        return self._mark(
            Trigger("idle", f"page stable {idle_for:.0f}s / threshold {threshold:.0f}s", 0.55, now, ids),
            now,
        )

    @property
    def pending(self) -> tuple[_Signal, ...]:
        return tuple(self._pending)

    @property
    def stable(self) -> bool:
        return self._stable

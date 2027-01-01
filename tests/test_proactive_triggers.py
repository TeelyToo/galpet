"""Tests for refactored proactive chatting trigger engine and reply modes."""

from __future__ import annotations

import unittest

from galpet.config import TriggerSettings
from galpet.core.events import GameEvent
from galpet.interaction.modes import COMMENT_BEAT, GREET_CHARACTER, QUICK_CHAT, ROAST_SCENE, classify_reply_tool
from galpet.triggers.engine import TriggerEngine


def _line(speaker: str, text: str, seq: int = 1) -> GameEvent:
    return GameEvent(
        game_id="zzz", session_id="s1", source="zzz_ocr",
        kind="line", seq=seq, speaker=speaker, text=text, waiting_input=True,
    )


class ProactiveTriggerTests(unittest.TestCase):
    def test_idle_does_not_retrigger_on_same_frozen_line(self) -> None:
        cfg = TriggerSettings(idle_seconds=20.0, cooldown_seconds=10.0, adaptive_backoff=False)
        engine = TriggerEngine(cfg)
        engine.seed_speakers(["安比"])
        engine.observe(_line("安比", "今天天气不错。", seq=1), event_id=10, now=100.0)

        t1 = engine.tick(foreground=True, input_idle_seconds=5.0, now=130.0)
        self.assertIsNotNone(t1)
        self.assertEqual(t1.kind, "idle")

        # Even after cooldown passes, same frozen event_id must NOT re-trigger
        t2 = engine.tick(foreground=True, input_idle_seconds=60.0, now=200.0)
        self.assertIsNone(t2)
        self.assertIn("已搭过话", engine.last_block)

    def test_story_beat_triggers_after_burst_then_short_pause(self) -> None:
        cfg = TriggerSettings(
            idle_seconds=45.0, beat_min_lines=4, beat_pause_seconds=10.0,
            cooldown_seconds=30.0, new_character_enabled=False,
        )
        engine = TriggerEngine(cfg)
        for i in range(4):
            engine.observe(_line("安比", f"第{i + 1}句普通对白。", seq=i + 1), event_id=i + 1, now=100.0 + i * 2)

        # Too early (paused only 5s < 10s)
        self.assertIsNone(engine.tick(foreground=True, input_idle_seconds=5.0, now=111.0))
        # Paused 11s >= 10s (way before 45s idle!)
        trig = engine.tick(foreground=True, input_idle_seconds=5.0, now=117.0)
        self.assertIsNotNone(trig)
        self.assertEqual(trig.kind, "story_beat")

    def test_new_character_triggers_only_for_unseen_named_speakers(self) -> None:
        cfg = TriggerSettings(cooldown_seconds=10.0, new_character_enabled=True)
        engine = TriggerEngine(cfg)
        engine.seed_speakers(["安比"])

        # Seeded speaker does not trigger new_character
        engine.observe(_line("安比", "我们走吧。", seq=1), event_id=1, now=100.0)
        self.assertIsNone(engine.tick(foreground=True, input_idle_seconds=5.0, now=101.0))

        # Unknown placeholder "???" does not trigger new_character
        engine.observe(_line("???", "……", seq=2), event_id=2, now=102.0)
        self.assertIsNone(engine.tick(foreground=True, input_idle_seconds=5.0, now=103.0))

        # Brand new named speaker triggers new_character
        engine.observe(_line("星见雅", "这里交给我。", seq=3), event_id=3, now=104.0)
        trig = engine.tick(foreground=True, input_idle_seconds=5.0, now=105.0)
        self.assertIsNotNone(trig)
        self.assertEqual(trig.kind, "new_character")
        self.assertEqual(trig.reason, "new_character:星见雅")

    def test_adaptive_backoff_stretches_cooldown_and_resets_on_user_activity(self) -> None:
        cfg = TriggerSettings(
            cooldown_seconds=50.0, idle_seconds=10.0,
            adaptive_backoff=True, new_character_enabled=False,
        )
        engine = TriggerEngine(cfg)
        engine.observe(_line("安比", "第一句。", seq=1), event_id=1, now=100.0)
        t1 = engine.tick(foreground=True, input_idle_seconds=5.0, now=120.0)
        self.assertIsNotNone(t1)

        # Second trigger: streak=1 -> cooldown 1.0x = 50s -> triggers at 170+
        engine.observe(_line("安比", "第二句。", seq=2), event_id=2, now=155.0)
        t2 = engine.tick(foreground=True, input_idle_seconds=5.0, now=175.0)
        self.assertIsNotNone(t2)

        # Third trigger: streak=2 -> cooldown 1.35x = 67.5s! At +55s (230.0) it should still be blocked!
        engine.observe(_line("安比", "第三句。", seq=3), event_id=3, now=210.0)
        self.assertIsNone(engine.tick(foreground=True, input_idle_seconds=5.0, now=230.0))

        # User speaks -> resets backoff streak immediately
        engine.note_user_activity(now=231.0)
        self.assertEqual(engine._ignored_streak, 0)
        self.assertAlmostEqual(engine._effective_cooldown(), 50.0)

    def test_proactive_reply_tool_classification(self) -> None:
        self.assertEqual(classify_reply_tool("story_beat", ""), COMMENT_BEAT)
        self.assertEqual(classify_reply_tool("new_character", ""), GREET_CHARACTER)
        self.assertEqual(classify_reply_tool("intensity", ""), ROAST_SCENE)
        self.assertEqual(classify_reply_tool("idle", ""), QUICK_CHAT)


if __name__ == "__main__":
    unittest.main()

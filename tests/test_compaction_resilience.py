"""Tests for compaction self-healing, bounded retries, banter routing, and bubble resilience."""

from __future__ import annotations

import json
import queue
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from galpet.config import PROJECT_DIR, MemorySettings, load_config
from galpet.core.events import GameEvent
from galpet.interaction.modes import (
    ANSWER_QUESTION,
    EXPLAIN_CHARACTER,
    PREDICT_PLOT,
    QUICK_CHAT,
    RECALL_SCENE,
    ROAST_SCENE,
    classify_reply_tool,
)
from galpet.interaction.speech import Utterance
from galpet.memory.compactor import MemoryCompactor
from galpet.memory.companion import CompanionCompactor
from galpet.memory.store import Store


class _StaticLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def chat(self, *args, **kwargs):
        self.calls += 1
        idx = min(self.calls - 1, len(self._responses) - 1)
        return self._responses[idx]


class CompactionResilienceTests(unittest.TestCase):
    def test_companion_compactor_merges_duplicate_keys_and_repairs_source_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("hsr", "HSR", "ocr")
                branch_id = store.ensure_branch("hsr", "main")
                store.add_companion_turn("t1", "user", "以后叫我开拓者吧", game_id="hsr", branch_id=branch_id, at_seq=1)
                store.add_companion_turn("t2", "user", "算了还是叫我主人好了", game_id="hsr", branch_id=branch_id, at_seq=2)
                turns = store.companion_turns_since(0, 10)
                id1, id2 = turns[0]["id"], turns[1]["id"]

                payload = json.dumps({
                    "memories": [
                        {
                            "category": "identity",
                            "key": "称呼",
                            "content": "希望被称呼为开拓者",
                            "importance": 0.7,
                            "action": "upsert",
                            "source_ids": [id1],
                            "quote": "以后叫我开拓者吧",
                        },
                        {
                            "category": "identity",
                            "key": " 称呼 ",
                            "content": "希望被称呼为主人",
                            "importance": 0.9,
                            "action": "upsert",
                            # Intentionally wrong source_id -> auto-repaired by quote match
                            "source_ids": [99999],
                            "quote": "算了还是叫我主人好了",
                        },
                        {
                            "category": "other",
                            "key": "幻觉项",
                            "content": "编造的偏好",
                            "importance": 0.5,
                            "action": "upsert",
                            "source_ids": [id1],
                            "quote": "原文里根本没有这句话",
                        },
                    ],
                }, ensure_ascii=False)
                compactor = CompanionCompactor(store, _StaticLLM([payload]), MemorySettings(retry_seconds=0))
                self.assertTrue(compactor.compact(force=True))
                self.assertEqual(store.companion_cursor()[0], id2)
                mems, _ = store.companion_context("主人", memory_limit=10, recent_limit=0)
                self.assertEqual(len(mems), 1)
                self.assertEqual(mems[0]["content"], "希望被称呼为主人")

    def test_companion_compactor_stops_infinite_retry_after_consecutive_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("hsr", "HSR", "ocr")
                branch_id = store.ensure_branch("hsr", "main")
                store.add_companion_turn("t1", "user", "测试玩家原话", game_id="hsr", branch_id=branch_id, at_seq=1)
                last_id = store.companion_turns_since(0, 10)[-1]["id"]

                llm = _StaticLLM(["not valid json at all"])
                compactor = CompanionCompactor(store, llm, MemorySettings(retry_seconds=1))
                self.assertFalse(compactor.compact(force=True))
                self.assertEqual(store.companion_cursor()[0], 0)
                # Second consecutive content failure skips the stuck cursor window cleanly
                self.assertFalse(compactor.compact(force=True))
                self.assertEqual(store.companion_cursor()[0], last_id)
                # Raw turn is still preserved in companion_turns
                self.assertEqual(len(store.companion_turns_since(0, 10)), 1)

    def test_memory_compactor_sanitizes_out_of_batch_evidence_and_partial_deletions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("hsr", "HSR", "ocr")
                store.ensure_session("s1", "hsr")
                branch_id = store.ensure_branch("hsr", "main")
                now = time.time() - 20.0
                e1 = store.add_event(GameEvent(
                    game_id="hsr", session_id="s1", source="hsr_ocr",
                    kind="line", seq=1, speaker="三月七", text="这就是二相乐园啊！", ts=now + 1,
                ))
                e2 = store.add_event(GameEvent(
                    game_id="hsr", session_id="s1", source="hsr_ocr",
                    kind="line", seq=2, speaker="UI", text="跳过 自动 菜单", ts=now + 2,
                ))
                e3 = store.add_event(GameEvent(
                    game_id="hsr", session_id="s1", source="hsr_ocr",
                    kind="line", seq=3, speaker="丹恒", text="保持警惕，周围不对劲。", ts=now + 3,
                ))

                # Model cites out-of-batch evidence IDs (99999 and deleted e2), invalid supersedes,
                # and requests deleting both valid UI noise (e2) and valid dialogue (e3, should be skipped).
                payload = json.dumps({
                    "scene_summary": "三月七和丹恒抵达二相乐园并保持警惕。",
                    "scene_detail": "三月七对二相乐园感到好奇，丹恒提醒保持警惕。",
                    "characters": [{
                        "name": "丹恒",
                        "brief": "冷静谨慎的列车组成员",
                        "evidence": [e3, 99999, e2],
                    }],
                    "facts": [{
                        "subject": "二相乐园",
                        "kind": "plot",
                        "content": "众人抵达二相乐园，丹恒察觉周围异常。",
                        "importance": 1.5,
                        "supersedes": 88888,
                        "evidence": [e1, 99999],
                    }],
                    "resolved_predictions": [{"id": 77777, "outcome": "hit"}],
                    "delete_events": [
                        {"id": e2, "category": "ui_noise", "duplicate_of": None},
                        {"id": e3, "category": "ocr_error", "duplicate_of": None},
                    ],
                }, ensure_ascii=False)

                compactor = MemoryCompactor(store, _StaticLLM([payload]), MemorySettings(batch_events=5, min_lines=1))
                update = compactor.compact("hsr", branch_id)
                self.assertIsNotNone(update)
                self.assertEqual(store.memory_cursor("hsr", branch_id)[1], 3)
                # Valid UI noise e2 was deleted; valid plot dialogue e3 was preserved by best_effort!
                remaining_ids = [r["id"] for r in store.conn.execute("SELECT id FROM events ORDER BY id")]
                self.assertEqual(remaining_ids, [e1, e3])

    def test_memory_compactor_purges_corrupt_ocr_and_skips_after_two_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("hsr", "HSR", "ocr")
                store.ensure_session("s1", "hsr")
                branch_id = store.ensure_branch("hsr", "main")
                e_good = store.add_event(GameEvent(
                    game_id="hsr", session_id="s1", source="hsr_ocr",
                    kind="line", seq=1, speaker="星", text="正常测试剧情台词。",
                ))
                e_ctrl = store.add_event(GameEvent(
                    game_id="hsr", session_id="s1", source="hsr_ocr",
                    kind="line", seq=2, speaker="星", text="乱码\x00\ufffd测试",
                ))
                e_garbled = store.add_event(GameEvent(
                    game_id="hsr", session_id="s1", source="hsr_ocr",
                    kind="line", seq=3, speaker="星", text="@#$%^&*()!~a",
                ))
                compactor = MemoryCompactor(
                    store, _StaticLLM(["not json"]),
                    MemorySettings(batch_events=5, min_lines=1, retry_seconds=1),
                )
                # Failure #1 keeps cursor and raw events intact
                self.assertIsNone(compactor.compact("hsr", branch_id, force=True, respect_retry=False))
                self.assertEqual(store.memory_cursor("hsr", branch_id)[1], 0)
                # Failure #2 purges corrupt OCR rows (e_ctrl, e_garbled), keeps e_good, and advances cursor
                self.assertIsNone(compactor.compact("hsr", branch_id, force=True, respect_retry=False))
                self.assertEqual(store.memory_cursor("hsr", branch_id)[1], 3)
                remaining_ids = [r["id"] for r in store.conn.execute("SELECT id FROM events ORDER BY id")]
                self.assertEqual(remaining_ids, [e_good])
                self.assertNotIn(e_ctrl, remaining_ids)
                self.assertNotIn(e_garbled, remaining_ids)

    def test_banter_and_serious_question_routing(self) -> None:
        self.assertEqual(classify_reply_tool("user", "哈哈这人也太能装了吧"), ROAST_SCENE)
        self.assertEqual(classify_reply_tool("user", "笑死，太离谱了"), ROAST_SCENE)
        self.assertEqual(classify_reply_tool("user", "在吗"), QUICK_CHAT)
        self.assertEqual(classify_reply_tool("user", "服了真逗"), ROAST_SCENE)
        self.assertEqual(classify_reply_tool("user", "这画面还挺好看的"), QUICK_CHAT)
        self.assertEqual(classify_reply_tool("user", "刚才发生了什么？"), RECALL_SCENE)
        self.assertEqual(classify_reply_tool("user", "这个人是谁啊？"), EXPLAIN_CHARACTER)
        self.assertEqual(classify_reply_tool("user", "你猜后面会不会反转"), PREDICT_PLOT)
        self.assertEqual(classify_reply_tool("user", "为什么他突然说要离开乐园？"), RECALL_SCENE)
        self.assertEqual(classify_reply_tool("user", "帮我分析一下当前局势吧"), ANSWER_QUESTION)
        # Direct pet teasing / interaction stays in concise pet-chat mode (not 6-sentence plot analysis)
        from galpet.interaction.modes import PET_CHAT
        self.assertEqual(classify_reply_tool("user", "你是废物吗"), PET_CHAT)
        self.assertEqual(classify_reply_tool("user", "你卡了吗？"), PET_CHAT)
        self.assertEqual(classify_reply_tool("user", "你好聪明啊"), PET_CHAT)
        # Asking pet about a character/plot still routes to analytical ANSWER_QUESTION
        self.assertEqual(classify_reply_tool("user", "你觉得他是不是凶手？"), ANSWER_QUESTION)

    def test_bubble_exits_unfocused_empty_editing_and_ignores_stale_interrupt(self) -> None:
        from galpet.ui.polished_pet import PolishedPetWindow

        # Lightweight state test without needing a Tk display server
        win = PolishedPetWindow.__new__(PolishedPetWindow)
        win._closing = False
        win._editing = True
        win._display_text = ""
        win._surface_bg = "#1b2734"
        win.always_on_top = False
        win._menu = None
        win._last_topmost_sync = time.monotonic()
        win.ui_queue = queue.Queue()
        win.text = MagicMock()
        win.text.get.return_value = "   \n"
        win.root = MagicMock()
        win.root.focus_displayof.return_value = None
        win._restore_bubble_style = MagicMock()
        win._queue_character_front = MagicMock()
        win._paint_emotion = MagicMock()
        win._keep_character_front = MagicMock()

        # Incoming utterance should exit stale unfocused empty editing state and render!
        u = Utterance(say="气场摆得是很足，就是战绩还配不上。", emotion="smug")
        win.ui_queue.put(("interrupt", "hsr", None))
        win.ui_queue.put(("utterance", "hsr", u))
        win.ui_queue.put(("interrupt", "hsr", None))
        win._poll()

        self.assertFalse(win._editing)
        self.assertTrue(u.ui_displayed)
        self.assertEqual(win._display_text, u.say)
        win.text.insert.assert_called_with("1.0", u.say)
        win.text.yview_moveto.assert_called_with(0.0)

    def test_prompt_cache_prefix_shared_and_static_system_rules(self) -> None:
        from galpet.interaction.modes import MOVE_ORDER
        from galpet.interaction.prompts import fast_system_rules, followup_system_rules
        from galpet.memory.context import ContextComposer
        from galpet.persona import select_only

        cfg = load_config(PROJECT_DIR / "config.example.toml")
        self.assertEqual(cfg.memory.max_recent_lines, 24)
        self.assertEqual(cfg.memory.batch_events, 80)
        self.assertEqual(cfg.memory.companion_min_turns, 12)

        composer = ContextComposer(cfg)
        sys_compact = composer.system("user", compact=True)
        sys_full = composer.system("user", compact=False)
        shared_always = "\n\n".join(
            part for part in (
                select_only(composer.simulation, "always"),
                select_only(composer.role_card, "always"),
            ) if part
        ).strip()
        self.assertTrue(shared_always)
        # Both compact and full system prompts MUST begin with the exact same byte-identical always prefix
        self.assertTrue(sys_compact.startswith(shared_always))
        self.assertTrue(sys_full.startswith(shared_always))
        # Static rules do not vary across turns
        self.assertEqual(fast_system_rules(30), fast_system_rules(30))
        self.assertEqual(
            followup_system_rules(60, list(MOVE_ORDER)),
            followup_system_rules(60, list(MOVE_ORDER)),
        )

    def test_single_sentence_greeting_only_matches_short_greetings_and_commands(self) -> None:
        from galpet.interaction.modes import is_single_sentence_greeting

        # Should match: short greetings & control commands (1 sentence is enough)
        for text in ("在吗", "在吗？", "Fairy 在吗", "你好", "晚安~", "谢谢你", "别吵啦", "安静一下", "等一下", "继续"):
            self.assertTrue(is_single_sentence_greeting(text), msg=text)

        # Must NOT match: banter, plot remarks, or questions mentioning characters/story
        for text in (
            "哈哈这人好装",
            "这画面还挺好看的",
            "谢谢你，顺便讲讲刚才发生了什么",
            "别吵，那个人是谁",
            "继续分析一下这段伏笔",
            "在吗帮我看看丹恒怎么了",
        ):
            self.assertFalse(is_single_sentence_greeting(text), msg=text)

    def test_memory_compactor_recovers_from_invalid_tool_call_json_via_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("silver_palace", "白银之城", "ocr")
                store.ensure_session("s1", "silver_palace")
                branch_id = store.ensure_branch("silver_palace", "main")
                e1 = store.add_event(GameEvent(
                    game_id="silver_palace", session_id="s1", source="silver_palace_ocr",
                    kind="line", seq=1, speaker="莉兹·侦探", text="一名执照医师。",
                ))

                class _BrokenToolLLM:
                    def __init__(self):
                        self.chat_fallback_called = False

                    def chat_messages(self, *args, **kwargs):
                        # Simulate truncated/broken tool call JSON arguments
                        return {
                            "tool_calls": [{
                                "function": {
                                    "name": "commit_memory_batch",
                                    "arguments": '{"scene_summary": "截断的 JSON...',
                                }
                            }]
                        }

                    def chat(self, *args, **kwargs):
                        self.chat_fallback_called = True
                        return json.dumps({
                            "scene_summary": "莉兹侦探在调查格林医师的线索。",
                            "facts": [{
                                "subject": "格林",
                                "kind": "plot",
                                "content": "格林是一名执照医师。",
                                "evidence": [e1],
                            }],
                        }, ensure_ascii=False)

                llm = _BrokenToolLLM()
                compactor = MemoryCompactor(store, llm, MemorySettings(batch_events=5, min_lines=1))
                update = compactor.compact("silver_palace", branch_id)
                self.assertTrue(llm.chat_fallback_called)
                self.assertIsNotNone(update)
                self.assertEqual(store.memory_cursor("silver_palace", branch_id)[1], 1)

    def test_user_context_puts_stable_blocks_first_and_consolidated_tools_work(self) -> None:
        from galpet.agent import TOOLS, MemoryTools
        from galpet.memory.context import ContextComposer, MemoryRetriever

        self.assertEqual(len(TOOLS), 6)
        tool_names = {t["function"]["name"] for t in TOOLS}
        self.assertEqual(
            tool_names,
            {"search_memory", "get_character", "get_events", "get_scene", "get_facts", "expand_relations"},
        )

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("sp", "白银之城", "ocr")
                store.ensure_session("s1", "sp")
                branch_id = store.ensure_branch("sp", "main")
                e1 = store.add_event(GameEvent(
                    game_id="sp", session_id="s1", source="sp_ocr",
                    kind="line", seq=1, speaker="莉兹·侦探", text="先看这本笔记本。",
                ))
                store.add_summary("sp", branch_id, "scene", 1, 1, "莉兹开始调查笔记本。", detail="详细经过")
                fid = store.add_fact("sp", branch_id, "格林", "是一名执照医师", 1, 1, kind="plot")

                # Consolidated tools dispatch single id, timeline around_seq, and subject queries
                mt = MemoryTools(store, "sp", branch_id)
                ev_single = json.loads(mt.call("get_events", {"id": e1}))
                self.assertTrue(ev_single.get("found"))
                self.assertEqual(ev_single["id"], e1)
                ev_tl = json.loads(mt.call("get_events", {"around_seq": 1}))
                self.assertEqual(len(ev_tl["events"]), 1)
                fact_single = json.loads(mt.call("get_facts", {"id": fid}))
                self.assertTrue(fact_single.get("found"))
                fact_list = json.loads(mt.call("get_facts", {"subject": "格林"}))
                self.assertEqual(len(fact_list["facts"]), 1)

                # Two turns with different player questions share identical stable prefix before 【当前】
                cfg = load_config(PROJECT_DIR / "config.example.toml")
                comp = ContextComposer(cfg)
                ret = MemoryRetriever(store, cfg.memory)
                u1 = comp.user(ret.build("sp", branch_id, "玩家主动提问", "问题一", catalog=True, light=True), "玩家主动提问", "问题一")
                u2 = comp.user(ret.build("sp", branch_id, "玩家主动提问", "问题二", catalog=True, light=True), "玩家主动提问", "问题二")
                self.assertLess(u1.index("【记忆目录】"), u1.index("【当前】"))
                self.assertLess(u1.index("【剧情记忆】"), u1.index("【当前】"))
                self.assertNotIn("【未验证预测】", u1)
                self.assertNotIn("（暂无）", u1)
                prefix_end = u1.index("【当前】")
                self.assertEqual(u1[:prefix_end], u2[:prefix_end])

    def test_facts_capped_at_4_and_associations_deduplicated_with_relationships_and_facts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("sp", "白银之城", "ocr")
                store.ensure_session("s1", "sp")
                branch_id = store.ensure_branch("sp", "main")
                e1 = store.add_event(GameEvent(
                    game_id="sp", session_id="s1", source="sp_ocr",
                    kind="line", seq=1, speaker="莉兹·侦探", text="格林是一名执照医师，照片指向辛德瑞拉案。",
                ))
                payload = json.dumps({
                    "scene_summary": "莉兹调查格林与辛德瑞拉案。",
                    "characters": [{
                        "name": "莉兹·侦探",
                        "brief": "侦探",
                        "relationships": [{"target": "厄什栗·助手", "label": "搭档"}],
                        "evidence": [e1],
                    }],
                    "facts": [
                        {"subject": "格林", "kind": "character", "content": "格林是一名执照医师", "evidence": [e1]},
                        {"subject": "案子", "kind": "plot", "content": "关键线索2", "evidence": [e1]},
                        {"subject": "案子", "kind": "plot", "content": "关键线索3", "evidence": [e1]},
                        {"subject": "案子", "kind": "thread", "content": "关键伏笔4", "evidence": [e1]},
                        {"subject": "案子", "kind": "plot", "content": "超额琐碎事实5", "evidence": [e1]},
                    ],
                    "associations": [
                        # Duplicate of characters[].relationships -> dropped
                        {"source": "莉兹·侦探", "relation": "助手搭档", "target": "厄什栗·助手", "evidence": [e1]},
                        # Duplicate of facts ("格林" + "执照医师") -> dropped
                        {"source": "格林", "relation": "职业", "target": "执照医师", "evidence": [e1]},
                        # Unique cross-entity clue -> kept!
                        {"source": "照片", "relation": "指向", "target": "辛德瑞拉案", "evidence": [e1]},
                        # Duplicate entity pair ("照片", "辛德瑞拉案") -> dropped
                        {"source": "照片", "relation": "关联", "target": "辛德瑞拉案", "evidence": [e1]},
                    ],
                }, ensure_ascii=False)
                compactor = MemoryCompactor(store, _StaticLLM([payload]), MemorySettings(batch_events=5, min_lines=1))
                update = compactor.compact("sp", branch_id)
                self.assertIsNotNone(update)
                self.assertEqual(update.facts, 4)
                assocs = store.conn.execute("SELECT source, relation, target FROM associations ORDER BY id").fetchall()
                self.assertEqual(
                    [(r["source"], r["relation"], r["target"]) for r in assocs],
                    [("莉兹·侦探", "搭档", "厄什栗·助手"), ("照片", "指向", "辛德瑞拉案")],
                )
                # Store.add_association updates same (source, target) pair in place instead of duplicating!
                store.add_association("sp", branch_id, "莉兹·侦探", "亲密搭档", "厄什栗·助手", evidence_seq=2)
                assocs2 = store.conn.execute("SELECT source, relation, target FROM associations ORDER BY id").fetchall()
                self.assertEqual(len(assocs2), 2)
                self.assertEqual(assocs2[0]["relation"], "亲密搭档")


if __name__ == "__main__":
    unittest.main()

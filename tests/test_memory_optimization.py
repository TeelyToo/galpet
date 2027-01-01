"""Tests for memory mechanism optimizations: OCR guards, prefilter, FTS5 reader, hybrid compaction, tool dedup."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from galpet.agent import MemoryTools
from galpet.config import MemorySettings
from galpet.core.events import GameEvent
from galpet.memory.compactor import MemoryCompactor
from galpet.memory.prefilter import prefilter_events
from galpet.memory.store import Store
from galpet.ocr import Dialogue, DialogueFilter, same_dialogue


class _FailingLLM:
    def chat(self, *args, **kwargs):
        raise AssertionError("LLM should not be called for local-only noise batch")

    def chat_messages(self, *args, **kwargs):
        raise AssertionError("LLM should not be called for local-only noise batch")


class MemoryOptimizationTests(unittest.TestCase):
    def test_same_dialogue_guards_numbers_and_negation(self) -> None:
        self.assertFalse(same_dialogue("我们今天八点在广场见面吧", "我们今天九点在广场见面吧"))
        self.assertFalse(same_dialogue("我刚才在走廊里看见他了", "我刚才在走廊里没看见他"))
        self.assertFalse(same_dialogue("密码是123456没错吧", "密码是123457没错吧"))
        self.assertTrue(same_dialogue("我们今天八点在广场见面吧！", "我们今天八点在广场见面吧"))

    def test_dialogue_filter_keeps_same_short_line_from_different_speakers(self) -> None:
        filt = DialogueFilter(stable_frames=2)
        d1 = Dialogue("安比", "嗯。")
        self.assertIsNone(filt.observe(d1))
        accepted1 = filt.observe(d1)
        self.assertEqual(accepted1, d1)
        filt.commit(d1)

        d2 = Dialogue("妮可", "嗯。")
        self.assertIsNone(filt.observe(d2))
        accepted2 = filt.observe(d2)
        self.assertEqual(accepted2, d2)

    def test_prefilter_detects_noise_prefix_and_duplicates_conservatively(self) -> None:
        now = time.time()
        rows = [
            {"id": 1, "branch_id": "b1", "kind": "line", "source": "zzz_ocr", "ts": now, "speaker": "A", "text": "...!!!"},
            {"id": 2, "branch_id": "b1", "kind": "line", "source": "zzz_ocr", "ts": now + 1, "speaker": "A", "text": "跳过 自动 菜单"},
            {"id": 3, "branch_id": "b1", "kind": "line", "source": "zzz_ocr", "ts": now + 2, "speaker": "安比", "text": "我觉得这件事"},
            {"id": 4, "branch_id": "b1", "kind": "line", "source": "zzz_ocr", "ts": now + 3, "speaker": "安比", "text": "我觉得这件事并不简单"},
            {"id": 5, "branch_id": "b1", "kind": "line", "source": "zzz_ocr", "ts": now + 5, "speaker": "安比", "text": "我觉得这件事并不简单"},
            {"id": 6, "branch_id": "b1", "kind": "line", "source": "zzz_ocr", "ts": now + 6, "speaker": "安比", "text": "我们八点在门口集合"},
            {"id": 7, "branch_id": "b1", "kind": "line", "source": "zzz_ocr", "ts": now + 7, "speaker": "安比", "text": "我们九点在门口集合"},
        ]
        res = prefilter_events(rows, branch_id="b1")
        kept_ids = [r["id"] for r in res.kept]
        self.assertEqual(kept_ids, [4, 6, 7])
        deleted_ids = {d["id"]: d for d in res.local_deletions}
        self.assertEqual(set(deleted_ids), {1, 2, 3, 5})
        self.assertEqual(deleted_ids[1]["category"], "ocr_error")
        self.assertEqual(deleted_ids[2]["category"], "ui_noise")
        self.assertEqual(deleted_ids[3]["duplicate_of"], 4)
        self.assertEqual(deleted_ids[5]["duplicate_of"], 4)

    def test_local_noise_batch_bypasses_llm_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("zzz", "ZZZ", "ocr")
                store.ensure_session("s1", "zzz")
                branch_id = store.ensure_branch("zzz", "main")
                old_ts = time.time() - 10.0
                noise_texts = [
                    "跳过 自动 菜单",
                    "菜单 返回 确认",
                    "相机 暂离 快捷轮盘",
                    "ESC 返回 取消",
                    "回顾 对话记录 隐藏",
                ]
                for i, text in enumerate(noise_texts, 1):
                    store.add_event(GameEvent(
                        game_id="zzz", session_id="s1", source="zzz_ocr",
                        kind="line", seq=i, speaker="UI", text=text,
                        ts=old_ts + i,
                    ))
                settings = MemorySettings(batch_events=5, min_lines=5)
                compactor = MemoryCompactor(store, _FailingLLM(), settings)
                self.assertTrue(compactor.should_compact("zzz", branch_id))
                # Entire batch is UI noise -> local prefilter commits & advances cursor without LLM!
                update = compactor.compact("zzz", branch_id)
                self.assertIsNotNone(update)
                self.assertEqual(update.lines, 0)
                self.assertEqual(store.memory_cursor("zzz", branch_id)[1], 5)
                # Confirm all 5 UI noise events were actually deleted from events table
                remaining = store.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                self.assertEqual(remaining, 0)

    def test_reader_uses_fts5_and_respects_pinned_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("zzz", "ZZZ", "ocr")
                store.ensure_session("s1", "zzz")
                branch_id = store.ensure_branch("zzz", "main")
                e1 = store.add_event(GameEvent(
                    game_id="zzz", session_id="s1", source="zzz_ocr",
                    kind="line", seq=1, speaker="哲", text="绳匠在六分街开了家录像店",
                ))
                store.add_event(GameEvent(
                    game_id="zzz", session_id="s1", source="zzz_ocr",
                    kind="line", seq=2, speaker="铃", text="六分街录像店后面藏着秘密",
                ))
                reader = Store.reader(db)
                try:
                    self.assertTrue(reader.fts_enabled)
                    self.assertTrue(reader.memory_fts_enabled)
                    # Pin cursor to seq 1 so seq 2 is hidden (anti-spoiler)
                    reader.pin_cursor("zzz", branch_id, e1, 1)
                    hits = reader.search("zzz", branch_id, "六分街录像店", limit=5)
                    self.assertEqual(len(hits), 1)
                    self.assertEqual(hits[0]["seq"], 1)
                finally:
                    reader.close()

    def test_memory_tools_deduplicates_calls_and_hits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("zzz", "ZZZ", "ocr")
                store.ensure_session("s1", "zzz")
                branch_id = store.ensure_branch("zzz", "main")
                for i in range(1, 5):
                    store.add_event(GameEvent(
                        game_id="zzz", session_id="s1", source="zzz_ocr",
                        kind="line", seq=i, speaker="安比", text=f"空洞调查报告第{i}条线索",
                    ))
                tools = MemoryTools(store, "zzz", branch_id)
                first = json.loads(tools.call("search_memory", {"query": "空洞调查", "limit": 2}))
                self.assertEqual(len(first["lines"]), 2)
                first_ids = {row["id"] for row in first["lines"]}

                # Identical call returns cached pointer
                dup = json.loads(tools.call("search_memory", {"query": "空洞调查", "limit": 2}))
                self.assertTrue(dup.get("cached"))

                # Different tool with same keyword prioritizes unseen lines
                second = json.loads(tools.call("recall_memory", {"query": "空洞调查", "limit": 2}))
                second_ids = {row["id"] for row in second["lines"]}
                self.assertEqual(len(second_ids), 2)
                self.assertTrue(first_ids.isdisjoint(second_ids))

    def test_cold_unhit_memories_pruned_fifo_while_hot_memories_preserved_for_compression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("zzz", "ZZZ", "ocr")
                store.ensure_session("s1", "zzz")
                branch_id = store.ensure_branch("zzz", "main")
                e1 = store.add_event(GameEvent(
                    game_id="zzz", session_id="s1", source="zzz_ocr",
                    kind="line", seq=10, speaker="安比", text="测试剧情",
                ))
                store.set_memory_cursor("zzz", branch_id, e1, 10)
                cold_id = store.add_fact("zzz", branch_id, "路人", "从未被命中的琐碎事实", 1, 1, kind="plot")
                hot_id = store.add_fact("zzz", branch_id, "主线", "多次被命中的核心线索", 2, 2, kind="plot")

                settings = MemorySettings(
                    stored_fact_limit=100, fact_miss_limit=10,
                    recent_protect_count=0, prune_batch_limit=20,
                )
                # Advance memory clock past fact_miss_limit (15 turns)
                store.conn.execute(
                    "INSERT OR REPLACE INTO memory_turn_counters(game_id,branch_id,turns,read_events,read_scenes) VALUES(?,?,?,?,?)",
                    ("zzz", branch_id, 20, 0, 0),
                )
                # Cold fact: hits=0, last_hit_clock=0 (age=20 >= 10)
                store.conn.execute(
                    "INSERT OR REPLACE INTO memory_usage(game_id,branch_id,kind,ref_id,hits,last_hit_turn,last_hit_clock) VALUES(?,?,?,?,?,?,?)",
                    ("zzz", branch_id, "facts", cold_id, 0, 0, 0),
                )
                # Hot fact: hits=4 (>= promote_hits=3), last_hit_clock=0
                store.conn.execute(
                    "INSERT OR REPLACE INTO memory_usage(game_id,branch_id,kind,ref_id,hits,last_hit_turn,last_hit_clock) VALUES(?,?,?,?,?,?,?)",
                    ("zzz", branch_id, "facts", hot_id, 4, 0, 0),
                )
                store._commit()

                store.prune_memory_history("zzz", branch_id, settings)
                # Cold unhit fact was directly evicted even though count << 100
                self.assertIsNone(store.fact_by_id("zzz", branch_id, cold_id))
                # Hot frequently-hit fact was preserved (not deleted by cold prune)
                self.assertIsNotNone(store.fact_by_id("zzz", branch_id, hot_id))

                # Add a newer fact so count=2 exceeds stored_fact_limit=1; older hot_id enters compression
                store.add_fact("zzz", branch_id, "主线", "最新一条事实", 3, 3, kind="plot")
                tight = MemorySettings(stored_fact_limit=1, fact_miss_limit=10)
                cands = store.retention_candidates("zzz", branch_id, tight)
                cand_fact_ids = [row["id"] for table, row in cands if table == "facts"]
                self.assertIn(hot_id, cand_fact_ids)

    def test_gradual_pruning_respects_batch_limit_and_protects_recent_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("zzz", "ZZZ", "ocr")
                store.ensure_session("s1", "zzz")
                branch_id = store.ensure_branch("zzz", "main")
                e1 = store.add_event(GameEvent(
                    game_id="zzz", session_id="s1", source="zzz_ocr",
                    kind="line", seq=100, speaker="安比", text="测试剧情",
                ))
                store.set_memory_cursor("zzz", branch_id, e1, 100)
                fact_ids = [
                    store.add_fact("zzz", branch_id, "路人", f"冷事实{i}", i, i, kind="plot")
                    for i in range(1, 11)
                ]
                store.conn.execute(
                    "INSERT OR REPLACE INTO memory_turn_counters(game_id,branch_id,turns,read_events,read_scenes) VALUES(?,?,?,?,?)",
                    ("zzz", branch_id, 100, 0, 0),
                )
                for fid in fact_ids:
                    store.conn.execute(
                        "INSERT OR REPLACE INTO memory_usage(game_id,branch_id,kind,ref_id,hits,last_hit_turn,last_hit_clock) VALUES(?,?,?,?,?,?,?)",
                        ("zzz", branch_id, "facts", fid, 0, 0, 0),
                    )
                store._commit()

                # Batch cap = 3, protect newest 4 -> first pass removes only oldest 3 (ids 1,2,3)
                settings = MemorySettings(
                    stored_fact_limit=5, fact_miss_limit=20,
                    prune_batch_limit=3, recent_protect_count=4,
                )
                pruned1 = store.prune_memory_history("zzz", branch_id, settings)
                self.assertEqual(pruned1.get("facts"), 3)
                remaining1 = [r["id"] for r in store.conn.execute("SELECT id FROM facts ORDER BY id")]
                self.assertEqual(remaining1, fact_ids[3:])

                # Second pass removes next oldest 3 (ids 4,5,6); newest 4 (7,8,9,10) stay protected
                pruned2 = store.prune_memory_history("zzz", branch_id, settings)
                self.assertEqual(pruned2.get("facts"), 3)
                remaining2 = [r["id"] for r in store.conn.execute("SELECT id FROM facts ORDER BY id")]
                self.assertEqual(remaining2, fact_ids[6:])

                # Third pass removes 0 because only the 4 protected recent rows remain
                pruned3 = store.prune_memory_history("zzz", branch_id, settings)
                self.assertEqual(pruned3.get("facts", 0), 0)

    def test_hit_memories_accumulate_hits_on_compression_and_supersession(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("zzz", "ZZZ", "ocr")
                store.ensure_session("s1", "zzz")
                branch_id = store.ensure_branch("zzz", "main")
                e1 = store.add_event(GameEvent(
                    game_id="zzz", session_id="s1", source="zzz_ocr",
                    kind="line", seq=10, speaker="安比", text="测试剧情",
                ))
                store.set_memory_cursor("zzz", branch_id, e1, 10)
                f1 = store.add_fact("zzz", branch_id, "主线", "旧线索", 1, 1, kind="plot")
                f2 = store.add_fact("zzz", branch_id, "主线", "修订后的新线索", 2, 2, kind="plot")
                store.conn.execute(
                    "INSERT OR REPLACE INTO memory_usage(game_id,branch_id,kind,ref_id,hits,last_hit_turn,last_hit_clock) VALUES(?,?,?,?,?,?,?)",
                    ("zzz", branch_id, "facts", f1, 5, 10, 10),
                )
                store._commit()

                # Superseding fact carries over old hits (5 -> new fact gets +5)
                store.supersede_fact("zzz", branch_id, f1, f2, 2)
                f2_hits = store.conn.execute(
                    "SELECT hits FROM memory_usage WHERE kind='facts' AND ref_id=?", (f2,),
                ).fetchone()["hits"]
                self.assertEqual(f2_hits, 5)

                # Any hit fact (even hits=1) is never directly deleted by prune_memory_history
                f3 = store.add_fact("zzz", branch_id, "线索", "只命中过一次的记忆", 3, 3, kind="plot")
                store.add_fact("zzz", branch_id, "线索", "较新记忆A", 4, 4, kind="plot")
                store.add_fact("zzz", branch_id, "线索", "较新记忆B", 5, 5, kind="plot")
                store.add_fact("zzz", branch_id, "线索", "最新记忆C", 6, 6, kind="plot")
                prev_arch = store.add_summary("zzz", branch_id, "archive", 0, 5, "旧长期简介", detail="旧长期简介")
                store.conn.execute(
                    "INSERT OR REPLACE INTO memory_turn_counters(game_id,branch_id,turns,read_events,read_scenes) VALUES(?,?,?,?,?)",
                    ("zzz", branch_id, 200, 0, 0),
                )
                store.conn.execute(
                    "INSERT OR REPLACE INTO memory_usage(game_id,branch_id,kind,ref_id,hits,last_hit_turn,last_hit_clock) VALUES(?,?,?,?,?,?,?)",
                    ("zzz", branch_id, "facts", f3, 2, 1, 1),
                )
                store.conn.execute(
                    "INSERT OR REPLACE INTO memory_usage(game_id,branch_id,kind,ref_id,hits,last_hit_turn,last_hit_clock) VALUES(?,?,?,?,?,?,?)",
                    ("zzz", branch_id, "summaries", prev_arch, 7, 5, 5),
                )
                store._commit()

                settings = MemorySettings(stored_fact_limit=1, fact_miss_limit=10, recent_protect_count=0)
                store.prune_memory_history("zzz", branch_id, settings)
                # f3 has hits=2 -> MUST NOT be directly pruned
                self.assertIsNotNone(store.fact_by_id("zzz", branch_id, f3))

                # Compress f3 into new archive -> new archive inherits previous(7) + f3(2) = 9 hits!
                cands = [(t, r) for t, r in store.retention_candidates("zzz", branch_id, settings) if t == "facts" and r["id"] == f3]
                self.assertEqual(len(cands), 1)
                prev_row = store.latest_summary("zzz", branch_id, "archive")
                committed = store.commit_retention(
                    "zzz", branch_id, store.cursor("zzz", branch_id), prev_row, cands,
                    {"plot": "合并后的长期剧情", "characters": "", "facts": "合并线索",
                     "threads": "", "associations": "", "character_updates": []},
                    settings=settings,
                )
                self.assertTrue(committed)
                new_arch = store.latest_summary("zzz", branch_id, "archive")
                new_hits = store.conn.execute(
                    "SELECT hits FROM memory_usage WHERE kind='summaries' AND ref_id=?", (new_arch["id"],),
                ).fetchone()["hits"]
                self.assertEqual(new_hits, 9)

    def test_prediction_expiration_and_compactor_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("zzz", "ZZZ", "ocr")
                store.ensure_session("s1", "zzz")
                branch_id = store.ensure_branch("zzz", "main")
                e1 = store.add_event(GameEvent(
                    game_id="zzz", session_id="s1", source="zzz_ocr",
                    kind="line", seq=10, speaker="安比", text="测试剧情",
                ))
                store.set_memory_cursor("zzz", branch_id, e1, 10)
                pids = [
                    store.add_prediction("zzz", branch_id, f"猜测{i}", 0.6, [e1], i)
                    for i in range(1, 6)
                ]
                # Keep newest 2 open predictions -> oldest 3 become expired
                expired_count = store.expire_old_predictions("zzz", branch_id, keep=2, resolved_at_seq=10)
                self.assertEqual(expired_count, 3)
                open_ids = [r["id"] for r in store.open_predictions("zzz", branch_id)]
                self.assertEqual(open_ids, [pids[4], pids[3]])

                # Compactor resolves an open prediction atomically
                store.add_event(GameEvent(
                    game_id="zzz", session_id="s1", source="zzz_ocr",
                    kind="line", seq=11, speaker="安比", text="果然如此！",
                ))

                class _ResolvingLLM:
                    def chat(self, *args, **kwargs):
                        return json.dumps({
                            "scene_summary": "安比证实了之前的猜测。",
                            "resolved_predictions": [
                                {"id": pids[4], "outcome": "hit", "resolution": "剧情证实了猜测5"}
                            ],
                        }, ensure_ascii=False)

                compactor = MemoryCompactor(store, _ResolvingLLM(), MemorySettings(batch_events=1, min_lines=1))
                update = compactor.compact("zzz", branch_id)
                self.assertIsNotNone(update)
                row = store.conn.execute("SELECT outcome, resolution FROM predictions WHERE id=?", (pids[4],)).fetchone()
                self.assertEqual(row["outcome"], "hit")
                self.assertEqual(row["resolution"], "剧情证实了猜测5")

    def test_associations_receive_hits_from_evidence_event_and_cocited_characters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.sqlite3"
            with Store(db) as store:
                store.ensure_game("zzz", "ZZZ", "ocr")
                store.ensure_session("s1", "zzz")
                branch_id = store.ensure_branch("zzz", "main")
                e1 = store.add_event(GameEvent(
                    game_id="zzz", session_id="s1", source="zzz_ocr",
                    kind="line", seq=10, speaker="安比", text="妮可又欠债了。",
                ))
                store.upsert_character("zzz", branch_id, "安比", profile="狡兔屋成员", seq=10)
                store.upsert_character("zzz", branch_id, "妮可", profile="狡兔屋老大", seq=10)
                store.upsert_character("zzz", branch_id, "比利", profile="枪手", seq=10)
                store.add_association("zzz", branch_id, "安比", "搭档", "妮可", evidence_seq=10)
                store.add_association("zzz", branch_id, "安比", "同事", "比利", evidence_seq=8)
                a_ev = store.conn.execute(
                    "SELECT id FROM associations WHERE source='安比' AND target='妮可'"
                ).fetchone()["id"]
                a_pair = store.conn.execute(
                    "SELECT id FROM associations WHERE source='安比' AND target='比利'"
                ).fetchone()["id"]

                # Turn 1: citing event e1 (seq=10) credits a_ev (evidence_seq=10)
                store.record_memory_turn(
                    "zzz", branch_id, "turn-1", [f"event:{e1}"],
                    MemorySettings(), anchor_seq=10,
                )
                hits_ev = store.conn.execute(
                    "SELECT hits FROM memory_usage WHERE kind='associations' AND ref_id=?", (a_ev,)
                ).fetchone()["hits"]
                self.assertEqual(hits_ev, 1)

                # Turn 2: co-citing both 安比 and 比利 credits a_pair (source=安比, target=比利)
                store.record_memory_turn(
                    "zzz", branch_id, "turn-2", ["character:安比", "character:比利"],
                    MemorySettings(), anchor_seq=10,
                )
                hits_pair = store.conn.execute(
                    "SELECT hits FROM memory_usage WHERE kind='associations' AND ref_id=?", (a_pair,)
                ).fetchone()["hits"]
                self.assertEqual(hits_pair, 1)

    def test_memory_worker_pauses_during_active_dialogue(self) -> None:
        from galpet.config import (
            AgentSettings, AppConfig, GameProfile, LLMSettings,
            PersonaSettings, TriggerSettings, UiSettings, VoiceSettings,
        )
        from galpet.memory.worker import MemoryWorker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "mem.sqlite3"
            cfg = AppConfig(
                path=root / "config.toml", project_dir=root, data_dir=root,
                legacy_db_path=root / "legacy.sqlite3",
                game=GameProfile("zzz", "ZZZ", "ZZZ.exe", "zzz"),
                log_path=root / "galpet.log", trace_path=root / "trace.jsonl",
                games={"zzz": GameProfile("zzz", "ZZZ", "ZZZ.exe", "zzz")},
                llm=LLMSettings(), memory=MemorySettings(), agent=AgentSettings(),
                trigger=TriggerSettings(), voice=VoiceSettings(enabled=False),
                ui=UiSettings(), persona=PersonaSettings(),
            )
            worker = MemoryWorker(cfg, _FailingLLM(), db_path=db)
            try:
                worker.begin_dialogue()
                self.assertTrue(worker.dialogue_active)
                worker.request("zzz", "main")
                # While dialogue is active, task does not finish (waits for dialogue idle)
                self.assertFalse(worker.wait_idle(timeout=0.15))
                worker.end_dialogue()
                self.assertFalse(worker.dialogue_active)
                self.assertTrue(worker.wait_idle(timeout=2.0))
            finally:
                worker.stop()


if __name__ == "__main__":
    unittest.main()

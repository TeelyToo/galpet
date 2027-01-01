"""Tests for voice response speed optimizations: cache-before-ready, weight-aware keys, and cancellation."""

from __future__ import annotations

import io
import tempfile
import threading
import time
import unittest
import wave
from dataclasses import replace
from pathlib import Path

from galpet.config import AppConfig, AgentSettings, GameProfile, LLMSettings, MemorySettings, PersonaSettings, TriggerSettings, UiSettings, VoiceSettings
from galpet.interaction.speech import Utterance
from galpet.voice.engine import TTSEngine
from galpet.voice.sink import VoiceSink


def _make_wav(frames: int = 1600, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def _make_config(root: Path, *, server_config: str = "") -> AppConfig:
    refs_dir = root / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    ref_wav = refs_dir / "neutral.wav"
    ref_wav.write_bytes(_make_wav(800))
    (refs_dir / "refs.json").write_text(
        '{"emotions": {"neutral": [{"audio": "neutral.wav", "text": "你好", "lang": "zh"}]}}',
        encoding="utf-8",
    )
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return AppConfig(
        path=root / "config.toml",
        project_dir=root,
        data_dir=data_dir,
        legacy_db_path=data_dir / "legacy.sqlite3",
        game=GameProfile("zzz", "ZZZ", "ZZZ.exe", "zzz"),
        log_path=data_dir / "galpet.log",
        trace_path=data_dir / "trace.jsonl",
        games={"zzz": GameProfile("zzz", "ZZZ", "ZZZ.exe", "zzz")},
        llm=LLMSettings(),
        memory=MemorySettings(),
        agent=AgentSettings(),
        trigger=TriggerSettings(),
        voice=VoiceSettings(
            enabled=True,
            refs_dir=str(refs_dir),
            cache_dir=str(data_dir / "voice_cache"),
            server_dir=str(root),
            server_config=server_config,
            auto_start=False,
            streaming_mode=2,
            prebuffer_ms=200,
        ),
        ui=UiSettings(),
        persona=PersonaSettings(),
    )


class _DummyBaseSink:
    def __init__(self) -> None:
        self.displayed: list[str] = []

    def display(self, utterance: Utterance) -> bool:
        utterance.ui_displayed = True
        self.displayed.append(utterance.say)
        return True

    def speak(self, utterance: Utterance) -> bool:
        return self.display(utterance)

    def hold(self, utterance: Utterance) -> bool:
        return True

    def interrupt(self) -> None:
        pass


class _DummyPlayer:
    def __init__(self) -> None:
        self.played_streams = 0
        self.last_first_frame_at = time.monotonic()
        self.last_prebuffer_seconds = 0.01
        self.last_underruns = 0

    def play_stream(self, stream, cancel: threading.Event) -> bool:
        while not cancel.is_set():
            chunk = stream.read(timeout=0.05, cancel=cancel)
            if chunk:
                continue
            if stream.ended:
                break
        self.played_streams += 1
        return True

    def stop(self) -> None:
        pass


class VoiceSpeedTests(unittest.TestCase):
    def test_cached_wav_plays_even_when_server_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(Path(tmp))
            engine = TTSEngine(cfg)
            # Do NOT call start(); simulate server not ready and bootstrap still pending!
            utterance = Utterance(say="你好呀。", emotion="neutral", turn_id="t1")
            ref = engine.profile.choose("neutral", "你好呀。")
            req = engine._request("你好呀。", ref)
            key = engine._cache_key(req, ref)
            engine._write_cache(key, _make_wav(1600))

            self.assertFalse(engine.server_ready)
            self.assertTrue(engine.has_cached(utterance))

            # Start worker thread only (without bootstrap completing)
            worker = threading.Thread(target=engine._worker, daemon=True)
            worker.start()
            try:
                base = _DummyBaseSink()
                player = _DummyPlayer()
                sink = VoiceSink(base, engine, player)
                sink.prepare(utterance)
                delivered = sink.speak(utterance)
                self.assertTrue(delivered)
                self.assertEqual(player.played_streams, 1)
            finally:
                engine.stop()
                worker.join(1.0)

    def test_cache_key_changes_when_weight_file_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "weights"
            weights.mkdir()
            gpt = weights / "fairy.ckpt"
            sovits = weights / "fairy.pth"
            gpt.write_bytes(b"v1-gpt")
            sovits.write_bytes(b"v1-sovits")
            yaml_path = root / "tts.yaml"
            yaml_path.write_text(
                f"custom:\n  t2s_weights_path: {gpt.as_posix()}\n  vits_weights_path: {sovits.as_posix()}\n",
                encoding="utf-8",
            )
            cfg = _make_config(root, server_config=str(yaml_path))
            e1 = TTSEngine(cfg)
            ref = e1.profile.choose("neutral", "测试")
            k1 = e1._cache_key(e1._request("测试", ref), ref)

            # Replace weight file content (different size) while keeping path & YAML unchanged
            sovits.write_bytes(b"v2-sovits-updated-weights")
            e2 = TTSEngine(cfg)
            k2 = e2._cache_key(e2._request("测试", ref), ref)
            self.assertNotEqual(k1, k2)

    def test_cancel_aborts_active_http_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(Path(tmp))
            engine = TTSEngine(cfg)
            closed = threading.Event()

            class _FakeResponse:
                def close(self) -> None:
                    closed.set()

            with engine._response_lock:
                engine._active_response = _FakeResponse()
                engine._active_uid = "u-1"
            engine.cancel()
            self.assertTrue(closed.is_set())

    def test_consecutive_timeouts_trigger_async_restart_and_instant_text_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(Path(tmp))
            cfg = replace(cfg, voice=replace(cfg.voice, auto_start=True))
            engine = TTSEngine(cfg)
            engine._bootstrap_done.set()
            engine._server_ready.set()

            restart_started = threading.Event()
            allow_restart_finish = threading.Event()

            def fake_restart(timeout: float) -> bool:
                restart_started.set()
                allow_restart_finish.wait(2.0)
                return True

            engine._server.is_up = lambda: True
            engine._server.restart = fake_restart

            try:
                # Timeout #1: stays ready (single transient spike)
                engine._handle_transport_failure(TimeoutError("timed out"))
                self.assertTrue(engine.server_ready)
                self.assertFalse(restart_started.is_set())

                # Timeout #2: immediately drops server_ready (non-blocking text fallback!) and restarts in background
                t0 = time.monotonic()
                engine._handle_transport_failure(TimeoutError("timed out"))
                self.assertLess(time.monotonic() - t0, 0.2)
                self.assertFalse(engine.server_ready)
                self.assertTrue(restart_started.wait(1.0))

                # While background restart is running, VoiceSink speaks immediately as text (0s TTS wait!)
                base = _DummyBaseSink()
                sink = VoiceSink(base, engine, _DummyPlayer())
                u = Utterance(say="服务重启期间直接出字不卡顿。", emotion="neutral")
                t1 = time.monotonic()
                sink.prepare(u)
                self.assertTrue(sink.speak(u))
                self.assertLess(time.monotonic() - t1, 0.2)
                self.assertEqual(base.displayed, [u.say])

                # Once background restart finishes, server_ready automatically returns True
                allow_restart_finish.set()
                engine._recover_thread.join(2.0)
                self.assertTrue(engine.server_ready)
            finally:
                allow_restart_finish.set()
                engine.stop()


if __name__ == "__main__":
    unittest.main()

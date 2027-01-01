"""Run GPT-SoVITS with a bounded cache of exact reference audio features."""

from __future__ import annotations

import runpy
import sys
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any


_MAX_CACHE_BYTES = 48 * 1024 * 1024
# 若流式客户端超时断开导致生成器长时间停在 yield 未被拉取，超过该秒数后回收旧生成器释放锁。
_ABANDONED_YIELD_SECONDS = 5.0


def _install_inference_lock(tts_class, *, abandoned_yield_seconds: float = _ABANDONED_YIELD_SECONDS) -> None:
    """TTS 的 prompt_cache 和模型状态由整个生成器共享，禁止请求交错修改。

    同时防止流式客户端超时断连后，挂起在 yield 的孤儿生成器永久占住锁导致服务假死。
    """
    original = tts_class.run
    lock = threading.Lock()
    state_lock = threading.Lock()
    holder: dict[str, Any] = {"gen": None, "in_yield": False, "yielded_at": 0.0}

    def _acquire_or_reclaim() -> None:
        while not lock.acquire(timeout=0.5):
            stale = None
            with state_lock:
                if (
                    holder["in_yield"]
                    and holder["gen"] is not None
                    and (time.monotonic() - holder["yielded_at"]) >= abandoned_yield_seconds
                ):
                    stale = holder["gen"]
            if stale is not None:
                try:
                    # 仅在旧生成器安全停在 yield 时关闭它；若此刻恰好恢复执行会抛 ValueError，忽略即可。
                    stale.close()
                except Exception:  # noqa: BLE001
                    pass

    @wraps(original)
    def run(self, *args, **kwargs):
        def _guarded():
            _acquire_or_reclaim()
            try:
                with state_lock:
                    holder["gen"] = gen
                    holder["in_yield"] = False
                    holder["yielded_at"] = 0.0
                for chunk in original(self, *args, **kwargs):
                    with state_lock:
                        holder["in_yield"] = True
                        holder["yielded_at"] = time.monotonic()
                    try:
                        yield chunk
                    finally:
                        with state_lock:
                            holder["in_yield"] = False
            finally:
                with state_lock:
                    if holder["gen"] is gen:
                        holder["gen"] = None
                        holder["in_yield"] = False
                        holder["yielded_at"] = 0.0
                lock.release()

        gen = _guarded()
        return gen

    tts_class.run = run


@dataclass
class _ReferenceFeatures:
    semantic: Any
    spectrum: Any
    audio_16k: Any
    raw_audio: Any
    raw_rate: int
    size: int

    @classmethod
    def snapshot(cls, prompt: dict) -> _ReferenceFeatures | None:
        spectrum, audio_16k = prompt["refer_spec"][0]
        tensors = (prompt["prompt_semantic"], spectrum, audio_16k, prompt["raw_audio"])
        size = sum(t.numel() * t.element_size() for t in tensors if t is not None)
        if size > _MAX_CACHE_BYTES:
            return None
        copied = [t.detach().to("cpu", copy=True) if t is not None else None for t in tensors]
        return cls(*copied, prompt["raw_sr"], size)

    def restore(self, prompt: dict, path: str, device) -> None:
        semantic, spectrum, audio_16k, raw = (
            t.to(device, copy=True) if t is not None else None
            for t in (self.semantic, self.spectrum, self.audio_16k, self.raw_audio)
        )
        prompt["prompt_semantic"] = semantic
        prompt["raw_audio"] = raw
        prompt["raw_sr"] = self.raw_rate
        specs = prompt.get("refer_spec")
        if specs:
            specs[0] = (spectrum, audio_16k)
        else:
            prompt["refer_spec"] = [(spectrum, audio_16k)]
        prompt["ref_audio_path"] = path


def _install_reference_cache(tts_class, max_entries: int) -> None:
    original = tts_class.set_ref_audio
    lock = threading.RLock()

    @wraps(original)
    def set_ref_audio(self, ref_audio_path: str):
        with lock:
            try:
                path = Path(ref_audio_path).resolve()
                stat = path.stat()
                cfg = self.configs
                state = (
                    weakref.ref(self.vits_model), weakref.ref(self.cnhuhbert_model),
                    cfg.version, str(cfg.device), cfg.is_half,
                    cfg.sampling_rate, cfg.filter_length, cfg.hop_length, cfg.win_length,
                )
            except (OSError, AttributeError, TypeError):
                return original(self, ref_audio_path)

            if getattr(self, "_galpet_reference_state", None) != state:
                self._galpet_reference_state = state
                self._galpet_references = OrderedDict()
            cache = self._galpet_references
            key = (path, stat.st_size, stat.st_mtime_ns)
            features = cache.get(key)
            if features is not None:
                try:
                    features.restore(self.prompt_cache, ref_audio_path, cfg.device)
                except (RuntimeError, TypeError, ValueError, AttributeError):
                    cache.pop(key)
                else:
                    cache.move_to_end(key)
                    print("[Galpet TTS] reference cache hit", flush=True)
                    return None

            result = original(self, ref_audio_path)
            try:
                features = _ReferenceFeatures.snapshot(self.prompt_cache)
            except (RuntimeError, TypeError, ValueError, AttributeError, KeyError, IndexError):
                return result
            if features is not None:
                cache[key] = features
                while len(cache) > max_entries or sum(x.size for x in cache.values()) > _MAX_CACHE_BYTES:
                    cache.popitem(last=False)
                print("[Galpet TTS] reference cached", flush=True)
            return result

    tts_class.set_ref_audio = set_ref_audio


def main() -> None:
    script = Path(sys.argv[1]).resolve()
    max_entries = int(sys.argv[2])
    sys.argv = [str(script), *sys.argv[3:]]
    root = Path.cwd()
    sys.path[:0] = [str(root), str(root / "GPT_SoVITS")]
    try:
        from GPT_SoVITS.TTS_infer_pack.TTS import TTS

        _install_inference_lock(TTS)
        if max_entries > 0:
            _install_reference_cache(TTS, max_entries)
    except (ImportError, AttributeError) as exc:
        print(f"[Galpet TTS] inference wrapper unavailable: {exc}", flush=True)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

"""Shared OCR switch for the desktop UI and independent capture processes."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from galpet.core.logging_policy import process_alive
from galpet.ocr import Region


def write_json(path: Path, data: dict, *, attempts: int = 6):
    """原子写 JSON；Windows 杀软/索引器短暂占用目标时退避重试。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False)
    last_error: OSError | None = None
    for attempt in range(max(1, attempts)):
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            temporary.write_text(payload, encoding="utf-8")
            os.replace(temporary, path)
            return
        except OSError as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(min(0.25, 0.015 * (2 ** attempt)))
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    assert last_error is not None
    raise last_error


class OCRControl:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.directory = data_dir / "ocr"
        self.path = self.directory / "control.json"

    def region_path(self, game_id: str) -> Path:
        """每个游戏的 OCR 识别区域独立存放在 data/games/<game_id>/ocr_region.json。"""
        return self.data_dir / "games" / game_id / "ocr_region.json"

    def read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data.get("enabled"), bool):
                raise ValueError("invalid OCR switch")
            return data
        except FileNotFoundError:
            return {"enabled": True, "revision": "initial"}
        except (OSError, ValueError, AttributeError):
            return {"enabled": False, "revision": "invalid"}

    def set_enabled(self, enabled: bool) -> dict:
        data = {**self.read(), "enabled": enabled, "revision": uuid.uuid4().hex}
        write_json(self.path, data)
        return self.status()

    @staticmethod
    def _parse_region(raw) -> Region | None:
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            try:
                return Region(*(float(v) for v in raw))
            except (TypeError, ValueError):
                return None
        return None

    def get_region(self, game_id: str) -> tuple[Region | None, str]:
        """读取指定游戏独立的识别区域与版本号；首次发现旧 control.json 区域时自动迁移。"""
        path = self.region_path(game_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return self._parse_region(data.get("region")), str(data.get("revision") or "file")
        except (FileNotFoundError, OSError, ValueError):
            pass

        # 兼容旧版 shared control.json 中的 regions.<game_id>，迁移到对应游戏目录。
        legacy = self.read().get("regions")
        if isinstance(legacy, dict) and game_id in legacy:
            region = self._parse_region(legacy.get(game_id))
            if region is not None:
                try:
                    self.set_region(game_id, region)
                    return self.get_region(game_id)
                except OSError:
                    return region, "legacy"
        return None, "default"

    def set_region(self, game_id: str, region: Region | None) -> None:
        """仅更新指定游戏的独立识别区域文件，不影响其他游戏。"""
        payload = {
            "game_id": game_id,
            "region": [region.left, region.top, region.right, region.bottom] if region is not None else None,
            "revision": uuid.uuid4().hex,
            "updated_at": time.time(),
        }
        write_json(self.region_path(game_id), payload)
        # 如果旧 control.json 里还残留该游戏的 regions 项，顺手清理，避免再回流。
        shared = self.read()
        legacy = shared.get("regions")
        if isinstance(legacy, dict) and game_id in legacy:
            cleaned = dict(legacy)
            cleaned.pop(game_id, None)
            updated = {**shared, "revision": uuid.uuid4().hex}
            if cleaned:
                updated["regions"] = cleaned
            else:
                updated.pop("regions", None)
            write_json(self.path, updated)

    def report(self, game_id: str, state: str):
        try:
            if state == "stopped":
                (self.directory / f"worker-{os.getpid()}.json").unlink(missing_ok=True)
                return True
            write_json(
                self.directory / f"worker-{os.getpid()}.json",
                {"pid": os.getpid(), "parent_pid": os.getppid(), "game_id": game_id, "state": state,
                 "updated_at": time.time()},
            )
            return True
        except OSError:
            # 状态心跳只是可观测信息；写失败绝不能杀死真正的 OCR 采集。
            return False

    def status(self) -> dict:
        workers = []
        for path in self.directory.glob("worker-*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if (time.time() - data["updated_at"] < 15
                        and data["state"] != "stopped" and process_alive(int(data["pid"]))):
                    workers.append(data)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return {**self.read(), "workers": workers}

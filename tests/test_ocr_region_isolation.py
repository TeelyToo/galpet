"""Tests for per-game isolated OCR region storage, legacy migration, and non-ZZZ manual selection."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from galpet.ocr import Dialogue, DialogueLayout, Region
from galpet.ocr_capture import recognize_dialogue
from galpet.ocr_control import OCRControl


class OCRRegionIsolationTests(unittest.TestCase):
    def test_regions_are_stored_per_game_and_never_mix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            ctrl = OCRControl(data_dir)
            r_zzz = Region(0.21, 0.725, 0.79, 0.90)
            r_hsr = Region(0.15, 0.76, 0.85, 0.93)

            ctrl.set_region("zzz", r_zzz)
            ctrl.set_region("hsr", r_hsr)

            self.assertTrue((data_dir / "games" / "zzz" / "ocr_region.json").is_file())
            self.assertTrue((data_dir / "games" / "hsr" / "ocr_region.json").is_file())
            self.assertEqual(ctrl.get_region("zzz")[0], r_zzz)
            self.assertEqual(ctrl.get_region("hsr")[0], r_hsr)

            # Resetting hsr leaves zzz completely untouched
            ctrl.set_region("hsr", None)
            self.assertIsNone(ctrl.get_region("hsr")[0])
            self.assertEqual(ctrl.get_region("zzz")[0], r_zzz)

    def test_legacy_shared_control_json_migrates_per_game(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "ocr").mkdir(parents=True, exist_ok=True)
            (data_dir / "ocr" / "control.json").write_text(
                json.dumps({
                    "enabled": True,
                    "revision": "old",
                    "regions": {
                        "zzz": [0.20, 0.72, 0.80, 0.90],
                        "hsr": [0.15, 0.75, 0.85, 0.92],
                    },
                }),
                encoding="utf-8",
            )
            ctrl = OCRControl(data_dir)
            z_region, _ = ctrl.get_region("zzz")
            self.assertEqual(z_region, Region(0.20, 0.72, 0.80, 0.90))
            self.assertTrue((data_dir / "games" / "zzz" / "ocr_region.json").is_file())

            # hsr legacy entry is still preserved and migrates cleanly when accessed
            h_region, _ = ctrl.get_region("hsr")
            self.assertEqual(h_region, Region(0.15, 0.75, 0.85, 0.92))
            self.assertTrue((data_dir / "games" / "hsr" / "ocr_region.json").is_file())
            # Once all legacy regions migrated, shared control.json no longer carries regions dict
            self.assertNotIn("regions", ctrl.read())

    def test_non_zzz_manual_selection_accepts_centered_and_left_aligned_speakers(self) -> None:
        image = Image.new("RGB", (1920, 1080))
        self.addCleanup(image.close)
        args = SimpleNamespace(
            layout=DialogueLayout.load("generic"),
            profile="generic",
            min_score=0.75,
            capture_region=Region(0.15, 0.75, 0.85, 0.93),
        )
        # Left-aligned speaker name (common in traditional visual novels / RPGs)
        left_rows = [
            ("姬子", (0.04, 0.08, 0.16, 0.28)),
            ("欢迎来到二相乐园，大家小心。", (0.04, 0.42, 0.80, 0.68)),
        ]
        with patch("PIL.ImageStat.Stat", return_value=SimpleNamespace(stddev=[30])), \
                patch("galpet.ocr_capture.ocr_rows", return_value=left_rows):
            res_left = recognize_dialogue(None, image, args)
        self.assertEqual(res_left, Dialogue("姬子", "欢迎来到二相乐园，大家小心。"))

        # Centered speaker name (like Honkai: Star Rail)
        center_rows = [
            ("三月七", (0.44, 0.08, 0.56, 0.28)),
            ("哇，这里的夜景也太壮观了吧！", (0.12, 0.42, 0.88, 0.68)),
        ]
        with patch("PIL.ImageStat.Stat", return_value=SimpleNamespace(stddev=[30])), \
                patch("galpet.ocr_capture.ocr_rows", return_value=center_rows):
            res_center = recognize_dialogue(None, image, args)
        self.assertEqual(res_center, Dialogue("三月七", "哇，这里的夜景也太壮观了吧！"))

    def test_inline_colon_dialogue_supports_single_wrapped_and_rejects_ui_labels(self) -> None:
        image = Image.new("RGB", (1920, 1080))
        self.addCleanup(image.close)
        layout = DialogueLayout.load("generic")

        def run(rows, *, profile="generic", capture_region=None):
            args = SimpleNamespace(
                layout=DialogueLayout.load(profile),
                profile=profile,
                min_score=0.75,
                capture_region=capture_region,
            )
            with patch("PIL.ImageStat.Stat", return_value=SimpleNamespace(stddev=[30])), \
                    patch("galpet.ocr_capture.ocr_rows", return_value=rows):
                return recognize_dialogue(None, image, args)

        # 1. Single-line inline dialogue (like Silver Palace) in default generic region (y ~ 0.84)
        single = [("莉兹·侦探：听诊器、反复浆洗过的白色亚麻罩衫……一名执照医师。", (0.25, 0.62, 0.74, 0.74))]
        self.assertEqual(
            run(single),
            Dialogue("莉兹·侦探", "听诊器、反复浆洗过的白色亚麻罩衫……一名执照医师。"),
        )

        # 2. Separate horizontal OCR boxes on the same row + bullet dot variant + half-width colon
        split_row = [
            ("莉兹•侦探:", (0.18, 0.35, 0.30, 0.55)),
            ("这本笔记本里夹着一张照片。", (0.31, 0.35, 0.82, 0.55)),
        ]
        self.assertEqual(
            run(split_row, capture_region=Region(0.20, 0.80, 0.80, 0.92)),
            Dialogue("莉兹•侦探", "这本笔记本里夹着一张照片。"),
        )

        # 3. Wrapped two-line inline dialogue
        wrapped = [
            ("莉兹·侦探：听诊器、反复浆洗过的白色亚麻罩衫……", (0.15, 0.20, 0.85, 0.45)),
            ("看来这位格林先生生前是一名执照医师。", (0.15, 0.55, 0.80, 0.80)),
        ]
        self.assertEqual(
            run(wrapped, capture_region=Region(0.20, 0.80, 0.80, 0.92)),
            Dialogue("莉兹·侦探", "听诊器、反复浆洗过的白色亚麻罩衫……\n看来这位格林先生生前是一名执照医师。"),
        )

        # 3b. Speaker name with hidden title/suffix using middle dot + question marks (e.g. 厄什栗·？？？)
        mystery_title = [
            ("厄什栗·？？？：直到……遇见您。成为您的助手，和您并肩而行的这几日，是我一生中最", (0.18, 0.54, 0.81, 0.65)),
            ("快乐的时光。", (0.30, 0.64, 0.40, 0.75)),
        ]
        self.assertEqual(
            run(mystery_title),
            Dialogue("厄什栗·???", "直到……遇见您。成为您的助手，和您并肩而行的这几日，是我一生中最\n快乐的时光。"),
        )
        self.assertTrue(layout.valid_speaker("？？？·侦探"))
        self.assertFalse(layout.valid_speaker("A·？？？"))

        # 4. Stray scene label above the inline subtitle should NOT hijack speaker
        with_scene_label = [
            ("一名医师", (0.45, 0.12, 0.58, 0.22)),
            ("莉兹·侦探：听诊器、反复浆洗过的白色亚麻罩衫……一名执照医师。", (0.25, 0.62, 0.74, 0.74)),
        ]
        self.assertEqual(
            run(with_scene_label),
            Dialogue("莉兹·侦探", "听诊器、反复浆洗过的白色亚麻罩衫……一名执照医师。"),
        )

        # 5. UI labels & narrative colons must be rejected
        for bad in (
            [("UID: 1002049041", (0.10, 0.40, 0.40, 0.60))],
            [("提示：点击收集线索", (0.25, 0.62, 0.60, 0.74))],
            [("任务：调查格林的笔记本", (0.25, 0.62, 0.60, 0.74))],
            [("他说：不要回头看后面。", (0.25, 0.62, 0.60, 0.74))],
        ):
            self.assertIsNone(run(bad, capture_region=Region(0.20, 0.80, 0.80, 0.92)), msg=bad)

        # 6. ZZZ profile keeps its strict two-row rule untouched
        self.assertIsNone(run(single, profile="zzz"))


if __name__ == "__main__":
    unittest.main()

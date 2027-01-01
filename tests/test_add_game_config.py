"""Tests for visual .exe game addition: profile inference and safe config.toml persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from galpet.config import GameProfile, load_config, save_game_profile, suggest_game_profile


class AddGameConfigTests(unittest.TestCase):
    def test_suggest_game_profile_handles_generic_shipping_chinese_and_collisions(self) -> None:
        # Standard English exe
        p1 = suggest_game_profile(r"D:\Games\Mahoyo\Mahoyo.exe")
        self.assertEqual(p1.id, "mahoyo")
        self.assertEqual(p1.title, "Mahoyo")
        self.assertEqual(p1.process, "Mahoyo.exe")
        self.assertEqual(p1.ocr_profile, "generic")

        # Generic exe name falls back to meaningful parent folder name
        p2 = suggest_game_profile(r"D:\Games\千恋万花\Game.exe")
        self.assertEqual(p2.title, "千恋万花")
        self.assertEqual(p2.process, "Game.exe")
        self.assertEqual(p2.id, "game")

        # Unreal Engine Binaries/Win64/*-Win64-Shipping.exe climbs past generic dirs
        p3 = suggest_game_profile(r"D:\Games\MyJRPG\Binaries\Win64\MyJRPG-Win64-Shipping.exe")
        self.assertEqual(p3.title, "MyJRPG")
        self.assertEqual(p3.process, "MyJRPG-Win64-Shipping.exe")

        # Pure Chinese exe produces valid ASCII ID with g_ prefix
        p4 = suggest_game_profile(r"D:\Games\恋爱绮谭.exe")
        self.assertTrue(p4.id.startswith("g_"))
        self.assertEqual(p4.title, "恋爱绮谭")
        self.assertEqual(p4.process, "恋爱绮谭.exe")

        # Reserved Windows name & duplicate ID collision
        p5 = suggest_game_profile(r"D:\Games\con.exe")
        self.assertEqual(p5.id, "g_con")
        p6 = suggest_game_profile(r"D:\Games\Mahoyo\Mahoyo.exe", existing_ids=["mahoyo", "mahoyo_2"])
        self.assertEqual(p6.id, "mahoyo_3")

        # ZZZ auto-detects zzz ocr_profile
        p7 = suggest_game_profile(r"E:\ZZZ\ZenlessZoneZero.exe")
        self.assertEqual(p7.ocr_profile, "zzz")

        # Non-exe rejected
        with self.assertRaises(ValueError):
            suggest_game_profile(r"D:\Games\readme.txt")

    def test_save_game_profile_preserves_comments_and_reloads_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                "# 保留的顶部注释\n"
                "[llm]\n"
                'provider = "openai"\n\n'
                "[games.zzz]\n"
                'title = "绝区零"\n'
                'process = "ZenlessZoneZero.exe"\n'
                'ocr_profile = "zzz"\n',
                encoding="utf-8",
            )
            profile = GameProfile(
                id="senren_banka",
                title='千恋*万花 "测试"',
                process="SenrenBanka.exe",
                ocr_profile="generic",
            )
            saved = save_game_profile(cfg_path, profile)
            self.assertEqual(saved.id, "senren_banka")

            text = cfg_path.read_text(encoding="utf-8")
            self.assertIn("# 保留的顶部注释", text)
            loaded = load_config(cfg_path)
            self.assertIn("zzz", loaded.games)
            self.assertIn("senren_banka", loaded.games)
            self.assertEqual(loaded.games["senren_banka"].title, '千恋*万花 "测试"')
            self.assertEqual(loaded.games["senren_banka"].process, "SenrenBanka.exe")

            # Duplicate ID must be rejected without corrupting config.toml
            with self.assertRaises(ValueError):
                save_game_profile(cfg_path, profile)

    def test_ue_bootstrapper_auto_resolves_to_shipping_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Silver Palace"
            stub = root / "SilverPalaceClient.exe"
            shipping = root / "SilverPalace" / "Binaries" / "Win64" / "SilverPalaceClient-Win64-Shipping.exe"
            shipping.parent.mkdir(parents=True, exist_ok=True)
            stub.write_bytes(b"stub")
            shipping.write_bytes(b"game")

            profile = suggest_game_profile(stub)
            self.assertEqual(profile.process, "SilverPalaceClient-Win64-Shipping.exe")
            self.assertEqual(profile.title, "SilverPalaceClient")
            self.assertEqual(profile.id, "silverpalaceclient")


if __name__ == "__main__":
    unittest.main()

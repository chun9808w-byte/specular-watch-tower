import tempfile
import unittest
from pathlib import Path

import config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = config.CONFIG_PATH
        config.CONFIG_PATH = Path(self.tmp.name) / "config.json"

    def tearDown(self):
        config.CONFIG_PATH = self.old
        self.tmp.cleanup()

    def test_partial_save_keeps_camera_and_other_settings(self):
        config.save_config(
            {
                "camera_name": "Demo",
                "camera_type": "rtsp",
                "camera_rtsp_url": "rtsp://test",
            }
        )
        config.save_config({"match_threshold": 0.5})
        self.assertEqual(config.load_config()["camera_name"], "Demo")
        self.assertEqual(config.load_config()["match_threshold"], 0.5)

    def test_invalid_settings_are_rejected(self):
        for updates in (
            {"ai_fps": 0},
            {"match_threshold": float("nan")},
            {"live_threshold": 0.2},
            {"min_face_size": 1},
            {"detection_width": 960.5},
            {"confirm_frames": 8},
            {"evidence_limit": -1},
            {"save_evidence": "yes"},
        ):
            with self.assertRaises(ValueError):
                config.save_config(updates)

    def test_corrupted_file_falls_back_to_defaults(self):
        config.CONFIG_PATH.write_text("{broken")
        self.assertEqual(config.load_config(), config.DEFAULTS)

    def test_numeric_strings_are_coerced(self):
        config.save_config({"ai_fps": "8", "min_face_size": "80"})
        self.assertEqual(config.load_config()["ai_fps"], 8.0)
        self.assertEqual(config.load_config()["min_face_size"], 80)

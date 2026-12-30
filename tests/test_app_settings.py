import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from aircursor.settings import Preferences


class PreferenceTests(unittest.TestCase):
    @patch("aircursor.settings.startup_enabled", return_value=False)
    def test_controls_round_trip_and_reset(self, startup):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            prefs = Preferences.load(path)
            for key in "l963fmadejb":
                self.assertTrue(prefs.handle_key(key))
            prefs.update(popup_large=True, popup_center=(-450, 220))
            self.assertFalse(prefs.handle_key("o"))
            self.assertEqual(Preferences.load(path), Preferences(
                primary_hand="LEFT", secondary_mode=2, sensitivity=2, smoothing=2,
                fast=True, hybrid=False, precision_assist=False, directional=True,
                auto_lighting=False, right_click=False, popup=False,
                popup_large=True, popup_center=(-450, 220)))
            prefs.reset()
            self.assertEqual(Preferences.load(path), Preferences())

    @patch("aircursor.settings.startup_enabled", return_value=False)
    def test_invalid_entries_do_not_discard_valid_preferences(self, startup):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text('{"smoothing": true, "secondary_mode": -1, "sensitivity": 3, '
                            '"primary_hand": "other", "popup_center": [1, false], '
                            '"fast": 1, "launch": true, "animate": false}', encoding="utf-8")
            self.assertEqual(Preferences.load(path), Preferences(animate=False))

    @patch("aircursor.settings.startup_enabled", return_value=False)
    def test_failed_write_keeps_previous_settings(self, startup):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            prefs = Preferences.load(path)
            prefs.handle_key("l")
            with patch.object(Path, "replace", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    prefs.handle_key("f")
            self.assertEqual(prefs, Preferences(primary_hand="LEFT"))
            self.assertEqual(prefs, Preferences.load(path))

    @patch("aircursor.settings.set_startup")
    def test_reset_disables_launch_at_sign_in(self, startup):
        prefs = Preferences(launch=True, camera=True)
        prefs.reset()
        startup.assert_called_once_with(False)
        self.assertEqual(prefs, Preferences())

    @patch("aircursor.settings.startup_enabled", return_value=False)
    def test_privacy_defaults_and_saved_general_options(self, startup):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            prefs = Preferences.load(path)
            self.assertFalse(prefs.camera)
            self.assertFalse(prefs.launch)
            self.assertFalse(prefs.high_contrast)
            for name in ("camera", "animate", "minimized", "tray", "high_contrast"):
                prefs.toggle(name, path)
            self.assertEqual(prefs, Preferences.load(path))
            path.write_text('{"camera": "true"}', encoding="utf-8")
            self.assertFalse(Preferences.load(path).camera)
            path.write_text('{', encoding="utf-8")
            self.assertEqual(Preferences.load(path), Preferences())

    @patch("aircursor.settings.set_startup")
    def test_sign_in_is_opt_in_and_failure_preserves_state(self, set_startup):
        prefs = Preferences()
        set_startup.assert_not_called()
        prefs.toggle("launch")
        set_startup.assert_called_once_with(True)
        set_startup.side_effect = PermissionError
        with self.assertRaises(PermissionError):
            prefs.toggle("launch")
        self.assertTrue(prefs.launch)

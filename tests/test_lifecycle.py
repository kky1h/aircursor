from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from aircursor import app as main


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        mocks = patch.multiple(main, **{name: MagicMock() for name in (
            "PointerOverlay", "DesktopWindow", "HandLandmarker",
            "draw_debug_view", "time", "open_camera",
        )})
        mocks.start()
        self.addCleanup(mocks.stop)
        self.window = main.DesktopWindow.return_value
        self.window.background.return_value = False
        self.overlay = main.PointerOverlay.return_value
        self.overlay.width, self.overlay.height = 1280, 720
        self.overlay.position = (640, 360)
        self.camera = MagicMock()
        self.frame = np.zeros((40, 60, 3), np.uint8)
        self.camera.read.return_value = (self.frame, 0.)
        self.camera.closed = True
        self.detector = main.HandLandmarker.create_from_options.return_value.__enter__.return_value
        self.detector.detect_for_video.return_value = SimpleNamespace(hand_landmarks=[])
        main.time.monotonic.return_value = 0.
        main.time.perf_counter.return_value = 0.

    def run_app(self, camera=None):
        main.main(preview_input=True, preferences=main.Preferences(), camera=camera)

    @patch("aircursor.settings.startup_enabled", return_value=False)
    def test_choices_survive_restart_without_starting_camera(self, startup):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            self.window.poll.side_effect = map(ord, "l86f1mejq")
            main.main(preview_input=True, preferences=main.Preferences.load(path))
            self.window.poll.side_effect = [ord("q")]
            prefs = main.Preferences.load(path)
            main.main(preview_input=True, preferences=prefs)
            call = main.draw_debug_view.call_args
            stick = call.args[3]
            self.assertTrue(stick.fast)
            self.assertFalse(stick.hybrid)
            self.assertEqual(stick.sensitivity, 2)
            self.assertEqual(call.kwargs["preferred_hand"], "LEFT")
            self.assertEqual(call.kwargs["secondary_mode"], main.SecondaryMode.BOTH)
            self.assertEqual(call.kwargs["smoothing"], 0)
            self.assertFalse(call.kwargs["auto_lighting"])
            self.assertFalse(prefs.right_click)
            self.overlay.start.assert_not_called()
            main.open_camera.assert_not_called()

    def test_hidden_camera_off_waits_for_events_without_starting_workers(self):
        self.window.background.return_value = True
        self.window.poll.return_value = ord("q")
        self.run_app()
        self.window.wait_for_input.assert_called_once()
        main.draw_debug_view.assert_not_called()
        main.open_camera.assert_not_called()
        main.HandLandmarker.create_from_options.assert_not_called()
        self.overlay.start.assert_not_called()

    def test_tracking_and_camera_failures_leave_dashboard_open(self):
        for failure in ("disconnect", "model", "inference"):
            with self.subTest(failure=failure), self.assertLogs(level="WARNING"):
                self.camera.read.return_value = None if failure == "disconnect" else (self.frame, 0.)
                self.window.poll.side_effect = [255, ord("q")]
                main.HandLandmarker.create_from_options.side_effect = (
                    RuntimeError("missing model") if failure == "model" else None)
                self.detector.detect_for_video.side_effect = (
                    RuntimeError("lost tracker") if failure == "inference" else None)
                self.run_app(self.camera)
                self.camera.release.assert_called_with(timeout=0)
                self.overlay.hide_pointer.assert_called()
                status = main.draw_debug_view.call_args.args[4]
                self.assertEqual(status, "CAMERA UNAVAILABLE" if failure == "disconnect" else "TRACKING ERROR")

    def test_no_hands_reduces_inference_until_a_hand_returns(self):
        self.window.background.return_value = True
        self.window.poll.side_effect = [255]*5 + [ord("q")]
        samples = iter((0., 1.51, 1.52, 1.54, 1.61, 1.62))
        def read(timeout):
            now = next(samples)
            main.time.monotonic.return_value = now
            return self.frame, now
        self.camera.read.side_effect = read
        empty = SimpleNamespace(hand_landmarks=[])
        detected = SimpleNamespace(hand_landmarks=[[1]], hand_world_landmarks=[], handedness=[])
        self.detector.detect_for_video.side_effect = [empty, empty, detected, empty]
        with patch.object(main, "classify_hand_pose", return_value=({}, 0)), \
             patch.object(main, "palm_faces_camera", return_value=False), \
             patch.object(main, "peace_pose", return_value=False):
            self.run_app(self.camera)
        self.assertEqual(self.detector.detect_for_video.call_count, 4)
        main.draw_debug_view.assert_not_called()

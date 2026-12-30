from threading import Event
import unittest
from unittest.mock import Mock, patch

from aircursor.tracking.camera_stream import CameraStart, LatestCamera, open_camera


class CameraStreamTests(unittest.TestCase):
    def test_camera_driver_exception_releases_device_and_discards_frame(self):
        capture = Mock()
        capture.read.side_effect = OSError("device disconnected")
        with self.assertLogs(level="ERROR"):
            stream = LatestCamera(capture, first_frame=42)
            stream.worker.join(1)
        self.assertTrue(stream.stopped)
        self.assertIsNone(stream.read(0))
        capture.release.assert_called_once()

    def test_cancel_during_open_releases_device_without_reading_or_retrying(self):
        started, resume = Event(), Event()
        capture = Mock()
        def slow_open(*args):
            started.set()
            resume.wait(2)
            return capture
        with patch("aircursor.tracking.camera_stream.cv2.VideoCapture", side_effect=slow_open) as factory:
            worker = CameraStart(open_camera, (1, 700))
            worker.start()
            try:
                self.assertTrue(started.wait(1))
                self.assertTrue(worker.is_alive())
                worker.cancelled.set()
            finally:
                resume.set()
                worker.join(1)
            self.assertIsNone(worker.result)
            factory.assert_called_once_with(1, 700)
            capture.read.assert_not_called()
            capture.release.assert_called_once()

    def test_preferred_backend_falls_back_and_keeps_first_frame(self):
        failed, working = Mock(), Mock()
        failed.isOpened.return_value = False
        working.get.return_value = 1400
        working.read.side_effect = [(True, 42), (False, None)]
        with patch("aircursor.tracking.camera_stream.cv2.VideoCapture", side_effect=[failed, working]) as factory:
            stream = open_camera((1, 700))
            try:
                self.assertEqual(factory.call_args_list[0].args, (1, 700))
                self.assertEqual(stream.config, (0, 1400))
                self.assertEqual(stream.read(0)[0], 42)
            finally:
                stream.release()
            failed.release.assert_called_once()
            working.release.assert_called_once()

    def test_off_discards_in_flight_frame_and_releases_device(self):
        reading, resume = Event(), Event()
        capture = Mock()

        def slow_read():
            reading.set()
            resume.wait(2)
            return True, 42

        capture.read.side_effect = slow_read
        stream = LatestCamera(capture)
        try:
            self.assertTrue(reading.wait(1))
            stream.release(timeout=0)
            self.assertFalse(stream.closed)
            self.assertIsNone(stream.read(.01))
        finally:
            resume.set()
            stream.worker.join(1)
        self.assertTrue(stream.closed)
        self.assertIsNone(stream.read(.01))
        capture.read.assert_called_once()
        capture.release.assert_called_once()

    def test_slow_consumer_gets_latest_frame_once(self):
        capture = Mock()
        capture.read.side_effect = [(True, i) for i in range(100)] + [(False, None)]
        stream = LatestCamera(capture)
        stream.worker.join(1)
        self.assertEqual(stream.read(.1)[0], 99)
        self.assertIsNone(stream.read(.1))
        stream.release()
        capture.release.assert_called_once()

    def test_blocked_camera_read_times_out_and_recovers(self):
        resume = Event()
        capture = Mock()
        capture.read.side_effect = lambda: (resume.wait(1), 42)
        stream = LatestCamera(capture)
        try:
            self.assertIsNone(stream.read(.01))
            self.assertFalse(stream.stopped)
            resume.set()
            self.assertEqual(stream.read(.5)[0], 42)
        finally:
            resume.set()
            stream.release()
        capture.release.assert_called_once()

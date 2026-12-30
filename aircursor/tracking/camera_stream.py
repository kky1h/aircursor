"""Keep only the most recent webcam frame while inference or rendering is busy."""
from threading import Condition, Event, Thread
from time import monotonic
import logging

import cv2


class CameraStart(Thread):
    """Open the camera in the background. Read the result after the thread exits."""
    def __init__(self, opener, preferred):
        super().__init__(name="Webcam startup", daemon=True)
        self.opener = opener
        self.preferred = preferred
        self.cancelled = Event()
        self.result = None

    def run(self):
        try:
            self.result = self.opener(self.preferred, self.cancelled)
        except Exception:
            logging.exception("Camera startup failed")
        if self.cancelled.is_set() and self.result is not None:
            self.result.release(timeout=None)
            self.result = None


class LatestCamera:
    def __init__(self, capture, first_frame=None, config=None):
        self.capture = capture
        self.config = config
        self.condition = Condition()
        self.stopped = False
        self.latest = (first_frame, monotonic()) if first_frame is not None else None
        self.worker = Thread(target=self._capture, name="Webcam", daemon=True)
        self.worker.start()

    def _capture(self):
        try:
            while not self.stopped:
                ok, frame = self.capture.read()
                stamp = monotonic()
                with self.condition:
                    if self.stopped or not ok or frame is None:
                        return
                    self.latest = (frame, stamp)
                    self.condition.notify()
        except Exception:
            logging.exception("Camera read failed")
            with self.condition:
                self.latest = None
        finally:
            with self.condition:
                self.stopped = True
                self.condition.notify_all()
            try:
                self.capture.release()
            except Exception:
                logging.exception("Camera driver could not release the device")

    def read(self, timeout):
        with self.condition:
            self.condition.wait_for(lambda: self.latest is not None or self.stopped, timeout)
            result, self.latest = self.latest, None
            return result

    @property
    def closed(self):
        return not self.worker.is_alive()

    def release(self, timeout=1):
        with self.condition:
            self.stopped = True
            self.latest = None
            self.condition.notify_all()
        self.worker.join(timeout=timeout)


def open_camera(preferred=None, cancelled=None):
    """Try the last working camera first, then fall back to other devices and drivers."""

    camera_options = [
        (0, None),
        (0, cv2.CAP_MSMF),
        (0, cv2.CAP_DSHOW),
        (1, None),
        (1, cv2.CAP_MSMF),
        (1, cv2.CAP_DSHOW),
    ]

    if preferred:
        camera_options = [preferred] + [option for option in camera_options if option != preferred]
    for index, backend in camera_options:
        if cancelled and cancelled.is_set():
            return None
        capture = None
        try:
            capture = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
            if not capture.isOpened() or (cancelled and cancelled.is_set()):
                continue
            success, frame = capture.read()
            if success and frame is not None and not (cancelled and cancelled.is_set()):
                actual = int(capture.get(cv2.CAP_PROP_BACKEND))
                stream = LatestCamera(capture, frame, (index, actual if actual > 0 else backend))
                capture = None  # The stream now owns the handle.
                return stream
        except cv2.error as error:
            print(f"Camera {index} failed: {error}")
        finally:
            if capture is not None:
                capture.release()

    return None

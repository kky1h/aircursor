"""Deliver the latest rendered position to Windows without queuing old frames."""
import threading
import time
import logging

from aircursor.tracking.fist import TouchEvent


class MotionOutput:
    def __init__(self, overlay, drag, touch, shell):
        self.overlay, self.drag, self.touch, self.shell = overlay, drag, touch, shell
        self.lock = threading.Lock()
        self.follow = self.contact = self.failed = False
        self.last_pixel = None
        self.last_send = self.last_sample = 0.0
        self.stopping = threading.Event()
        self.worker = threading.Thread(target=self._run, name="Pointer output", daemon=True)

    def start(self):
        self.worker.start()

    def _run(self):
        ready = self.overlay.frame_ready
        while not self.stopping.is_set():
            signaled = ready.wait(0.05 if self.contact else None)
            ready.clear()
            with self.lock:
                if self.stopping.is_set():
                    return
                now = time.monotonic()
                if self.contact and now - self.last_sample > 0.25:
                    self._cancel()
                    self.failed = True
                elif signaled:
                    try:
                        self._frame(now)
                    except (OSError, RuntimeError):
                        logging.exception("Pointer output interrupted")
                        self._cancel()
                        self.failed = True

    def _frame(self, now):
        position = self.overlay.output_position()
        if position is None:
            return
        if self.contact:
            # Keep a stationary touch alive without sending 120 identical frames.
            if self.last_pixel != self.pixel(position) or now - self.last_send >= .04:
                self._send(TouchEvent("TOUCH MOVE", position), now)
        elif self.follow and now - self.last_sample <= .25:
            self.shell.follow(position)

    @staticmethod
    def pixel(position):
        return tuple(map(round, position))

    def _send(self, event, now):
        if not self.drag.dispatch(event, self.touch):
            self._cancel()
            self.failed = True
            return
        self.last_send = now
        self.last_pixel = self.pixel(event.position)
        self.contact = event.kind in ("TOUCH DOWN", "TOUCH MOVE")

    def submit(self, event, target, follow, *, continuous=False, **animation):
        # Finish each frame before releasing a touch or starting the next one.
        with self.lock:
            now = self.last_sample = time.monotonic()
            self.follow = bool(follow and self.shell)
            if event and not self.failed:
                if event.kind == "TOUCH DOWN":
                    self._send(event, now)
                    # Arm the stale-contact watchdog even if rendering stops.
                    self.overlay.frame_ready.set()
                    # The secondary fist presses where the cursor is while the primary palm steers.
                    if not continuous:
                        animation["reset"] = True
                elif event.kind == "TOUCH UP" and self.contact:
                    # Finish the final fraction of travel before lifting.
                    if self.last_pixel != self.pixel(event.position):
                        self._send(TouchEvent("TOUCH MOVE", event.position), now)
                    if self.contact:
                        self._send(event, now)
                        if self.follow and not self.failed:
                            self.shell.follow(event.position, after_touch=True)
                elif event.kind == "TOUCH CANCEL":
                    self._cancel()
            ok = not self.failed
            self.failed = False
            self.overlay.update(target, publish=self.contact or self.follow, **animation)
            return ok

    def _cancel(self):
        self.contact = self.follow = False
        try:
            self.drag.cancel()
        finally:
            self.touch.close()

    def cancel(self):
        with self.lock:
            self._cancel()

    def close(self):
        self.stopping.set()
        self.overlay.frame_ready.set()
        if self.worker.ident is not None:
            self.worker.join()
        self.cancel()

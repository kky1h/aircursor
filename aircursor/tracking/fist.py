"""The primary hand steers one touch, with optional secondary fist presses."""
import math
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from aircursor.tracking.joystick import Joystick


class SecondaryMode(IntEnum):
    OFF = 0
    BOTH = 1
    ONLY = 2


@dataclass(frozen=True)
class TouchEvent:
    kind: str
    position: tuple[float, float]


def peace_pose(fingers):
    return (fingers["INDEX"]["openness"] >= 65 and fingers["MIDDLE"]["openness"] >= 65
            and fingers["RING"]["openness"] <= 40 and fingers["PINKY"]["openness"] <= 45)


def point_pose(fingers, holding=False):
    if not fingers or "THUMB" not in fingers:
        return False
    return (fingers["INDEX"]["openness"] >= (60 if holding else 72)
            and fingers["THUMB"]["openness"] <= (90 if holding else 80)
            and all(fingers[n]["openness"] <= (55 if holding else 42)
                    for n in ("MIDDLE", "RING", "PINKY")))


class PointHold:
    """One right click per continuous point, timed from camera samples."""
    DURATION = 1.2

    def __init__(self):
        self.clear()

    def clear(self):
        self.side = self.started = self.last = self.position = None
        self.progress = 0.
        self.fired = False

    def update(self, now, hands, primary, mode, cursor):
        if self.side:
            if self.fired:
                if point_pose(hands.get(self.side), True):
                    self.last = now
                elif now - self.last > .15:
                    self.clear()
                return None
            if now - self.last > .25 or not point_pose(hands.get(self.side), True):
                self.clear()
        if not self.side:
            other = "LEFT" if primary == "RIGHT" else "RIGHT"
            allowed = ((primary,), (primary, other), (other,))[mode]
            self.side = next((s for s in allowed if point_pose(hands.get(s))), None)
            if not self.side:
                return None
            self.started = now
        self.last = now
        elapsed = now - self.started
        # Ignore brief intermediate poses while closing a fist.
        if elapsed < .12:
            return None
        if self.position is None:
            self.position = tuple(cursor)
        self.progress = min(1., elapsed / self.DURATION)
        if elapsed >= self.DURATION:
            self.fired = True
            return TouchEvent("RIGHT CLICK", self.position)


def fist_pose(fingers):
    """Require a deep curl to press, then tolerate some landmark noise."""
    digits = [fingers[name] for name in ("INDEX", "MIDDLE", "RING", "PINKY")]
    openness = sorted(d["openness"] for d in digits)
    curled = sum(d["pip_angle"] < 130 for d in digits)
    closed = openness[2] <= 25 and openness[3] <= 52 and curled >= 3
    held = openness[2] <= 46 and openness[3] <= 75 and curled >= 2
    return closed, held


class SecondaryPress:
    """The secondary fist presses where the primary hand is aiming."""
    def __init__(self):
        self.contact = self.blocked = False
        self.confirm = self.opening = self.missing = self.last = None

    def cancel(self, cursor):
        event = TouchEvent("TOUCH CANCEL", tuple(cursor)) if self.contact else None
        self.blocked = self.blocked or self.contact
        self.contact = False
        self.confirm = self.opening = self.missing = self.last = None
        return event

    def update(self, now, fingers, cursor, busy=False):
        if self.last is not None and now - self.last > .25:
            return self.cancel(cursor)
        self.last = now
        if fingers is None:
            self.confirm = self.opening = None
            if not self.contact:
                return None
            if self.missing is None:
                self.missing = now
            if now - self.missing >= FistTouch.LOSS_GRACE:
                return self.cancel(cursor)
            return None
        if self.missing is not None and now - self.missing >= FistTouch.LOSS_GRACE:
            return self.cancel(cursor)
        self.missing = None
        closed, held = fist_pose(fingers)
        if self.contact:
            if held:
                self.opening = None
            else:
                if self.opening is None:
                    self.opening = now
                opened = all(fingers[name]["openness"] >= 65 for name in ("INDEX", "MIDDLE"))
                if not opened and now - self.opening < .075:
                    return None
                self.contact = False
                self.opening = None
                return TouchEvent("TOUCH UP", tuple(cursor))
            return None
        # A fist held through another hand's press must not create a second tap.
        if not held:
            self.blocked = False
        elif busy and closed:
            self.blocked = True
        if busy or self.blocked or not closed:
            self.confirm = None
        elif self.confirm is None:
            self.confirm = now
        elif now - self.confirm >= .025:
            self.confirm = None
            self.contact = True
            return TouchEvent("TOUCH DOWN", tuple(cursor))
        return None


class FistTouch:
    CLOSE_WINDOW = 0.55
    LOSS_GRACE = 0.12
    DRAG_THRESHOLD = 0.009
    CURL_WINDOW = .16
    EARLY_LOCK = .22

    def __init__(self, width, height, controller=None):
        self.controller = controller
        self.motion = Joystick(width, height, hybrid=True)
        self.open_samples = deque()
        self.position = (0, 0)
        self.clear()

    def clear(self):
        self.open_samples.clear()
        self.curl_start = None
        self.paused = False
        self.stopped = False
        self.armed = self.contact = self.dragging = False
        self.closing = self.confirm = self.opening = self.missing = None
        self.gain = 1.0
        self.last = None

    @property
    def status(self):
        if self.paused:
            return "STOPPED" if self.stopped else "PEACE"
        if self.contact:
            if self.missing is not None:
                return "TOUCH PAUSED"
            return "DRAGGING" if self.dragging else "PRESSED"
        if self.closing is not None:
            return "CLOSING"
        return None

    def arm_after_stop(self, cursor, gain):
        """Allow a press after a flick without requiring another open palm."""
        self.open_samples.clear()
        self.position = tuple(cursor)
        self.gain = gain
        self.stopped = self.armed = True

    def finish(self, cancel=False):
        event = None
        if self.contact:
            event = TouchEvent("TOUCH CANCEL" if cancel else "TOUCH UP", self.position)
        self.clear()
        return event

    @staticmethod
    def finger_shape(fingers):
        return tuple((fingers[name]["pip_angle"], fingers[name]["openness"])
                     for name in ("INDEX", "MIDDLE", "RING", "PINKY"))

    @staticmethod
    def curling(before, current, angle=12, openness=16):
        return sum(a - b >= angle or x - y >= openness
                   for (a, x), (b, y) in zip(before, current)) >= 2

    def early_lock(self, now, fingers, cursor):
        # Lock early because a closing fist can still look like an open palm.
        shape = self.finger_shape(fingers)
        if self.curl_start is not None:
            if (now - self.closing < self.EARLY_LOCK and
                    self.curling(self.curl_start, shape, 6, 8)):
                return True
            self.curl_start = None
            self.open_samples.clear()
        while self.open_samples and now - self.open_samples[0][0] > self.CURL_WINDOW:
            self.open_samples.popleft()
        if self.armed and not self.paused and self.closing is None:
            for _, previous in self.open_samples:
                if self.curling(previous, shape):
                    self.curl_start = previous
                    self.closing = now
                    self.position = tuple(cursor)
                    return True
        self.open_samples.append((now, shape))
        return False

    def update(self, now, palm, fingers, aiming, ready, cursor, gain, *, palm_span=None, dt=None):
        if dt is None:
            dt = now - self.last if self.last is not None else 0
        if self.last is not None and now - self.last > 0.25:
            return self.finish(cancel=True)
        self.last = now
        if palm is None or fingers is None:
            if not self.contact:
                if self.stopped or self.paused or self.closing is not None:
                    if self.missing is None:
                        self.missing = now
                    if now - self.missing < self.LOSS_GRACE:
                        self.confirm = None
                        return None
                return self.finish()
            if self.missing is None:
                self.missing = now
            if now - self.missing >= self.LOSS_GRACE:
                return self.finish(cancel=True)
            return TouchEvent("TOUCH MOVE", self.position)

        if not self.contact and self.missing is not None:
            if now - self.missing >= self.LOSS_GRACE:
                self.clear()
            self.missing = None

        if peace_pose(fingers):
            self.stopped = False
            self.curl_start = None
            self.open_samples.clear()
            if self.contact:
                self.contact = self.dragging = False
                self.opening = self.missing = None
                self.paused = True
                self.confirm = self.closing = None
                return TouchEvent("TOUCH UP", self.position)
            if not self.armed:
                self.gain = Joystick.distance_gain(palm_span) if palm_span else gain
                self.armed = True
            if not self.paused and self.closing is None:
                self.position = tuple(cursor)
            self.paused = True
            self.closing = self.confirm = None
            return None

        closed, held = fist_pose(fingers)
        if self.stopped:
            # After a flick, keep the cursor locked until a fist or fresh movement.
            self.paused = not aiming
            return self.confirm_press(now, palm, fingers, closed and not aiming)
        if self.contact:
            if self.missing is not None and now - self.missing >= self.LOSS_GRACE:
                return self.finish(cancel=True)
            if aiming:
                return self.finish()
            if self.missing is not None:
                self.missing = None
                if (self.dragging and (not self.motion.hybrid or self.motion.blend >= .5) and
                        math.dist(self.motion.last_palm, palm) * self.gain < .025):
                    # Resume a drag without replaying motion from missing frames.
                    self.motion.motion_history.clear()
                    dt = 0
                else:
                    self.reanchor(palm)
            # One mistracked finger should not end a drag.
            if self.dragging and not held:
                held = sum(fingers[n]["openness"] <= 40 and fingers[n]["pip_angle"] < 135
                           for n in ("INDEX", "MIDDLE", "RING", "PINKY")) >= 3
            if not held:
                # Freeze during opening so a tap cannot turn into a swipe.
                if self.opening is None:
                    self.opening = now
                if now - self.opening >= 0.075:
                    return self.finish()
                if not self.dragging:
                    self.reanchor(palm)
            elif (not self.dragging and now - self.pressed_at <= .10
                  and math.dist(palm, self.anchor) * self.gain < .025
                  and self.curling(self.press_shape, self.finger_shape(fingers), 7, 10)):
                # Ignore the small shift as the fist tightens.
                self.press_shape = self.finger_shape(fingers)
                self.opening = None
                self.reanchor(palm)
            elif self.opening is not None:
                self.opening = None
                if self.dragging:
                    self.move(palm, dt)
                else:
                    self.reanchor(palm)
            else:
                self.move(palm, dt)
            return TouchEvent("TOUCH MOVE", self.position)

        if aiming:
            if self.early_lock(now, fingers, cursor):
                return None
            self.paused = False
            self.closing = self.confirm = None
            self.armed = ready
            self.gain = gain
            return None
        if not self.armed:
            return None
        if self.curl_start is not None:
            # Keep the cursor where the fingers began to curl.
            self.curl_start = None
            self.closing = now
        self.open_samples.clear()
        if self.closing is None:
            # A single bent or occluded finger should not interrupt hover.
            if sum(fingers[n]["openness"] <= 55 for n in ("INDEX", "MIDDLE", "RING", "PINKY")) < 2:
                return None
            self.closing = now
            if not self.paused:
                self.position = tuple(cursor)
            self.paused = False
        if now - self.closing > self.CLOSE_WINDOW:
            return self.finish()
        return self.confirm_press(now, palm, fingers, closed)

    def confirm_press(self, now, palm, fingers, closed):
        if not closed:
            self.confirm = None
        elif self.confirm is None:
            self.confirm = now
        elif now - self.confirm >= 0.025:
            self.stopped = self.paused = False
            self.contact = True
            self.pressed_at = now
            self.press_shape = self.finger_shape(fingers)
            self.reanchor(palm)
            return TouchEvent("TOUCH DOWN", self.position)
        return None

    def reanchor(self, palm):
        self.anchor = palm
        hand = self.controller.hand if self.controller else None
        self.motion.start_at(self.position, palm, hand, self.gain)

    def move(self, palm, dt):
        if self.controller:
            self.motion.hybrid = self.controller.hybrid
            self.motion.directional = self.controller.directional
            self.motion.precision_assist = self.controller.precision_assist
            self.motion.sensitivity = self.controller.sensitivity
            self.motion.fast = self.controller.fast
        # Track small steps before the drag starts so the cursor stays with the hand.
        self.motion.update(palm, self.motion.hand, dt)
        if not self.dragging and math.dist(palm, self.anchor) * self.gain <= self.DRAG_THRESHOLD:
            return
        self.dragging = True
        self.position = tuple(self.motion.position)

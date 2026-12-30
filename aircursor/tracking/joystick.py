"""Convert palm movement into pointer position and speed."""

import math
from collections import deque
from statistics import median


def smoothstep(low, high, value):
    t = max(0.0, min(1.0, (value - low) / (high - low)))
    return t * t * (3 - 2 * t)


class Joystick:
    REFERENCE_SPAN = 150 / 640  # fraction of camera width, independent of resolution
    MIN_GAIN = 0.5
    MAX_GAIN = 3.0
    TRAVEL = 0.22
    DEAD_ZONE = 0.05 * TRAVEL
    START_ZONE = 0.025  # absorb residual motion while the pose finishes forming
    # distance_gain maps the measured palm span to REFERENCE_SPAN at activation.
    FULL_SPEED_DISTANCE = 0.80 * REFERENCE_SPAN
    MAX_SPEED = 800.0  # screen pixels per second
    FAST_MAX_SPEED = 1425.0
    EDGE_APPROACH_TIME = .15
    EDGE_SLOWDOWN = .25
    SMOOTHING_SECONDS = 0.06
    ACTIVATION_DELAY = 0.25  # let the palm settle in classic mode
    TRACKING_GRACE = 0.15  # seconds since the last visible palm
    MAX_RETURN_DISTANCE = 0.12  # normalized camera coordinates
    BRAKE_WINDOW = 0.08
    BRAKE_MIN_TRAVEL = 0.033
    BRAKE_SPEED = 0.70  # normalized camera distance per second
    BRAKE_MIN_SPEED = 475.0  # independent of the selected speed
    BRAKE_HOLD = 0.32
    BRAKE_SETTLE = 0.12
    BRAKE_MAX_HOLD = 0.55

    # Follow the palm directly until 88% travel. A held push keeps moving past 93%.
    PRECISION_RADIUS = .88 * FULL_SPEED_DISTANCE
    NAVIGATION_RADIUS = .98 * FULL_SPEED_DISTANCE
    RETURN_RADIUS = .45 * FULL_SPEED_DISTANCE
    # As the palm speeds up, the origin follows it less and then stays put.
    FOLLOW_FADE_SPEED = .175
    FOLLOW_STOP_SPEED = .40
    PALM_NOISE = 0.0016
    PRECISION_GAIN = 770.0  # pixels per unit of distance-corrected palm motion
    PRECISION_FILTER = 0.030
    HYBRID_SETTLE = 0.060
    HYBRID_SETTLE_LIMIT = 0.180
    SENSITIVITIES = (.75, 1.0, 1.25)

    def __init__(self, width, height, *, hybrid=False, directional=False):
        self.width, self.height = width, height
        self.position = [(width - 1) / 2, (height - 1) / 2]
        self.hybrid = hybrid
        self.directional = directional
        self.precision_assist = True
        self.sensitivity = 1
        self.fast = False
        self.hand = None
        self.motion_history = deque()
        self.spans = []
        self.release()

    def toggle_mode(self):
        self.hybrid = not self.hybrid
        self.release()

    @property
    def paused(self):
        return self.missing_time > 0

    @property
    def at_limit(self):
        # Tolerate the final fraction of filtered travel at the outer rim.
        return (math.hypot(*self.displacement) >= .98 * self.FULL_SPEED_DISTANCE
                and math.hypot(*self.velocity) > 0)

    @property
    def travel_color(self):
        if self.paused or self.brake_remaining or not any(self.velocity):
            return 0.0
        if self.hybrid:
            return self.blend
        return smoothstep(self.START_ZONE, .145, math.hypot(*self.displacement))

    @property
    def sensitivity_scale(self):
        return self.SENSITIVITIES[self.sensitivity]

    def speed_limit(self, radius):
        # Keep direct palm travel and small joystick corrections identical.
        if not self.fast:
            return self.MAX_SPEED
        boost = smoothstep(self.PRECISION_RADIUS, self.FULL_SPEED_DISTANCE, radius)
        return self.MAX_SPEED + (self.FAST_MAX_SPEED - self.MAX_SPEED) * boost

    def release(self):
        self.stable_time = 0.0
        self.stable_anchor = None
        self.pad_anchor = None
        self.returning = False
        self.reached_limit = False
        self.quiet_time = 0.0
        self.blend = 0.0
        self.response = 0.0
        self.slowdown = 0.0
        self.origin = None
        self.filtered = None
        self.displacement = (0.0, 0.0)
        self.velocity = (0.0, 0.0)
        self.settling_elapsed = None
        self.brake_remaining = 0.0
        self.brake_elapsed = 0.0
        self.motion_time = 0.0
        self.motion_history.clear()
        self.missing_time = 0.0
        self.last_palm = None
        self.spans.clear()
        self.started = False
        self.gain = 1.0

    def reset(self):
        self.position = [(self.width - 1) / 2, (self.height - 1) / 2]
        self.release()

    @classmethod
    def distance_gain(cls, span):
        return min(cls.MAX_GAIN, max(cls.MIN_GAIN, cls.REFERENCE_SPAN / span))

    def start_at(self, position, palm, hand, gain):
        """Start from an already calibrated hand without carrying over momentum."""
        self.release()
        self.position[:] = position
        self.hand, self.gain = hand, gain
        self.origin = self.filtered = self.pad_anchor = self.last_palm = palm
        self.motion_history.append((0.0, palm))

    def can_resume(self, hand, palm, dt):
        """Resume after a brief gap if the same hand returns near its last position."""
        return (self.paused and hand == self.hand and palm is not None
                and self.missing_time + dt <= self.TRACKING_GRACE
                and math.dist(palm, self.last_palm) * self.gain <= self.MAX_RETURN_DISTANCE)

    def _reverse_flick(self, palm):
        # Measure from the turn so the outward stroke cannot cancel a short flick.
        speed = math.hypot(*self.velocity)
        if speed < self.BRAKE_MIN_SPEED or (self.hybrid and self.blend < .5):
            return False
        vx, vy = self.velocity
        for timestamp, sample in reversed(self.motion_history):
            elapsed = self.motion_time - timestamp
            if elapsed <= 0:
                continue
            dx = (palm[0] - sample[0]) * self.gain
            dy = (palm[1] - sample[1]) * self.gain
            backward = -(dx * vx + dy * vy) / speed
            if (backward >= max(self.BRAKE_MIN_TRAVEL, self.BRAKE_SPEED * elapsed)
                    and backward >= 0.8 * math.hypot(dx, dy)):
                return True
        return False

    def update(self, palm, hand, dt, *, palm_span=None, missing=False):
        if hand != self.hand:
            self.release()
            self.hand = hand
        # Keep the origin through brief tracking gaps.
        if palm is None and missing and self.last_palm is not None:
            self.missing_time += max(0, dt)
            if self.missing_time <= self.TRACKING_GRACE:
                self.motion_history.clear()
                self.velocity = self.displacement = (0.0, 0.0)
                return
        if palm is None:
            self.release()
            return
        if self.paused:
            if not self.can_resume(hand, palm, dt):
                self.release()
            elif self.hybrid and self.origin is not None and self.blend == 0:
                # Recenter so a tracking gap can't start continuous movement.
                self.origin = palm
                self.returning = False
                self.reached_limit = False
            # Skip the time when the hand was out of view.
            dt = 0.0
            self.missing_time = 0.0
            self.filtered = palm
            self.pad_anchor = palm
            if self.origin is not None:
                self.last_palm = palm
                self.motion_history.append((self.motion_time, palm))
                return
        self.last_palm = palm

        # Limit how far the cursor can jump after a stall.
        dt = max(0.0, min(dt, 0.1))
        if self.origin is None:
            # Set gain once so wrist rotation cannot change sensitivity mid-gesture.
            if palm_span is not None and math.isfinite(palm_span) and palm_span > 0:
                self.spans.append(palm_span)
                self.gain = self.distance_gain(median(self.spans))
            if self.settling_elapsed is None:
                self.settling_elapsed = 0.0
            else:
                self.settling_elapsed += dt
            # Follow the palm until it opens so the cursor starts still.
            self.filtered = palm
            if self.stable_anchor is None or math.dist(palm, self.stable_anchor) * self.gain > 0.009:
                self.stable_anchor = palm
                self.stable_time = 0.0
            else:
                self.stable_time += dt
            ready = self.hybrid and (self.stable_time >= self.HYBRID_SETTLE or
                                     self.settling_elapsed >= self.HYBRID_SETTLE_LIMIT)
            if ready or self.settling_elapsed >= self.ACTIVATION_DELAY:
                self.origin = palm
                self.pad_anchor = palm
                self.settling_elapsed = None
                self.motion_history.append((self.motion_time, palm))
            return

        if self.brake_remaining > 0:
            self.brake_elapsed += dt
            # Recenter during the rebound so the cursor stays still after a stop.
            remaining = self.brake_remaining - dt
            if math.dist(palm, self.filtered) * self.gain > max(0.004, 0.14 * dt):
                remaining = max(remaining, self.BRAKE_SETTLE)
            self.brake_remaining = max(0, min(remaining, self.BRAKE_MAX_HOLD - self.brake_elapsed))
            self.origin = self.filtered = palm
            self.pad_anchor = palm
            self.motion_history.clear()
            self.motion_history.append((self.motion_time, palm))
            return

        # Check several frames so a single bad reading cannot trigger a stop.
        self.motion_time += dt
        self.motion_history.append((self.motion_time, palm))
        while (len(self.motion_history) > 2 and
               self.motion_history[1][0] <= self.motion_time - self.BRAKE_WINDOW + 1e-9):
            self.motion_history.popleft()
        sample_time, sample = self.motion_history[0]
        elapsed = self.motion_time - sample_time
        movement = tuple((a - b) * self.gain for a, b in zip(palm, sample))
        travel = math.hypot(*movement)
        if self._reverse_flick(palm):
            self.velocity = self.displacement = (0.0, 0.0)
            self.origin = self.filtered = palm
            self.pad_anchor = palm
            self.returning = False
            self.reached_limit = False
            self.started = False
            self.quiet_time = self.brake_elapsed = 0.0
            self.blend = self.response = 0.0
            self.slowdown = 0.0
            self.brake_remaining = self.BRAKE_HOLD
            self.motion_history.clear()
            return

        hand_speed = travel / elapsed if elapsed > 0 else 0
        tau = self.SMOOTHING_SECONDS
        extent = math.dist(palm, self.origin) * self.gain
        previous_radius = math.hypot(*self.displacement)
        # Reduce filter lag when the hand moves back toward the origin.
        inward = max(0.0, previous_radius - extent)
        self.slowdown = (smoothstep(.003, .022, inward)
                         * smoothstep(.06, .14, previous_radius))
        if self.hybrid:
            weight = smoothstep(self.PRECISION_RADIUS, self.NAVIGATION_RADIUS, extent)
            navigation_tau = 0.065 - 0.04 * smoothstep(0.06, 0.55, hand_speed)
            fine_tau = self.PRECISION_FILTER
            if self.precision_assist:
                # Jitter travels a long path but ends close to where it started.
                path = 0.0
                last = sample
                for _, point in self.motion_history:
                    path += math.dist(point, last) * self.gain
                    last = point
                jitter = smoothstep(.002, .012, path - travel)
                fine_tau += .044 * jitter * (1 - smoothstep(.02, .14, hand_speed))
            tau = fine_tau + weight * (navigation_tau - fine_tau)
        tau *= 1 - .65 * self.slowdown
        alpha = 1 - math.exp(-dt / tau)
        # Smooth alternating steps while letting steady movement through.
        sample = palm
        if len(self.motion_history) >= 2:
            previous = self.motion_history[-2][1]
            before = self.motion_history[-3][1] if len(self.motion_history) >= 3 else previous
            sample = tuple(
                (p + last) / 2 if abs(p - last) * self.gain <= .0061
                and (p - last) * (last - older) <= 0 else p
                for p, last, older in zip(palm, previous, before)
            )
        self.filtered = tuple(
            old + alpha * (new - old)
            for old, new in zip(self.filtered, sample)
        )
        dx, dy = ((a - b) * self.gain for a, b in zip(self.filtered, self.origin))
        radius = math.hypot(dx, dy)
        if radius > self.FULL_SPEED_DISTANCE:
            # Shift the origin past full speed so pulling back slows the cursor immediately.
            scale = self.FULL_SPEED_DISTANCE / radius
            dx, dy = dx * scale, dy * scale
            self.origin = (self.filtered[0] - dx / self.gain,
                           self.filtered[1] - dy / self.gain)
            radius = self.FULL_SPEED_DISTANCE
        self.displacement = (dx, dy)
        if self.hybrid:
            self._hybrid_velocity(radius, hand_speed, dt)
            self._move(dt)
            return
        if not self.started:
            if radius <= self.START_ZONE:
                return
            self.started = True
        if radius <= self.DEAD_ZONE:
            self.velocity = (0.0, 0.0)
            return
        # In classic mode, add travel to the outer half of the joystick.
        base = .80 * self.TRAVEL
        extra = self.FULL_SPEED_DISTANCE - base
        effective = radius - extra * smoothstep(base / 2, self.FULL_SPEED_DISTANCE, radius)
        amount = min(1.0, (effective - self.DEAD_ZONE) / (base - self.DEAD_ZONE))
        # Quadratic response keeps fine adjustments slow near neutral.
        speed = self.speed_limit(radius) * min(1, amount ** 2 * self.sensitivity_scale)
        self.velocity = (dx / radius * speed, dy / radius * speed)
        self._move(dt)

    def _hybrid_velocity(self, radius, hand_speed, dt):
        # Let small steps add up until they clear the dead zone.
        delta = tuple((p - a) * self.gain for p, a in zip(self.filtered, self.pad_anchor))
        length = math.hypot(*delta)
        fraction = max(0, 1 - self.PALM_NOISE / length) if length else 0
        step = tuple(d * fraction for d in delta)
        gain = self.PRECISION_GAIN * self.sensitivity_scale
        if self.precision_assist:
            # Fade assistance out as either speed or displacement increases.
            fine = (1 - smoothstep(.015, .115, hand_speed)) * (1 - smoothstep(.012, .035, radius))
            gain *= 1 - .28 * fine
        # Move the anchor only as far as the cursor can travel this frame.
        if radius <= self.PRECISION_RADIUS and not self.returning:
            budget = self.MAX_SPEED * dt / gain
            distance = math.hypot(*step)
            if distance > budget:
                step = tuple(d * budget / distance for d in step)
        self.pad_anchor = tuple(a + d / self.gain for a, d in zip(self.pad_anchor, step))
        # Keep the narrow entry zone for aiming. After full speed, give the
        # hand more room to ease back and hold a slower forward speed.
        if radius >= self.NAVIGATION_RADIUS:
            self.reached_limit = True
        inner = self.RETURN_RADIUS if self.reached_limit else self.PRECISION_RADIUS
        self.blend = smoothstep(inner, self.NAVIGATION_RADIUS, radius)
        # Ignore the return stroke only after a fast push.
        if self.blend >= 0.5 and math.hypot(*self.velocity) >= self.BRAKE_MIN_SPEED:
            self.returning = True
        inward = sum(d * r for d, r in zip(step, self.displacement)) < 0
        if self.returning and inward:
            step = (0, 0)
        if hand_speed < 0.035:
            self.quiet_time += dt
        else:
            self.quiet_time = 0.0
        # After full speed, a steady hand can still mean slower travel.
        resting = self.quiet_time >= 0.07 and (
            radius <= self.RETURN_RADIUS if self.reached_limit else self.blend < 0.5
        )
        if resting or radius < self.DEAD_ZONE:
            self.returning = False
            self.reached_limit = False
        # Let the origin follow small corrections and stay put during a sustained push.
        pull = (1 - smoothstep(self.FOLLOW_FADE_SPEED, self.FOLLOW_STOP_SPEED, hand_speed))
        pull *= 1 - smoothstep(.05, self.PRECISION_RADIUS, radius)
        if resting or (not self.returning and self.blend == 0 and pull > 0):
            # Move neutral independently of the pad anchor to avoid cursor drift.
            follow = 1 - math.exp(-dt * (1 if resting else pull) / .09)
            self.origin = tuple(o + follow * (p - o) for o, p in zip(self.origin, self.filtered))
            self.blend = 0.0

        pad = tuple(d * gain / dt for d in step) if dt else (0, 0)
        amount = max(0, radius - self.DEAD_ZONE) / (self.FULL_SPEED_DISTANCE - self.DEAD_ZONE)
        ceiling = self.speed_limit(radius)
        rate = ceiling * min(1, amount ** 2 * self.sensitivity_scale) / radius if radius else 0
        velocity = tuple((1 - self.blend) * v + self.blend * rate * d
                         for v, d in zip(pad, self.displacement))
        speed = math.hypot(*velocity)
        limit = min(1, ceiling / speed) if speed else 1
        self.velocity = tuple(v * limit for v in velocity)
        target = self.blend * smoothstep(40, 750, speed)
        self.response += (target - self.response) * (1 - math.exp(-dt / 0.08))

    def _move(self, dt):
        if self.directional:
            x, y = self.velocity
            major = max(abs(x), abs(y))
            if major:
                ratio = min(abs(x), abs(y)) / major
                factor = 0.25 + 0.75 * smoothstep(0.08, 0.4, ratio)
                self.velocity = (x, y * factor) if abs(x) > abs(y) else (x * factor, y)
        # Keep the commanded velocity intact for reverse-flick detection.
        top = (self.FAST_MAX_SPEED if self.fast else self.MAX_SPEED) * min(1, self.sensitivity_scale)
        strength = smoothstep(.85 * top, top, math.hypot(*self.velocity))
        if self.hybrid:
            strength *= self.blend
        for axis, limit in enumerate((self.width, self.height)):
            position = self.position[axis]
            step = self.velocity[axis] * dt
            if strength and step:
                # Ease only the component approaching this edge. Sample at
                # mid-step so slower cameras don't skip the start of the ramp.
                distance = limit - 1 - position if step > 0 else position
                zone = min(.12 * limit, abs(self.velocity[axis]) * self.EDGE_APPROACH_TIME)
                proximity = 1 - smoothstep(0, zone, distance - abs(step) * .5)
                step *= 1 - self.EDGE_SLOWDOWN * strength * proximity
            self.position[axis] = max(0, min(limit - 1, position + step))

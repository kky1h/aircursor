"""Click-through Qt pointer with an independent animation clock."""
import math
import multiprocessing as mp
import sys
import time
from aircursor.ui.hand_popup import HandPreview, create_popup

SMOOTHING = 0.20
SMOOTHING_LEVELS = (0.0, SMOOTHING, 0.60)
MAX_TRAIL = 36.0
FPS = 120
# Opacity, size and visible trail length relative to normal movement.
STYLES = {
    "inactive": (0.42, 0.84, 1.0),
    "lost": (0.12, 0.84, 1.0),
    "settling": (0.86, 0.76, 0.7),
    "precision": (1.0, 0.86, 0.65),
    "active": (1.0, 1.0, 1.0),
    "closing": (1.0, 0.82, 0.15),
    "contact": (1.0, 0.62, 0.0),
}


def paint_hold_ring(painter, progress, radius=21, high_contrast=False):
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QPen
    painter.save()
    painter.setBrush(Qt.NoBrush)
    ring = QRectF(-radius, -radius, 2*radius, 2*radius)
    painter.setPen(QPen(QColor(34, 48, 60, 255 if high_contrast else 155), 6 if high_contrast else 5))
    painter.drawEllipse(ring)
    color = "#b6ddcc" if progress >= 1 else "#d2c4e6"
    if high_contrast:
        color = "#54ffad" if progress >= 1 else "#f0ceff"
    painter.setPen(QPen(QColor(color), 3, Qt.SolidLine, Qt.RoundCap))
    painter.drawArc(ring, 90*16, -round(progress * 360*16))
    painter.restore()


class PointerColor:
    BLUE = (108, 151, 181)
    PURPLE = (162, 133, 182)
    BRIGHT_BLUE = (28, 202, 255)
    BRIGHT_PURPLE = (218, 144, 255)

    def __init__(self):
        self.progress = 0.0

    def advance(self, target, dt, high_contrast=False):
        step = dt / .18
        self.progress += max(-step, min(step, target - self.progress))
        t = self.progress
        mix = t * t * (3 - 2 * t)
        blue, purple = (self.BRIGHT_BLUE, self.BRIGHT_PURPLE) if high_contrast else (self.BLUE, self.PURPLE)
        return tuple(round(a + (b - a) * mix) for a, b in zip(blue, purple))


class PointerCenter:
    """Ease into a hollow ring at rest, ignoring short gaps between frames."""

    MAX_RADIUS = 12.0
    REST_SCALE = 0.8125  # 32 px moving, 26 px at rest

    @classmethod
    def scale(cls, radius):
        return 1 - (1 - cls.REST_SCALE) * radius / cls.MAX_RADIUS

    def __init__(self):
        self.still_time = 0.0
        self.progress = 0.0

    def advance(self, travel, remaining, dt, pressing=False):
        if pressing:
            self.still_time = 0.0
            self.progress = max(0.0, self.progress - dt / 0.095)
        elif travel > 12 * dt or remaining > 1:
            self.still_time = 0.0
            self.progress = max(0.0, self.progress - dt / 0.14)
        else:
            self.still_time += dt
            if self.still_time > 0.08:
                self.progress = min(1.0, self.progress + dt / 0.24)
        t = self.progress
        return self.MAX_RADIUS * t * t * (3 - 2 * t)


class PointerMotion:
    """Two points on the same smooth path, sampled at different delays."""

    def __init__(self, position):
        self.position = self.tracker = tuple(position)
        self.stages = [self.position] * 5

    def advance(self, target, dt, smoothing=SMOOTHING):
        if smoothing <= 0:
            self.__init__(target)
            return
        if dt <= 0 or (self.position == tuple(target) and all(
                p == self.position for p in self.stages)):
            return

        # Exact step for five cascaded low-pass filters. At 20%, the tracker
        # trails input by ~60 ms and the main circle by ~100 ms.
        step = 10 * dt / smoothing
        weights = [math.exp(-step)]
        for k in range(1, len(self.stages)):
            weights.append(weights[-1] * step / k)
        # Work backwards so each stage reads the previous frame's values.
        for i in reversed(range(len(self.stages))):
            x, y = target
            for j in range(i + 1):
                px, py = self.stages[i - j]
                x += weights[j] * (px - target[0])
                y += weights[j] * (py - target[1])
            self.stages[i] = (x, y)

        if all(math.dist(p, target) < 0.01 for p in self.stages):
            self.stages = [tuple(target)] * 5
        self.position = self.stages[-1]
        dx, dy = (a - b for a, b in zip(self.stages[2], self.position))
        # Compress only the visible lead, never pull the body forward.
        ratio = math.hypot(dx, dy) / MAX_TRAIL
        scale = math.tanh(ratio) / ratio if ratio else 1.0
        self.tracker = (self.position[0] + dx * scale, self.position[1] + dy * scale)


def droplet(distance):
    """Outline in local coordinates with the tracker on the positive x axis."""
    from PySide6.QtGui import QPainterPath
    from PySide6.QtCore import QRectF

    path = QPainterPath()
    body = QRectF(-16, -16, 32, 32)
    if distance <= 11:
        path.addEllipse(body)
        return path

    # Split a quarter circle into two cubics. Blend their control points
    # into a broad taper and a rounded cap as the tracker emerges.
    k = 0.55228475
    stretch = distance - 11
    blend = min(1.0, stretch / 12)
    def mix(start, end):
        return start + (end - start) * blend

    shoulder = mix(8 * k, 0.37 * distance)
    flank = mix(4 + 8 * k, 0.65 * distance)
    height = mix(12 + 4 * k, 5 + 0.035 * distance)
    join_x = mix(8 + 6 * k, distance)
    join_y = mix(8 + 6 * k, 5)
    # Reflect the last flank control across the join for a common tangent.
    cap_x = join_x + (join_x - flank) * mix(1, 7 / distance)
    cap_y = join_y - (height - join_y) * mix(1, 7 / distance)
    end = distance + 5
    vertical = mix(8 * k, 5 * k)
    path.moveTo(0, -16)
    path.arcTo(body, 90, 180)
    path.cubicTo(shoulder, 16, flank, height, join_x, join_y)
    path.cubicTo(cap_x, cap_y, end, vertical, end, 0)
    path.cubicTo(end, -vertical, cap_x, -cap_y, join_x, -join_y)
    path.cubicTo(flank, -height, shoulder, -16, 0, -16)
    path.closeSubpath()
    return path


class TopmostGuard:
    """Restore desktop stacking on changes without activating the pointer."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        api = ctypes.WinDLL("user32", use_last_error=True)
        self.previous = api.GetWindow
        self.previous.argtypes = [wintypes.HWND, wintypes.UINT]
        self.previous.restype = wintypes.HWND
        self.foreground = api.GetForegroundWindow
        self.foreground.argtypes = []
        self.foreground.restype = wintypes.HWND
        self.place = api.SetWindowPos
        self.place.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, wintypes.UINT]
        self.place.restype = wintypes.BOOL
        self.next_check = 0
        self.last_order = None

    def refresh(self, hwnd, now, shown=False):
        if not shown and now < self.next_check:
            return
        self.next_check = now + 0.1
        # GW_HWNDPREV. Some shell windows stay above all desktop windows.
        # Avoid repeatedly raising against those on every animation tick.
        order = (self.previous(hwnd, 3), self.foreground())
        if shown or (order[0] and order != self.last_order):
            # HWND_TOPMOST, SWP_NOSIZE | NOMOVE | NOACTIVATE | NOOWNERZORDER
            if not self.place(hwnd, -1, 0, 0, 0, 0, 0x0053):
                return
            order = (self.previous(hwnd, 3), order[1])
        self.last_order = order


def _render(state, ready, stop, frame_ready, preview):
    from PySide6.QtCore import Qt, QTimer, QRectF
    from PySide6.QtGui import QColor, QPainter, QPen
    from PySide6.QtWidgets import QApplication, QWidget

    app = QApplication([])
    screen = app.primaryScreen()
    popup = create_popup(screen, preview)
    ratio = screen.devicePixelRatio()
    width = round(screen.size().width() * ratio)
    height = round(screen.size().height() * ratio)
    center = ((width - 1) / 2, (height - 1) / 2)
    motion = PointerMotion(center)
    aperture = PointerCenter()
    color = PointerColor()
    parent = mp.parent_process()

    class Window(QWidget):
        def __init__(self):
            super().__init__(None, Qt.Tool | Qt.FramelessWindowHint |
                             Qt.WindowStaysOnTopHint | Qt.WindowTransparentForInput |
                             Qt.WindowDoesNotAcceptFocus)
            self.setAttribute(Qt.WA_TranslucentBackground)
            self.setAttribute(Qt.WA_ShowWithoutActivating)
            self.setFixedSize(180, 180)
            self.last = time.perf_counter()
            self.generation = 0
            self.glyph = None
            self.progress = 0.
            self.style = STYLES["inactive"]
            self.guard = TopmostGuard() if sys.platform == "win32" else None

        def tick(self):
            if stop.is_set() or not parent.is_alive():
                app.quit()
                return
            now = time.perf_counter()
            dt, self.last = now - self.last, now
            with state.get_lock():
                x, y, visible, smoothing, generation = state[:5]
                desired = state[11:14]
                publish = state[14]
                travel_color = state[16]
                progress = state[17]
                contrast = bool(state[18])
            if progress in (0, 1):
                self.progress = progress
            else:
                self.progress += (progress - self.progress) * (1 - math.exp(-dt / .04))
            popup.refresh()
            interval = round(1000 / FPS) if visible else (16 if preview.version.value else 80)
            if (not publish and (not visible or tuple(desired) == STYLES["lost"])
                    and preview.version.value <= 1 and not popup.motion.live):
                interval = 40
            if timer.interval() != interval:
                timer.setInterval(interval)
            if not visible:
                if self.isVisible():
                    self.hide()
                if not preview.version.value and not popup.isVisible():
                    # Both windows are hidden. Periodically check for parent exit.
                    preview.wake.wait(1)
                    preview.wake.clear()
                    timer.setInterval(round(1000 / FPS))
                return
            if generation != self.generation:
                # Clear the trail at the requested stop. Only C targets center.
                motion.advance((x, y), 0, 0)
                self.generation = generation
            previous = motion.position
            motion.advance((x, y), dt, smoothing)
            radius = aperture.advance(math.dist(previous, motion.position),
                                      math.dist(motion.position, (x, y)), dt,
                                      tuple(desired) in (STYLES["closing"], STYLES["contact"]))
            px, py = motion.position
            ease = 1 - math.exp(-dt / (0.15 if desired[0] < 0.2 else 0.065))
            self.style = tuple(b if abs(a - b) < 0.001 else a + (b - a) * ease
                               for a, b in zip(self.style, desired))
            opacity, size, trail = self.style
            x = px + (motion.tracker[0] - px) * trail
            y = py + (motion.tracker[1] - py) * trail
            with state.get_lock():
                state[5:9] = (*motion.position, x, y)
                state[15] = generation
            if publish:
                frame_ready.set()
            # Window positions are logical pixels, the spring uses physical pixels.
            left = max(0, min(screen.size().width() - 180, round(px / ratio) - 90))
            top = max(0, min(screen.size().height() - 180, round(py / ratio) - 90))
            glyph = (px - round(left * ratio), py - round(top * ratio),
                     x - px, y - py, radius, opacity, size,
                     color.advance(travel_color, dt, contrast), self.progress, contrast)
            self.move(left, top)
            if self.glyph != glyph:
                self.glyph = glyph
                self.update()
            shown = not self.isVisible()
            if shown:
                self.show()
            if self.guard:
                self.guard.refresh(int(self.winId()), now, shown)

        def paintEvent(self, event):
            px, py, dx, dy, radius, opacity, size, rgb, progress, contrast = self.glyph
            path = droplet(math.hypot(dx, dy))
            with QPainter(self) as painter:
                painter.setRenderHint(QPainter.Antialiasing)
                painter.scale(1 / ratio, 1 / ratio)
                painter.translate(px, py)
                if progress:
                    paint_hold_ring(painter, progress, high_contrast=contrast)
                painter.setOpacity(opacity)
                scale = aperture.scale(radius) * size
                painter.scale(scale, scale)
                painter.rotate(math.degrees(math.atan2(dy, dx)))
                outlines = ((6, 60), (4, 240)) if contrast else ((5, 12), (2, 28))
                for thickness, alpha in outlines:
                    painter.setPen(QPen(QColor(12, 20, 30, alpha), thickness,
                                        Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                    painter.drawPath(path)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(*rgb))
                painter.drawPath(path)
                if radius > 0:
                    painter.setOpacity(1.0)
                    painter.setCompositionMode(QPainter.CompositionMode_Clear)
                    painter.drawEllipse(QRectF(-radius, -radius, radius * 2, radius * 2))

    window = Window()
    timer = QTimer()
    timer.setTimerType(Qt.PreciseTimer)
    timer.timeout.connect(window.tick)
    timer.start(round(1000 / FPS))
    state[:14] = [*center, 0, SMOOTHING, 0, *center, *center, width, height, *STYLES["inactive"]]
    ready.set()
    app.exec()


class PointerOverlay:
    def __init__(self, *, deferred=False):
        ctx = mp.get_context("spawn")
        self.state = ctx.Array("d", 19)
        self.frame_ready = ctx.Event()
        self.preview = HandPreview(ctx)
        self.ready = ctx.Event()
        self.stop = ctx.Event()
        self.process = ctx.Process(target=_render, args=(self.state, self.ready, self.stop, self.frame_ready, self.preview),
                                   daemon=True)
        self.visible = False
        self.generation = 0
        if deferred:
            from PySide6.QtGui import QGuiApplication
            screen = QGuiApplication.primaryScreen()
            self.width = round(screen.size().width() * screen.devicePixelRatio())
            self.height = round(screen.size().height() * screen.devicePixelRatio())
            self.state[5:7] = ((self.width-1)/2, (self.height-1)/2)
            return
        self.start()
        if not self.ready.wait(12):
            self.close()
            raise RuntimeError("Pointer renderer could not start. Check PySide6-Essentials.")
        self.width, self.height = map(int, self.state[9:11])

    def start(self):
        if self.process.pid is None:
            self.process.start()
            self.deadline = time.monotonic() + 12

    def initialized(self):
        if not self.process.is_alive():
            raise RuntimeError("Pointer renderer stopped unexpectedly.")
        if self.ready.is_set():
            return True
        if time.monotonic() >= self.deadline:
            raise RuntimeError("Pointer renderer did not start in time.")
        return False

    @property
    def position(self):
        return tuple(self.state[5:7])

    def snapshot(self):
        """Read both circles from the same animation frame."""
        x, y, tx, ty = self.state[5:9]
        return (x, y), (tx, ty)

    def output_position(self):
        """Ignore frames still in flight from before a press, reset or brake."""
        with self.state.get_lock():
            if self.state[15] == self.state[4]:
                return tuple(self.state[5:7])
        return None

    def update(self, target, show=False, *, smoothing=SMOOTHING, reset=False, style="active",
               publish=False, travel_color=0.0, point_progress=0.0, high_contrast=False):
        if not self.process.is_alive():
            raise RuntimeError("Pointer renderer stopped unexpectedly.")
        waking = show and not self.visible
        self.visible |= show
        self.generation += int(reset)
        with self.state.get_lock():
            self.state[:5] = [*target, self.visible, smoothing, self.generation]
            self.state[11:14] = STYLES[style]
            self.state[14] = publish
            self.state[16] = travel_color
            self.state[17] = point_progress
            self.state[18] = high_contrast
        if waking:
            self.preview.wake.set()

    def hide_pointer(self):
        self.visible = False
        with self.state.get_lock():
            self.state[2] = self.state[14] = 0

    def close(self):
        if self.process.pid is None:
            return
        self.stop.set()
        self.preview.wake.set()
        self.process.join(2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()

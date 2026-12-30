"""Movable 3D hand preview rendered by the pointer process."""
import math
import time

NORMAL_SIZE = 136
LARGE_SIZE = 204

FINGERS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12),
           (13, 14, 15, 16), (0, 17, 18, 19, 20), (5, 9, 13, 17))


def fit_hand(shape, landmarks):
    """Center the landmarks in a 39 logical pixel radius without stretching."""
    if landmarks is None or len(landmarks) != 21:
        return None
    h, w = shape[:2]
    points = [(p.x * w, p.y * h) for p in landmarks]
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
        return None
    xs, ys = zip(*points)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    radius = max(math.hypot(x - cx, y - cy) for x, y in points)
    if radius < 1:
        return None
    return tuple(v * 39 / radius for x, y in points for v in (x - cx, y - cy))


class HandPreview:
    def __init__(self, ctx):
        # Share landmarks and popup state without copying camera frames.
        self.buffer = ctx.RawArray("d", 42 + 3 + 1 + 63)
        self.version = ctx.Value("Q", 0)  # 0 hidden, 1 waiting, 2+ live
        self.wake = ctx.Event()
        self.animate = ctx.RawValue("b", True)
        self._started_side = None
        self.layout = ctx.Array("i", 4)
        self.restore_layout = ctx.Event()
        self.layout_changed = ctx.Event()

    def configure_layout(self, large, center):
        self.layout[:] = [int(large), int(center is not None), *(center or (0, 0))]
        self.layout_changed.clear()
        self.restore_layout.set()

    def read_layout(self):
        large, placed, x, y = self.layout[:]
        return bool(large), (x, y) if placed else None

    def publish_pointer(self, shape, landmarks, *, side, aiming, world=None,
                        travel=0, pressed=False):
        # Start with an open palm, then keep showing the hand as its pose changes.
        if landmarks is None or not side or (not aiming and side != self._started_side):
            self.publish(side=side)
            return
        self.publish(shape, landmarks, side=side, world=world, travel=travel, pressed=pressed)

    def publish(self, shape=None, landmarks=None, *, active=True, travel=0, pressed=False,
                side=None, world=None):
        points = fit_hand(shape, landmarks)
        pose = ()
        if points and side in ("LEFT", "RIGHT"):
            if world and len(world) == 21:
                pose = tuple(v for p in world for v in (p.x, p.y, p.z))
            else:
                aspect = shape[0] / shape[1]
                pose = tuple(v for p in landmarks for v in (p.x, p.y * aspect, getattr(p, "z", 0)))
            if not all(map(math.isfinite, pose)):
                pose = ()
        hand = (1 if side == "RIGHT" else -1) if pose else 0
        with self.version.get_lock():
            waking = self.version.value == 0
            if points is None:
                self._started_side = None
                self.buffer[45] = -1 if side == "LEFT" else 1
                self.version.value = 1
            else:
                self._started_side = side
                self.buffer[:] = (*points, active, travel if active else 0, pressed, hand,
                                  *(pose or (0,) * 63))
                self.version.value = max(2, self.version.value + 1)
        if waking:
            self.wake.set()

    def hide(self):
        self._started_side = None
        self.version.value = 0


def ease(current, target, dt, tau):
    if abs(current - target) < .002:
        return target
    return target + (current - target) * math.exp(-dt / tau)


class PopupMotion:
    def __init__(self, hand=1):
        self.points = ()
        self.hand = hand
        self.progress = 0.
        self.pose = ()
        self.image = None
        self.live = self.active = self.travel = self.press = self.hover = 0.

    def advance(self, sample, hovered, dt):
        active, travel, press = sample[42:45] if sample else (0, 0, 0)
        if sample:
            hand = sample[45]
            pose = sample[46:]
            if hand != self.hand:
                self.image = None
                self.pose = ()
            self.hand = hand
            if hand:
                alpha = 1 - math.exp(-dt / .05)
                self.pose = tuple(a + (b - a) * alpha for a, b in zip(self.pose, pose)) if self.pose else tuple(pose)
            target = sample[:42]
            if not self.points or not self.live:
                self.points = tuple(target)
            else:
                self.points = tuple(ease(a, b, dt, .035) for a, b in zip(self.points, target))
        self.progress = min(1., max(0., self.progress + (dt if sample else -dt) / .32))
        self.live = self.progress ** 2 * (3 - 2 * self.progress)
        self.active = ease(self.active, active, dt, .065)
        self.travel = ease(self.travel, travel, dt, .065)
        self.press = ease(self.press, press, dt, .032 if press else .065)
        self.hover = ease(self.hover, float(hovered), dt, .06)
        if not self.live:
            self.points = ()
            self.pose = ()
            if not self.hand:
                self.hand = 1


def paint_popup(p, motion):
    from PySide6.QtCore import Qt, QRectF, QPointF
    from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient

    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(68, 68)
    scale = 1 + .045 * motion.hover - .07 * motion.press
    p.scale(scale, scale)
    shadow = QRadialGradient(0, 2, 63)
    for radius, alpha in ((48, 46), (54, 32), (58, 10), (63, 0)):
        shadow.setColorAt(radius / 63, QColor(15, 32, 60, alpha))
    p.setPen(Qt.NoPen)
    p.setBrush(shadow)
    p.drawEllipse(QPointF(0, 2), 63, 63)
    def mix(a, b, t):
        return tuple(round(i + (j - i) * t) for i, j in zip(a, b))

    background = mix((17, 19, 24, 252), (243, 246, 245, 244), motion.live)
    p.setBrush(QColor(*background))
    p.drawEllipse(QPointF(), 55, 55)
    accent = mix((121, 154, 177), (162, 137, 179), motion.travel)
    ring = mix((217, 224, 234), accent, motion.active)
    ring = mix(ring, (84, 118, 140), motion.press)
    ring = mix((57, 62, 73), ring, motion.live)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor(*ring), 1.2 + motion.active * .8 + motion.press * 2))
    p.drawEllipse(QRectF(-51, -51, 102, 102))
    if motion.image is None and motion.live < 1:
        p.setOpacity(1 - motion.live)
        paint_idle(p, motion.hand)
    if motion.image is not None:
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(QRectF(-48, -48, 96, 96), motion.image)
    elif motion.live:
        p.setOpacity(motion.live)
        joints = [QPointF(x, y) for x, y in zip(motion.points[::2], motion.points[1::2])]
        p.setPen(QPen(QColor("#71869f"), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for chain in FINGERS:
            for a, b in zip(chain, chain[1:]):
                p.drawLine(joints[a], joints[b])
        p.setPen(QPen(QColor("#eef1f0"), .8))
        ink = (53, 77, 105)
        fingertip = mix(ink, ring, motion.active)
        for i, point in enumerate(joints):
            tip = i in (4, 8, 12, 16, 20)
            p.setBrush(QColor(*(fingertip if tip else ink)))
            r = 3.1 if tip or i == 0 else 2.25
            p.drawEllipse(point, r, r)
    p.restore()


def paint_idle(p, hand=1):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPainterPath, QPen
    # Mirror the fallback outline for the selected hand.
    p.save()
    p.scale(-.172 if hand == 1 else .172, .172)
    p.translate(-255, -256)
    hand = QPainterPath()
    hand.moveTo(181, 398)
    hand.cubicTo(181, 361, 174, 361, 168, 326)
    hand.cubicTo(163, 294, 167, 270, 151, 236)
    hand.lineTo(116, 169)
    hand.cubicTo(108, 153, 128, 143, 137, 159)
    hand.lineTo(176, 221)
    hand.cubicTo(182, 228, 193, 223, 191, 213)
    hand.lineTo(165, 105)
    hand.cubicTo(161, 87, 187, 82, 192, 99)
    hand.lineTo(220, 207)
    hand.cubicTo(222, 217, 237, 215, 236, 204)
    hand.lineTo(231, 84)
    hand.cubicTo(230, 65, 259, 65, 260, 83)
    hand.lineTo(264, 201)
    hand.cubicTo(264, 212, 279, 212, 281, 202)
    hand.lineTo(297, 96)
    hand.cubicTo(300, 76, 327, 81, 325, 100)
    hand.lineTo(310, 222)
    hand.quadTo(307, 243, 316, 262)
    hand.quadTo(325, 261, 332, 252)
    hand.cubicTo(373, 201, 417, 222, 386, 251)
    hand.cubicTo(355, 285, 350, 313, 312, 333)
    hand.quadTo(290, 345, 290, 366)
    hand.lineTo(290, 398)
    hand.cubicTo(290, 457, 181, 457, 181, 398)
    hand.closeSubpath()
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor("#415f72"), 11, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPath(hand)
    p.restore()


def create_popup(screen, preview):
    from PySide6.QtCore import Qt, QEvent, QPoint
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication, QWidget

    class Popup(QWidget):
        def __init__(self):
            super().__init__(None, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint |
                             Qt.WindowDoesNotAcceptFocus)
            self.setAttribute(Qt.WA_TranslucentBackground)
            self.setAttribute(Qt.WA_ShowWithoutActivating)
            self.setAttribute(Qt.WA_AcceptTouchEvents)
            self.setCursor(Qt.OpenHandCursor)
            self.offset = None
            self.dragging = False
            self.restore_position()
            self.version = 0
            self.motion = PopupMotion()
            self.last = 0
            self.sample = None
            self.models = {}
            self.idle_images = {}
            self.last_render = 0

        def restore_position(self):
            preview.restore_layout.clear()
            large, center = preview.read_layout()
            self.target_size = size = LARGE_SIZE if large else NORMAL_SIZE
            self.setFixedSize(size, size)
            monitor = screen.virtualSiblingAt(QPoint(*center)) if center else None
            area = (monitor or screen).availableGeometry()
            half = QPoint(size // 2, size // 2)
            # Fall back to the primary screen if the saved monitor is gone.
            pos = QPoint(*center) - half if monitor else area.bottomRight() - QPoint(size+18, size+18)
            self.place(pos, area)
            self.anchor = self.pos() + half

        def begin_drag(self, point):
            self.press_point = point
            self.dragging = False
            self.offset = point - self.pos()
            self.setCursor(Qt.ClosedHandCursor)

        def place(self, pos, area):
            self.move(QPoint(max(area.left(), min(pos.x(), area.right() + 1 - self.width())),
                             max(area.top(), min(pos.y(), area.bottom() + 1 - self.height()))))

        def drag(self, point):
            if self.offset is None:
                return
            if not self.dragging:
                if (point - self.press_point).manhattanLength() < QApplication.startDragDistance():
                    return
                self.dragging = True
            area = (self.screen().virtualSiblingAt(point) or self.screen()).availableGeometry()
            self.place(point - self.offset, area)
            self.anchor = self.pos() + QPoint(self.width() // 2, self.height() // 2)

        def end_drag(self, released=False):
            if released and self.offset is not None and not self.dragging:
                self.target_size = LARGE_SIZE if self.target_size == NORMAL_SIZE else NORMAL_SIZE
            if released and self.offset is not None:
                preview.layout[:] = [int(self.target_size == LARGE_SIZE), 1, self.anchor.x(), self.anchor.y()]
                preview.layout_changed.set()
            self.offset = None
            self.setCursor(Qt.OpenHandCursor)

        def advance_size(self, dt):
            if self.width() == self.target_size or self.offset is not None:
                return
            # Resize around the original center, even when an edge limits expansion.
            remaining = self.target_size - self.width()
            step = math.ceil(abs(remaining) * (1 - math.exp(-dt / .055)))
            size = self.width() + (step if remaining > 0 else -step)
            area = self.screen().availableGeometry()
            self.setFixedSize(size, size)
            self.place(self.anchor - QPoint(size // 2, size // 2), area)

        def mousePressEvent(self, event):
            if event.button() == Qt.LeftButton:
                self.begin_drag(event.globalPosition().toPoint())

        def mouseMoveEvent(self, event):
            if event.buttons() & Qt.LeftButton:
                self.drag(event.globalPosition().toPoint())

        def mouseReleaseEvent(self, event):
            if event.button() == Qt.LeftButton:
                self.drag(event.globalPosition().toPoint())
                self.end_drag(released=True)

        def event(self, event):
            kind = event.type()
            if kind in (QEvent.TouchBegin, QEvent.TouchUpdate, QEvent.TouchEnd, QEvent.TouchCancel):
                if event.points() and kind != QEvent.TouchCancel:
                    point = event.points()[0].globalPosition().toPoint()
                    if kind == QEvent.TouchBegin:
                        self.begin_drag(point)
                    else:
                        self.drag(point)
                if kind in (QEvent.TouchEnd, QEvent.TouchCancel):
                    self.end_drag(released=kind == QEvent.TouchEnd)
                event.accept()
                return True
            return super().event(event)

        def refresh(self):
            if preview.restore_layout.is_set():
                self.end_drag()
                self.restore_position()
            now = time.perf_counter()
            if now - self.last < 1 / 75:
                return
            dt, self.last = min(.05, now - self.last), now
            with preview.version.get_lock():
                version = preview.version.value
                # Check the hand separately because both idle poses use version 1.
                hand = preview.buffer[45]
                switched = version and hand and hand != self.motion.hand
                changed = version != self.version or switched
                if changed:
                    self.sample = preview.buffer[:] if version >= 2 else None
            if switched:
                self.motion = PopupMotion(hand)
            if not version:
                if self.version:
                    self.end_drag()
                    self.hide()
                    self.motion = PopupMotion()
                self.version = 0
                return
            if not self.version:
                self.show()
            self.version = version
            animate = preview.animate.value
            self.advance_size(dt if animate else 1.)
            hovered = self.underMouse() or self.offset is not None
            if changed or self.sample or self.motion.live or self.motion.hover != hovered or self.motion.press:
                self.motion.advance(self.sample, hovered, dt if animate else 1.)
                self.update()

        def render_hand(self, now):
            motion = self.motion
            if not motion.hand or (motion.live and not motion.pose):
                return
            # Cache only the two final resolutions during the transition.
            render_size = LARGE_SIZE if self.width() > NORMAL_SIZE else NORMAL_SIZE
            size = round(96 * self.devicePixelRatioF() * render_size / NORMAL_SIZE)
            idle_key = (motion.hand, size)
            if not motion.live and idle_key in self.idle_images:
                motion.image = self.idle_images[idle_key]
                return
            if motion.live and motion.image is not None and now - self.last_render < .030:
                return
            self.last_render = now
            if motion.hand not in self.models:
                try:
                    from aircursor.ui.hand_model import HandModel
                    self.models[motion.hand] = HandModel("right" if motion.hand > 0 else "left")
                except (ImportError, OSError, ValueError, KeyError) as error:
                    print(f"Using skeleton preview: {error}")
                    self.models[motion.hand] = None
            model = self.models[motion.hand]
            if model is not None:
                pixels = model.render(motion.pose, size, motion.live)
                if pixels is None:
                    motion.image = None
                else:
                    size = pixels.shape[0]
                    motion.image = QImage(pixels.data, size, size,
                                          QImage.Format_RGBA8888_Premultiplied).copy()
                    if not motion.live:
                        self.idle_images[idle_key] = motion.image

        def paintEvent(self, event):
            self.render_hand(time.perf_counter())
            with QPainter(self) as painter:
                painter.scale(self.width() / NORMAL_SIZE, self.height() / NORMAL_SIZE)
                paint_popup(painter, self.motion)

    return Popup()

"""Draw the camera preview, settings and gesture guide."""
import math
import sys
import time
from functools import lru_cache

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QPointF
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPainterPath, QPen, QLinearGradient
from aircursor.tracking.fist import PointHold, SecondaryMode, fist_pose, peace_pose, point_pose
from aircursor.ui.pointer_overlay import SMOOTHING, SMOOTHING_LEVELS, paint_hold_ring

from aircursor.settings import APP_NAME, VERSION, Preferences
WIDTH, HEIGHT = 1120, 692
SIDEBAR = 720
SETTINGS_VIEW = QRectF(722, 166, 386, 480)
GENERAL_OFFSET = 638
MAX_SCROLL = GENERAL_OFFSET + 14
BAR_HEIGHT = round(SETTINGS_VIEW.height()**2 / (SETTINGS_VIEW.height() + MAX_SCROLL))
BAR_TRAVEL = SETTINGS_VIEW.height() - BAR_HEIGHT
TEXT = "#293742"
MUTED = "#53616d"
ACCENT = "#415f72"
SELECTED = "#bfd4df"
PALE = "#dce6e9"
TRACK = "#e9edef"
SURFACE = "#f7f8f7"
LINE = "#d8dfe1"
_app = None


def blend(a, b, t):
    a, b = QColor(a), QColor(b)
    return QColor.fromRgbF(*(x + (y - x) * t for x, y in zip(a.getRgbF(), b.getRgbF())))


@lru_cache(maxsize=1)
def dashboard_background():
    # Cache the static surfaces and shadows independently of the camera clock.
    canvas = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    image = QImage(canvas.data, WIDTH, HEIGHT, canvas.strides[0], QImage.Format_BGR888)
    with QPainter(image) as p:
        p.setRenderHint(QPainter.Antialiasing)
        sky = QLinearGradient(0, 0, WIDTH, HEIGHT)
        sky.setColorAt(0, QColor("#dbe5e7"))
        sky.setColorAt(.54, QColor("#ebedec"))
        sky.setColorAt(1, QColor("#e2dfe8"))
        p.fillRect(image.rect(), sky)
        p.setPen(Qt.NoPen)
        for area, radius in ((QRectF(12, 9, 1096, 66), 23),
                             (QRectF(12, 88, 696, 568), 24),
                             (QRectF(722, 88, 386, 568), 24)):
            for n in range(10, 0, -1):
                p.setBrush(QColor(50, 64, 72, 2 if n > 5 else 4))
                p.drawRoundedRect(area.adjusted(-n, 3-n, n, 3+n), radius+n, radius+n)
            p.setBrush(QColor(SURFACE))
            p.drawRoundedRect(area, radius, radius)
    return canvas




class Controls:
    """Hit areas come from the last rendered frame. Clicks share keyboard actions."""
    def __init__(self, preferences=None):
        self.preferences = preferences or Preferences()
        self.tray_available = True
        self.save_error = False
        self.targets = {}
        self.info = {}
        self.hovered = None
        self.hot = self.released = None
        self.released_at = 0
        self.pinned = None
        self.pending = None
        self.pressed = None
        self.animations = {}
        self.scroll = 0
        self.tab = "customize"
        self.drag_start = None
        self.lesson = 0
        self.confirm_reset = False
        self.reset_requested = False
        self.preview_started = None
        self.lesson_started = 0
        self._stats = ()
        self._next_stats = 0.0

    def finger_stats(self, hands, now):
        # Hold one camera sample for readability, but show hand changes immediately.
        if (now >= self._next_stats or
                sorted(h[0] for h in hands) != sorted(h[0] for h in self._stats)):
            self._stats = tuple(hands)
            self._next_stats = now + 0.25
        return self._stats

    def switch_progress(self, key, enabled, now, duration=.18):
        target = float(enabled)
        if not self.preferences.animate:
            return target
        start, end, stamp = self.animations.get(key, (target, target, now))
        t = max(0, min(1, (now - stamp) / duration))
        value = start + (end - start) * t*t*(3 - 2*t)
        if target != end:
            start, end, stamp = value, target, now
        self.animations[key] = start, end, stamp
        return value

    def scroll_to(self, position):
        if self.tab != "settings":
            return
        self.scroll = max(0, min(MAX_SCROLL, round(position)))
        self.pinned = self.hovered = self.hot = self.pressed = None

    def mouse(self, event, x, y, flags, param=None):
        self.hovered = None
        self.hot = None
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pressed = None
            self.drag_start = None
            if self.tab == "settings" and SETTINGS_VIEW.contains(x, y):
                bar = x >= 1091
                if bar:
                    top = SETTINGS_VIEW.top() + self.scroll * BAR_TRAVEL / MAX_SCROLL
                    if not top <= y <= top + BAR_HEIGHT:
                        self.scroll_to((y - SETTINGS_VIEW.top() - BAR_HEIGHT/2) * MAX_SCROLL / BAR_TRAVEL)
                self.drag_start = (y, self.scroll, bar)
                if bar:
                    return
        elif self.drag_start is not None:
            start, offset, bar = self.drag_start
            if event == cv2.EVENT_LBUTTONUP:
                self.drag_start = None
            if bar or abs(y-start) >= 8 or self.scroll != offset:
                self.scroll_to(offset + (y-start) * (MAX_SCROLL/BAR_TRAVEL if bar else -1))
                return
        if event == cv2.EVENT_LBUTTONUP:
            pressed, self.pressed = self.pressed, None
            self.released, self.released_at = pressed, time.monotonic()
        for key, rect in self.info.items():
            if rect.contains(x, y):
                self.hovered = key
                if event == cv2.EVENT_LBUTTONDOWN:
                    self.pressed = "info-" + key
                elif event == cv2.EVENT_LBUTTONUP and pressed == "info-" + key:
                    self.pinned = None if self.pinned == key else key
                    self.hovered = None
                return
        key = next((k for k, r in self.targets.items() if r.contains(x, y)), None)
        self.hot = key
        if key in ("customize", "settings"):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.pressed = key
            elif event == cv2.EVENT_LBUTTONUP and pressed == key:
                self.tab = key
                self.confirm_reset = False
                self.pinned = None
            return
        if isinstance(key, int):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.pressed = key
            elif event == cv2.EVENT_LBUTTONUP and key == pressed:
                self.lesson = key - 1
                self.lesson_started = time.monotonic()
            return
        if event == cv2.EVENT_LBUTTONDOWN and self.pinned:
            self.pinned = None
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pressed = key
        elif event == cv2.EVENT_LBUTTONUP and key and key == pressed:
            if key in ("reset", "confirm", "cancel"):
                self.reset_requested = key == "confirm" and self.confirm_reset
                self.confirm_reset = key == "reset"
            elif len(key) == 1:
                self.pending = ord(key)
            else:
                try:
                    self.preferences.toggle(key)
                    self.save_error = False
                    if key == "animate":
                        self.animations.clear()
                except OSError:
                    self.save_error = True

    def read(self, key):
        pending, self.pending = self.pending, None
        return pending if key == 255 and pending is not None else key


class Panel:
    def __init__(self, painter, controls):
        self.p = painter
        self.controls = controls
        controls.targets.clear()
        controls.info.clear()
        self.tooltip = None
        self.now = time.monotonic()
        self.x, self.w = SIDEBAR + 20, 350

    def feedback(self, key):
        c = self.controls
        if not c.preferences.animate:
            return float(c.hot == key), float(c.pressed == key)
        hover = c.switch_progress(("hover", key), c.hot == key, self.now, .12)
        press = c.switch_progress(("press", key), c.pressed == key, self.now, .08)
        # A touch can begin and end between two camera frames.
        if c.released == key:
            press = max(press, max(0., 1 - (self.now - c.released_at) / .16) ** 2)
        return hover, press

    def rect(self, x, y, w, h, color, radius=0, border=None):
        self.p.setPen(QPen(QColor(border), 1) if border else Qt.NoPen)
        self.p.setBrush(QColor(color))
        self.p.drawRoundedRect(QRectF(x, y, w, h), radius, radius)

    def text(self, x, y, value, size=16, color=TEXT, bold=False, *, center=False, width=None):
        font = QFont("Segoe UI")
        font.setPixelSize(size)
        if bold:
            font.setWeight(QFont.DemiBold)
        self.p.setFont(font)
        self.p.setPen(QColor(color))
        if width:
            self.p.drawText(QRectF(x, y, width, 76), Qt.AlignLeft | Qt.TextWordWrap, value)
            return
        if center:
            x -= self.p.fontMetrics().horizontalAdvance(value) // 2
        self.p.drawText(x, y + round(size * .35), value)

    def keycap(self, x, y, key):
        self.rect(x, y - 14, 32, 28, SURFACE, 7, LINE)
        self.text(x + 16, y, key.upper(), 14, MUTED, True, center=True)

    def icon(self, x, y, name, color):
        p = self.p
        p.save()
        p.translate(x, y)
        p.setPen(QPen(QColor(color), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        if name == "gear":
            outline = QPainterPath()
            for tooth in range(8):
                for offset, radius in ((-16, 9), (-9, 12), (9, 12), (16, 9)):
                    angle = math.radians(tooth * 45 + offset)
                    point = QPointF(radius * math.cos(angle), radius * math.sin(angle))
                    if tooth == 0 and offset == -16:
                        outline.moveTo(point)
                    else:
                        outline.lineTo(point)
            outline.closeSubpath()
            p.drawPath(outline)
            p.drawEllipse(QRectF(-4, -4, 8, 8))
        elif name == "k":
            p.drawRoundedRect(QRectF(-11, -8, 22, 16), 3, 3)
            for row in (-4, 0):
                for col in (-6, -2, 2, 6):
                    p.drawPoint(col, row)
            p.drawLine(-4, 4, 4, 4)
        elif name == "g":
            p.drawEllipse(QRectF(-10, -10, 20, 20))
            p.drawLine(0, -1, 0, 5)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(0, -5), 1.3, 1.3)
        elif name == "back":
            p.drawLine(-9, 0, 9, 0)
            for dy in (-7, 7):
                p.drawLine(-9, 0, -2, dy)
        elif name == "i":
            for col, top in ((-7, 0), (0, -8), (7, -4)):
                p.drawRoundedRect(QRectF(col - 1, top, 2, 8 - top), 1, 1)
        elif name == "c":
            p.drawEllipse(QRectF(-7, -7, 14, 14))
            for _ in range(4):
                p.drawLine(0, 5, 0, 10)
                p.rotate(90)
        elif name == "o":
            p.drawArc(QRectF(-9, -9, 18, 18), 130 * 16, 280 * 16)
            p.drawLine(0, -11, 0, -2)
        p.restore()

    def button(self, x, w, key, label, selected=False, fill=None):
        hover, press = self.feedback(key)
        color = ("#63393c" if label == "Off" else "#294e40") if fill else ACCENT if selected else TEXT
        tint = blend(fill, color, .08*hover + .10*press) if fill else blend(
            PALE if selected else SURFACE, "#ccdbe0", .5*hover + .5*press)
        y = 42 + 2*press - hover
        inset = 2 * press
        self.rect(x+inset, y-24+inset, w-2*inset, 48-2*inset, tint, 22 if fill else 14)
        font = QFont("Segoe UI")
        font.setPixelSize(16)
        font.setWeight(QFont.DemiBold)
        self.p.setFont(font)
        start = round(x + (w - 31 - self.p.fontMetrics().horizontalAdvance(label)) / 2)
        self.icon(start + 10, y, "back" if label == "Back" else key, color)
        self.text(start + 31, round(y), label, 16, color, True)
        self.controls.targets[key] = QRectF(x, 18, w, 48)

    def choice(self, y, title, options, keys, index, widths=None):
        x, w = self.x, self.w
        self.text(x, y, title, 17, TEXT, True)
        gap = 8
        widths = widths or [(w - gap * (len(options) - 1)) / len(options)] * len(options)
        left = x
        for i, (option, key) in enumerate(zip(options, keys)):
            width = widths[i]
            hover, press = self.feedback(key)
            t = self.controls.switch_progress(("selection", key), i == index, self.now)
            inset = 2 * press
            top = y + 20 - 1.5*hover + inset
            tint = blend(blend(TRACK, "#d7e1e5", hover), SELECTED, t)
            self.rect(left+inset, top+2, width-2*inset, 52-2*inset,
                      QColor(52, 76, 92, round(32*t + 16*hover)), 15)
            self.rect(left+inset, top, width-2*inset, 52-2*inset,
                      blend(tint, TEXT, .12*press), 15, blend(tint, "#7996a8", t))
            self.setting_target(self.controls.targets, key, QRectF(left, y + 18, width, 56))
            self.text(round(left + width / 2), round(top + 26 - inset), option, 16,
                      blend(MUTED, TEXT, t), True, center=True)
            left += width + gap

    def setting_target(self, targets, key, rect):
        visible = self.p.transform().mapRect(rect).intersected(SETTINGS_VIEW)
        if not visible.isEmpty():
            targets[key] = visible

    def switch(self, y, key, title, enabled, hint=None, *, available=True):
        x, w = self.x, self.w
        if available:
            self.setting_target(self.controls.targets, key, QRectF(x, y - 36, w, 72))
        hover, press = self.feedback(key)
        self.rect(x-8, y-35, w+16, 70, blend(SURFACE, PALE, .6*hover+.4*press), 16)
        self.text(x, y, title, 17, TEXT if available else MUTED, True)
        if hint:
            cx = x + w - 94
            self.setting_target(self.controls.info, key, QRectF(cx - 24, y - 24, 48, 48))
            hovered = (self.controls.pinned or self.controls.hovered) == key
            self.rect(cx - 13, y - 13, 26, 26, ACCENT if hovered else TRACK, 13)
            self.text(cx, y - 1, "i", 16, SURFACE if hovered else MUTED, True, center=True)
            if hovered:
                self.tooltip = (self.p.transform().map(QPointF(x, y)).y(), hint)
        t = self.controls.switch_progress(key, enabled, self.now)
        tint = blend("#a5afb5", "#66897c", t)
        self.rect(x + w - 54, y - 16, 54, 32, tint, 16)
        self.rect(x + w - 50 + 22*t, y - 12, 24, 24, SURFACE, 12)

    def settings(self, hand, smoothing, joystick, lighting, popup, secondary_mode, preferred_hand=None):
        self.rect(self.x, 103, self.w, 56, TRACK, 17)
        settings = self.controls.tab == "settings"
        t = self.controls.switch_progress("tab", settings, self.now)
        self.rect(self.x + 4 + 250*t, 107, 242-150*t, 48, SURFACE, 14, LINE)
        for key, left, width in (("customize", self.x, 250), ("settings", self.x+250, 100)):
            self.controls.targets[key] = QRectF(left, 103, width, 56)
            hover, press = self.feedback(key)
            color = blend(ACCENT if self.controls.tab == key else MUTED, TEXT, hover)
            y = round(131 + 2*press - hover)
            if key == "customize":
                self.text(left + width//2, y, "Customize", 18, color, True, center=True)
            else:
                self.icon(left + width//2, y, "gear", color)

        scroll = self.controls.scroll
        self.p.save()
        self.p.setClipRect(SETTINGS_VIEW)
        if not settings:
            selected = hand or preferred_hand
            self.choice(185, "Primary hand", ("Left", "Right"), "lr",
                        -1 if selected is None else int(selected == "RIGHT"))
            self.choice(280, "Secondary hand input", ("Off", "Both", "Secondary only"),
                        "789", secondary_mode, (82, 96, 156))
            self.choice(375, "Sensitivity", ("Low", "Normal", "High"), "456", joystick.sensitivity)
            self.choice(470, "Smoothing", ("Off", "Less", "More"), "123",
                        SMOOTHING_LEVELS.index(smoothing))
            self.choice(565, "Maximum speed", ("Normal", "Fast"), "nf", int(joystick.fast))
        else:
            self.p.translate(0, -scroll)
            self.section(187, "Motion and gestures")
            self.feature_switches(joystick, lighting, popup, hand)
            self.p.translate(0, GENERAL_OFFSET)
            self.section(127, "General")
            self.general_settings()
        self.p.restore()

        if settings:
            top = SETTINGS_VIEW.top() + scroll * BAR_TRAVEL / MAX_SCROLL
            self.rect(1097, SETTINGS_VIEW.top()+6, 5, SETTINGS_VIEW.height()-12, TRACK, 2.5)
            self.rect(1097, top+6, 5, BAR_HEIGHT-12, "#9eafb7", 2.5)
        if self.controls.save_error:
            self.text(742, 674, "Could not save preference", 14, TEXT)
        self.text(1040, 674, f"{APP_NAME}  v{VERSION}", 14, MUTED, center=True)
        if self.tooltip:
            y, hint = self.tooltip
            top = y + 32 if y < 308 else y - 134
            self.rect(self.x - 4, top, self.w + 8, 102, TEXT, 12)
            self.text(self.x + 10, top + 12, hint, 15, SURFACE, width=self.w - 20)

    def section(self, y, title):
        self.text(self.x, y, title, 20, ACCENT, True)

    def general_settings(self):
        prefs = self.controls.preferences
        for y in (248, 332, 416, 500):
            self.rect(self.x, y, self.w, 1, LINE)
        self.switch(206, "launch", "Launch at startup", prefs.launch, available=sys.platform == "win32")
        self.switch(290, "minimized", "Start minimized", prefs.minimized)
        self.switch(374, "tray", "Close to system tray", prefs.tray and self.controls.tray_available,
                    "Keep tracking when you close the window. Use Quit from the tray to exit."
                    if self.controls.tray_available else "The system tray is unavailable.",
                    available=self.controls.tray_available)
        self.switch(458, "camera", "Camera on launch", prefs.camera)
        self.switch(542, "animate", "GUI animations", prefs.animate)
        buttons = (("cancel", "Cancel"), ("confirm", "Reset all")) if self.controls.confirm_reset else (
            ("reset", "Restore defaults"),)
        width = (self.w - 12 * (len(buttons) - 1)) // len(buttons)
        for index, (key, label) in enumerate(buttons):
            left = self.x + index * (width + 12)
            self.setting_target(self.controls.targets, key, QRectF(left, 588, width, 52))
            hover, press = self.feedback(key)
            base = "#efdfdd" if key == "confirm" else TRACK
            self.rect(left, 588, width, 52, blend(base, TEXT, .06*hover + .08*press), 14, LINE)
            self.text(left + width//2, round(614 + press*2), label, 16, TEXT, True, center=True)

    def feature_switches(self, joystick, lighting, popup, hand):
        for y in (273, 345, 417, 489, 561, 640):
            self.rect(self.x, y, self.w, 1, LINE)
        self.switch(237, "m", "Hybrid motion", joystick.hybrid,
                    "Move a little to aim, or push farther to keep moving. Turn off for joystick control only.")
        self.switch(309, "a", "Precision assist", joystick.precision_assist,
                    "Reduce small shakes and slow the pointer for fine adjustments in Hybrid mode.")
        self.switch(381, "d", "Direction assist", joystick.directional,
                    "Help the pointer move straight across or up and down.")
        self.switch(453, "e", "Auto lighting", lighting)
        self.switch(525, "j", "Right click", self.controls.preferences.right_click,
                    "Keep only your index finger straight until the pointer ring fills.")
        self.switch(597, "b", "Screen popup", popup and hand is not None,
                    "Show your open palm to start. Tap to switch between Normal and Large. Drag to move."
                    if hand else "Turn hand input on to use the screen popup.",
                    available=hand is not None)
        self.switch(683, "high_contrast", "High contrast cursor", self.controls.preferences.high_contrast)

    def header(self, preview, details, guide, shortcuts, enabled):
        start = 24
        if preview:
            self.rect(24, 24, 132, 36, PALE, 16)
            self.text(90, 42, "Preview only", 16, ACCENT, True, center=True)
            start = 176
        step = (948 - start) // 4
        width = step - 20
        self.rect(938, 26, 1, 32, LINE)
        self.button(start, width, "g", "Back" if guide else "Info", guide)
        self.button(start + step, width, "k", "Back" if shortcuts else "Shortcuts", shortcuts)
        self.button(start + 2*step, width, "i", "Details", details and not (guide or shortcuts))
        self.button(start + 3*step, width, "c", "Center")
        self.button(956, 140, "o", "Off" if enabled else "On",
                    fill="#eac5c3" if enabled else "#bed9cc")




def draw_debug_view(frame, hands, selected_hand, joystick, action, *,
                    preview=False, auto_lighting=False, pointer=None,
                    smoothing=SMOOTHING, fps=0, tracking_ms=0,
                    controls=None, details=False, guide=False, shortcuts=False, popup=True,
                    secondary_mode=SecondaryMode.OFF, preferred_hand=None):
    global _app
    if _app is None:
        _app = QGuiApplication.instance() or QGuiApplication([])

    canvas = dashboard_background().copy()
    image = QImage(canvas.data, WIDTH, HEIGHT, canvas.strides[0], QImage.Format_BGR888)
    with QPainter(image) as painter:
        painter.setRenderHint(QPainter.Antialiasing)
        ui = Panel(painter, controls or Controls())
        starting = action == "STARTING CAMERA"
        ui.header(preview, details, guide, shortcuts, selected_hand is not None or starting)
        ui.settings(selected_hand, smoothing, joystick, auto_lighting, popup, secondary_mode, preferred_hand)
        if shortcuts:
            draw_shortcuts(ui)
            return canvas
        if guide:
            draw_guide(ui, joystick.hybrid, selected_hand, secondary_mode, popup, preview)
            return canvas
        if selected_hand is None:
            title, hint = {
                "STARTING CAMERA": ("Starting camera…", None),
                "CLOSING CAMERA": ("Turning camera off…", "Waiting for the camera to disconnect."),
                "CAMERA UNAVAILABLE": ("Camera unavailable", "Select On to try again."),
                "TRACKING ERROR": ("Hand tracking unavailable", "Check the hand model and select On to retry."),
            }.get(action, ("Camera off", "Press O to resume."))
            ui.rect(24, 94, 672, 552, TRACK, 16)
            if starting and ui.controls.preferences.animate:
                ring = QRectF(345, 311, 30, 30)
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(SELECTED), 3))
                painter.drawEllipse(ring)
                painter.setPen(QPen(QColor(ACCENT), 3, Qt.SolidLine, Qt.RoundCap))
                painter.drawArc(ring, -round((ui.now % 1) * 5760), 105 * 16)
            else:
                ui.icon(360, 326, "o", MUTED)
            ui.text(360, 367, title, 24, TEXT, True, center=True)
            if hint:
                ui.text(360, 406, hint, 17, MUTED, center=True)
            return canvas
        draw_preview(ui, frame, details)
        if not details:
            return canvas
        active = next((h for h in hands if h[0] == selected_hand), None)
        title = {
            "INPUT BLOCKED": "Touch blocked",
            "PEACE": "Paused", "STOPPED": "Ready to press", "CLOSING": "Pointer locked",
            "PRESSED": "Pressed", "DRAGGING": "Drag or scroll", "OPEN PALM": "Palm detected",
            "SECONDARY PRESS": "Left hand press" if selected_hand == "RIGHT" else "Right hand press",
            "TURN PALM": "Palm angled", "SETTLING": "Getting ready",
            "POINT HOLD": "Hold to click", "RIGHT CLICK": "Right click",
        }.get(action, "Paused" if active else "Waiting for hand")
        draw_status(ui, joystick, selected_hand, title, active)
        draw_details(ui, hands, selected_hand, joystick, pointer, fps, tracking_ms, secondary_mode)
    return canvas


def draw_preview(ui, frame, details):
    # Preserve the entire camera field, including the edges of wide feeds.
    h, w = frame.shape[:2]
    width, height = (432, 288) if details else (672, 552)
    scale = min(width / w, height / h)
    dw, dh = round(w * scale), round(h * scale)
    preview = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    image = QImage(preview.data, dw, dh, preview.strides[0], QImage.Format_BGR888)
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(24, 94, width, height), 16, 16)
    ui.p.save()
    ui.p.setClipPath(clip)
    ui.rect(24, 94, width, height, "#e1e6e8")
    if ui.controls.preferences.animate and ui.controls.preview_started is not None:
        t = min(1., max(0., (ui.now - ui.controls.preview_started) / .25))
        ui.p.setOpacity(t*t*(3-2*t))
        if t >= 1:
            ui.controls.preview_started = None
    ui.p.drawImage(24 + (width - dw) // 2, 94 + (height - dh) // 2, image)
    ui.p.restore()


def movement_label(stick):
    if stick.paused or stick.origin is None:
        return "Paused"
    if stick.brake_remaining:
        return "Stopping"
    if not any(stick.velocity):
        return "Still"
    if stick.at_limit:
        return "At the limit"
    return "Fine control" if stick.hybrid and stick.blend < .5 else "Continuous"


def draw_status(ui, stick, hand, title, active):
    color = ACCENT if active else MUTED
    ui.rect(472, 94, 224, 288, "#edf0f0", 16)
    x, y, mx, my = 490, 154, 490, 276
    ui.rect(490, 238, 188, 1, LINE)
    ui.rect(x, y - 5, 10, 10, color, 5)
    ui.text(x + 18, y, f"{hand.title()} hand" if hand else "No active hand", 15, color, True)
    ui.text(x, y + 32, title, 21, TEXT, True)
    ui.text(mx, my, "Movement", 15, MUTED)
    ui.text(mx, my + 32, movement_label(stick), 17, TEXT, True)
    draw_joystick(ui, stick, 638, my + 16)


def draw_joystick(ui, stick, x, y):
    r = 32
    ui.rect(x-r, y-r, 2*r, 2*r, SURFACE, r, "#c1cbd0")
    ui.rect(x-r, y, 2*r, 1, LINE)
    ui.rect(x, y-r, 1, 2*r, LINE)
    dx, dy = stick.displacement
    scale = r / max(stick.FULL_SPEED_DISTANCE, math.hypot(dx, dy))
    px, py = x + dx * scale, y + dy * scale
    color = "#866e93" if stick.travel_color >= .5 else ACCENT
    ui.p.setPen(QPen(QColor(color), 2))
    ui.p.drawLine(QPointF(x, y), QPointF(px, py))
    ui.rect(px - 6, py - 6, 12, 12, color, 6)


def draw_shortcuts(ui):
    ui.text(32, 119, "Keyboard shortcuts", 26, TEXT, True)
    groups = (
        ("Hand input and navigation", (
            ("lr", "Primary hand", "Left / Right"),
            ("789", "Secondary hand input", "Off / Both / Secondary only"),
            ("o", "Camera on or off", ""),
            ("c", "Center pointer", ""),
            ("g", "Info", ""),
            ("k", "Shortcuts", ""),
            ("i", "Details", ""),
            (("Esc",), "Back to camera", ""),
            ("q", "Quit", ""),
        )),
        ("Customize and settings", (
            ("456", "Sensitivity", "Low / Normal / High"),
            ("123", "Smoothing", "Off / Less / More"),
            ("nf", "Maximum speed", "Normal / Fast"),
            ("m", "Hybrid motion", ""),
            ("a", "Precision assist", ""),
            ("d", "Direction assist", ""),
            ("e", "Auto lighting", ""),
            ("j", "Right click", ""),
            ("b", "Screen popup", ""),
        )),
    )
    for column, (heading, rows) in enumerate(groups):
        x = 24 + 344 * column
        ui.rect(x, 158, 328, 488, "#edf0f0", 16)
        ui.text(x + 18, 188, heading, 18, TEXT, True)
        top = 208
        for keys, label, options in rows:
            height = 62 if options else 42
            y = top + height // 2
            ui.text(x + 18, y - 10 if options else y, label, 16)
            if options:
                ui.text(x + 18, y + 11, options, 14, MUTED)
            for i, key in enumerate(reversed(keys)):
                ui.keycap(x + 278 - i * 38, y, key)
            top += height


@lru_cache(maxsize=2)
def guide_model(side):
    from aircursor.ui.hand_model import HandModel
    return HandModel(side)


@lru_cache(maxsize=28)
def guide_pose(side, pose):
    """Use the popup rig with synthetic landmarks, independent of camera input."""
    model = guide_model(side)
    points = model.rest[model.JOINTS] @ model.palm.T
    # Negative steps form the V sign. Positive steps close the fist.
    curl = min(1, abs(pose) / 6)
    points[3:5, 0] *= 1 - curl
    for i, root in enumerate((5, 9, 13, 17)):
        angle = (16, -7, -5, -13)[i] if pose < 0 else (9, 2, -5, -13)[i]
        bend = 0 if (pose < 0 and i < 2) or (pose == 7 and i == 0) else curl
        v = np.array([math.sin(math.radians(angle)) * (1-bend),
                      1 - 1.45*bend, math.sin(bend * 2)])
        points[root+1:root+4] = points[root] + np.cumsum(model.lengths[i+1] * v, axis=0)
    pixels = model.render(points @ model.idle_frame, 240)
    return QImage(pixels.data, 240, 240, QImage.Format_RGBA8888_Premultiplied).copy()


def draw_guide(ui, hybrid, hand, secondary_mode, popup, preview):
    c = ui.controls
    lesson = c.lesson
    primary = hand.lower() if hand else "primary"
    other = {"LEFT": "right", "RIGHT": "left"}.get(hand, "secondary")
    side = (hand or "RIGHT").lower()
    pressing = ("your " + primary + " hand", "either hand", "your " + other + " hand")[secondary_mode]
    press_side = other if hand and secondary_mode == SecondaryMode.ONLY else side
    start = ("Hold your open palm toward the camera until the pointer appears."
             if hand else "Select On, then hold your open palm toward the camera until the pointer appears.")
    if popup and hand:
        start += " The dark popup lights up when you’re ready."
    move = ("Move a little to aim. Reach farther and hold to keep moving. Bring your hand back to slow down."
            if hybrid else "Move away from your starting point to steer. The farther you reach, the faster you go. Return to stop.")
    hold = (f"Move your closed {primary} fist.",
            f"Keep either fist closed and move your {primary} hand.",
            f"Hold your {other} fist closed and move your open {primary} palm.")[secondary_mode]
    lessons = (
        ("Start", f"Show your {primary} palm" if hand else "Turn on hand input", start),
        ("Move", f"Steer with your {primary} hand", move),
        ("Pause", "Make a V to pause", f"Raise your {primary} index and middle fingers. Open your palm to resume. For a quick stop at speed, flick back."),
        ("Tap", "Close, then release", f"Aim at the target and hold still. Make a fist with {pressing} to press. Open it again to release."),
        ("Drag", "Move a window", f"Aim at the title bar. {hold} Open the fist to let go."),
        ("Scroll", "Slide the page", f"Aim at the page. {hold} Move up to see more below, or down to go back."),
        ("Right click", "Point and hold",
         f"Point with {pressing}. Keep only the index finger straight until the ring fills. Open your hand to reset."
         if c.preferences.right_click else "Turn on Right click in Settings, then keep only your index finger straight until the ring fills."),
    )
    ui.text(32, 119, "Gesture guide", 26, TEXT, True)
    if preview:
        ui.text(256, 120, "Preview only · Gestures won’t control your desktop.", 16, MUTED)

    ui.rect(24, 152, 672, 256, "#2e414b", 22)
    ui.rect(48, 172, 216, 216, "#394f5a", 108, "#526873")
    ui.rect(67, 191, 178, 178, "#425a65", 89)
    _, title, hint = lessons[lesson]
    ui.text(288, 204, f"0{lesson+1}   /   {len(lessons):02}     {lessons[lesson][0].upper()}", 14, "#b4d1ce", True)
    ui.text(288, 245, title, 24, SURFACE, True)
    ui.text(288, 272, hint, 17, "#e2eaec", width=382)

    phase = (ui.now - c.lesson_started) * math.pi * .8
    wave = math.sin(phase)
    two_hands = secondary_mode == SecondaryMode.ONLY
    def illustration(index, x, y, size, animate=False):
        pose = (0, 0, -6, 6, 6, 6, 7)[index]
        model_side = press_side if index >= 3 else side
        if animate and two_hands and index in (4, 5):
            # The secondary fist stays still while the primary palm steers.
            direction = 1 if side == "right" else -1
            ui.p.drawImage(QRectF(x - direction*50 - 51, y-51, 102, 102),
                           guide_pose(press_side, 6))
            x += direction*47
            size, pose, model_side = 115, 0, side
        if animate and c.preferences.animate:
            if index in (1, 4):
                x += (13 if two_hands and index == 4 else 26) * wave
            elif index == 5:
                y += 26 * wave
            elif index in (2, 3):
                pose = round(6 * min(1, max(0, .5 - math.cos(phase))))
                if index == 2:
                    pose = -pose
            elif index == 0:
                size += 4 * wave
        ui.p.drawImage(QRectF(x-size/2, y-size/2, size, size),
                       guide_pose(model_side, pose))

    ui.p.setRenderHint(QPainter.SmoothPixmapTransform)
    illustration(lesson, 156, 280, 192, True)
    if lesson == 6 and c.preferences.animate:
        ui.p.save()
        ui.p.translate(156, 280)
        elapsed = (ui.now - c.lesson_started) % (PointHold.DURATION + .6)
        paint_hold_ring(ui.p, min(1, elapsed / PointHold.DURATION), 103, c.preferences.high_contrast)
        ui.p.restore()
    ui.text(32, 438, "Select a gesture to see how it works", 16, MUTED)
    for i, (name, _, _) in enumerate(lessons):
        width = 216 if i < 3 else 159
        x, y = (24 + i*228, 462) if i < 3 else (24 + (i-3)*171, 558)
        key = i + 1
        c.targets[key] = QRectF(x, y, width, 84)
        hover, press = ui.feedback(key)
        selected = c.switch_progress(("lesson", key), i == lesson, ui.now)
        tint = blend("#e9eeef", "#c2d9d6", selected)
        tint = blend(tint, ACCENT, .07*hover + .08*press)
        y += round(2*press - hover)
        ui.rect(x, y, width, 84, tint, 16, "#88aaa6" if i == lesson else None)
        ui.rect(x+9, y+15, 54, 54, "#526873", 27)
        illustration(i, x+36, y+42, 52)
        if i in (1, 4, 5):
            ui.p.save()
            ui.p.translate(x+54, y+61)
            ui.rect(-11, -11, 22, 22, ACCENT, 11, tint)
            if i == 5:
                ui.p.rotate(90)
            ui.p.setPen(QPen(QColor(SURFACE), 1.4))
            ui.p.drawLine(-6, 0, 6, 0)
            for sign in (-1, 1):
                ui.p.drawLine(sign*6, 0, sign*3, -3)
                ui.p.drawLine(sign*6, 0, sign*3, 3)
            ui.p.restore()
        ui.text(x+72, y+42, name, 16 if i >= 3 else 18, TEXT, True)
        if i == lesson:
            ui.rect(x+width-16, y+10, 6, 6, ACCENT, 3)


def draw_details(ui, hands, hand, joystick, pointer, fps, tracking_ms, secondary_mode):
    ui.text(24, 415, "Tracking details", 21, TEXT, True)
    speed = math.hypot(*joystick.velocity)
    metrics = (("Camera", f"{fps:.0f} frames/s" if fps else "Waiting"),
               ("Tracking delay", f"{tracking_ms:.0f} ms" if tracking_ms else "Waiting"),
               ("Pointer speed", f"{speed:.0f} pixels/s"),
               ("Screen position", f"{pointer[0]:.0f}, {pointer[1]:.0f}" if pointer is not None else "—"))
    for i, (label, value) in enumerate(metrics):
        x = 24 + 170 * i
        ui.rect(x, 438, 162, 64, "#e9edef", 10)
        ui.text(x + 12, 456, label, 14, MUTED)
        ui.text(x + 12, 482, value, 17, TEXT, True)
    hands = ui.controls.finger_stats(hands, ui.now)
    if not hands:
        ui.text(24, 574, "No hands detected", 16, MUTED)
        return
    names = ("Thumb", "Index", "Middle", "Ring", "Pinky")
    for i, name in enumerate(names):
        ui.text(276 + 94 * i, 528, name, 14, MUTED, True, center=True)
    for row, (side, fingers, recognized, confidence) in enumerate(
            sorted(hands, key=lambda h: h[0] != hand)[:2]):
        y = 560 + 54 * row
        pose = ("Peace" if peace_pose(fingers) else "Point" if point_pose(fingers) else "Open palm" if recognized
                else "Fist" if fist_pose(fingers)[0] else "No gesture")
        color = ACCENT if side == hand else MUTED
        ui.text(24, y, f"{side.title()}  ·  {pose}", 16, color, True)
        role = "Primary" if side == hand else "Secondary" if hand and secondary_mode else "Other"
        ui.text(24, y + 19, f"{role}  ·  Palm {confidence:.0%}", 13, MUTED)
        for col, name in enumerate(names):
            data = fingers[name.upper()]
            x = 276 + 94 * col
            ui.text(x, y, f"{data['openness']:.0f}%", 15, color, True, center=True)
            angles = f"{data['pip_angle']:.0f}°"
            if data["dip_angle"] is not None:
                angles += f" / {data['dip_angle']:.0f}°"
            ui.text(x, y + 19, angles, 13, MUTED, center=True)

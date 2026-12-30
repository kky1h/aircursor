"""Qt dashboard and notification-area controls, independent of camera frames."""
from collections import deque
import getpass
import os

import cv2
from PySide6.QtCore import Qt, QEventLoop
from PySide6.QtGui import QColor, QIcon, QImage, QPainter
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

from aircursor.paths import ASSETS
from aircursor.settings import APP_NAME, VERSION
from aircursor.ui.debug_ui import WIDTH, HEIGHT, SETTINGS_VIEW


def single_instance():
    name = f"{APP_NAME}-{getpass.getuser()}-{os.environ.get('SESSIONNAME', '')}"
    server = QLocalServer()
    server.setSocketOptions(QLocalServer.UserAccessOption)
    socket = QLocalSocket()
    socket.connectToServer(name)
    if socket.waitForConnected(200):
        socket.disconnectFromServer()
        return None
    if not server.listen(name):
        raise RuntimeError(server.errorString())
    return server


def app_icon():
    return QIcon(str(ASSETS / "icons" / "AirCursor.ico"))


class DesktopWindow(QWidget):
    def __init__(self, controls, server):
        super().__init__()
        self.controls = controls
        self.keys = deque()
        self.frame = None
        self.status = None
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(app_icon())
        self.camera_off_icon = QIcon(str(ASSETS / "icons" / "camera-off.ico"))
        self.setMouseTracking(True)
        area = self.screen().availableGeometry()
        scale = min(1., (area.width()-32)/WIDTH, (area.height()-64)/HEIGHT)
        self.setFixedSize(round(WIDTH*scale), round(HEIGHT*scale))
        self.tray = QSystemTrayIcon(self)
        self.menu = QMenu(self)
        self.menu.addAction("Open AirCursor", self.restore)
        self.camera_action = self.menu.addAction("Turn camera on", lambda: self.keys.append(ord("o")))
        self.menu.addSeparator()
        self.menu.addAction("Quit AirCursor", lambda: self.keys.append(ord("q")))
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self.activate_tray)
        controls.tray_available = QSystemTrayIcon.isSystemTrayAvailable()
        self.set_camera(False, False)
        if controls.tray_available:
            self.tray.show()
        if server is not None:
            self.server = server
            server.newConnection.connect(self.reopen)
        if not controls.preferences.minimized:
            self.show()
        elif not controls.tray_available:
            self.showMinimized()

    def reopen(self):
        while self.server.hasPendingConnections():
            self.server.nextPendingConnection().deleteLater()
        self.restore()

    def set_camera(self, wanted, active):
        if self.status == (wanted, active):
            return
        self.status = wanted, active
        self.tray.setIcon(self.windowIcon() if active else self.camera_off_icon)
        self.camera_action.setText("Turn camera off" if wanted else "Turn camera on")
        state = "Camera on" if active else "Starting camera" if wanted else "Camera off"
        self.tray.setToolTip(f"{APP_NAME} {VERSION} · {state}")
        if not active:
            self.frame = None
            self.update()

    def activate_tray(self, reason):
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.restore()

    def notify(self, message):
        if self.tray.isVisible():
            self.tray.showMessage(APP_NAME, message)
        else:
            self.restore()

    def restore(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event):
        if self.controls.preferences.tray and self.tray.isVisible() and self.tray.isSystemTrayAvailable():
            event.ignore()
            self.hide()
        else:
            self.keys.append(ord("q"))
            event.accept()

    def shutdown(self):
        self.tray.hide()
        self.hide()
        self.deleteLater()

    def poll(self):
        QApplication.processEvents()
        return self.keys.popleft() if self.keys else 255

    def wait_for_input(self):
        # Wake on tray, dashboard, or second-instance events, without a timer.
        if not self.keys and self.controls.pending is None:
            QApplication.instance().eventDispatcher().processEvents(
                QEventLoop.AllEvents | QEventLoop.WaitForMoreEvents)

    def background(self):
        return self.isMinimized() or not self.isVisible()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.keys.append(27)
        elif len(event.text()) == 1 and not event.isAutoRepeat():
            self.keys.append(ord(event.text().lower()))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.mouse(cv2.EVENT_LBUTTONDOWN, event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.mouse(cv2.EVENT_LBUTTONUP, event)

    def mouseMoveEvent(self, event):
        self.mouse(cv2.EVENT_MOUSEMOVE, event)

    def wheelEvent(self, event):
        pt = event.position()
        if SETTINGS_VIEW.contains(pt.x()*WIDTH/self.width(), pt.y()*HEIGHT/self.height()):
            delta = event.pixelDelta().y() or event.angleDelta().y() * .8
            self.controls.scroll_to(self.controls.scroll - delta)
            event.accept()
        else:
            event.ignore()

    def mouse(self, kind, event):
        pt = event.position()
        self.controls.mouse(kind, round(pt.x()*WIDTH/self.width()),
                            round(pt.y()*HEIGHT/self.height()), 0)

    def present(self, frame):
        self.frame = frame
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            if self.frame is None:
                painter.fillRect(self.rect(), QColor("#edf0f0"))
            else:
                painter.setRenderHint(QPainter.SmoothPixmapTransform)
                painter.drawImage(self.rect(), QImage(self.frame.data, WIDTH, HEIGHT,
                                                      self.frame.strides[0], QImage.Format_BGR888))

"""Build the Windows icons from the Glide artwork."""
from pathlib import Path
import struct

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtSvg import QSvgRenderer

ICONS = Path(__file__).resolve().parents[1] / "assets" / "icons"
SIZES = (16, 20, 24, 28, 32, 40, 48, 64, 96, 128, 256)


def render(svg, size, inactive):
    image = QImage(size * 4, size * 4, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    with QPainter(image) as painter:
        svg.render(painter)
        if inactive:
            painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
            painter.fillRect(image.rect(), QColor("#798694"))
            painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.scale(image.width() / 384, image.height() / 384)
            # The bar distinguishes camera-off even on a monochrome display.
            painter.setPen(QPen(QColor("#798694"), 38, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(54, 241, 198, 241)
    return image.scaled(size, size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)


def build(svg, filename, inactive=False):
    directory = bytearray(struct.pack("<HHH", 0, 1, len(SIZES)))
    pixels = bytearray()
    for size in SIZES:
        image = render(svg, size, inactive)
        assert image.pixelColor(size // 3, 7 * size // 8).alpha() > 0
        buffer = QBuffer()
        buffer.open(QIODevice.WriteOnly)
        if not image.save(buffer, "PNG"):
            raise RuntimeError("Could not encode icon")
        data = bytes(buffer.data())
        # ICO stores 256 as zero. Each directory entry occupies 16 bytes.
        offset = 6 + 16 * len(SIZES) + len(pixels)
        directory.extend(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0,
                                     1, 32, len(data), offset))
        pixels.extend(data)
    (ICONS / filename).write_bytes(directory + pixels)


if __name__ == "__main__":
    svg = QSvgRenderer(str(ICONS / "glide.svg"))
    build(svg, "AirCursor.ico")
    build(svg, "camera-off.ico", inactive=True)

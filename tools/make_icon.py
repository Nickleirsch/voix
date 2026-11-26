"""Generate assets/voix.ico and assets/voix.png.

Run with the project's venv:  venv\\Scripts\\python.exe tools\\make_icon.py
The .ico is written by hand with PNG-compressed entries (supported by Windows Vista+),
so no image library is needed beyond Qt.
"""
import os
import struct
import tempfile
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
SIZES = [16, 24, 32, 48, 64, 128, 256]

BG_TOP = QColor("#17202c")
BG_BOTTOM = QColor("#0a0e14")
WAVE = QColor("#5fb3ff")
CUT = QColor("#ff9f7a")

# relative bar heights, mirrored around the centre line; the middle bars are the "cut"
BARS = [0.22, 0.38, 0.62, 0.9, 0.55, 0.3, 0.7, 0.95, 0.6, 0.35, 0.2]
CUT_RANGE = range(4, 7)


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # rounded-square background with a vertical gradient
    r = size * 0.22
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, size, size), r, r)
    p.setClipPath(path)
    from PySide6.QtGui import QLinearGradient
    grad = QLinearGradient(0, 0, 0, size)
    grad.setColorAt(0.0, BG_TOP)
    grad.setColorAt(1.0, BG_BOTTOM)
    p.fillPath(path, grad)

    # the cut: a soft band behind the removed bars
    n = len(BARS)
    margin = size * 0.14
    usable = size - 2 * margin
    slot = usable / n
    bar_w = max(1.0, slot * 0.58)
    mid = size / 2
    cut_left = margin + slot * CUT_RANGE.start
    cut_right = margin + slot * (CUT_RANGE.stop)
    band = QColor(CUT)
    band.setAlpha(60)
    p.fillRect(QRectF(cut_left, 0, cut_right - cut_left, size), band)

    # bars, mirrored around the centre line
    for k, h in enumerate(BARS):
        x = margin + slot * k + (slot - bar_w) / 2
        half = (usable * 0.5) * h * 0.92
        color = CUT if k in CUT_RANGE else WAVE
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(QRectF(x, mid - half, bar_w, half * 2), bar_w / 2, bar_w / 2)

    p.setClipping(False)
    pen = QPen(QColor(255, 255, 255, 30), max(1.0, size / 128))
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(QRectF(0.5, 0.5, size - 1, size - 1), r, r)
    p.end()
    return img


def write_ico(path: Path, images: dict) -> None:
    """images: size -> path to a PNG file."""
    entries = []
    blobs = []
    for size in sorted(images):
        data = Path(images[size]).read_bytes()
        blobs.append(data)
        w = 0 if size >= 256 else size
        entries.append((w, w, data))
    header = struct.pack("<HHH", 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    directory = b""
    for (w, h, data) in entries:
        directory += struct.pack("<BBBBHHII", w, h, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    path.write_bytes(header + directory + b"".join(blobs))


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="voix_icon_"))
    pngs = {}
    for s in SIZES:
        f = tmp / f"icon_{s}.png"
        draw(s).save(str(f), "PNG")
        pngs[s] = f
    draw(256).save(str(ASSETS / "voix.png"), "PNG")
    write_ico(ASSETS / "voix.ico", pngs)
    print("wrote", ASSETS / "voix.ico", "and", ASSETS / "voix.png")


if __name__ == "__main__":
    main()

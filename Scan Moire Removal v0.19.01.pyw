"""Scan Moiré Removal, the whole program in one file. Double-click it to start.

It keeps its Python packages, logs and settings in Documents/Karpuzikov Tools/Scan Moire Removal
and installs the packages on the first start.
The parts of the program follow below as text; they are put together by build.py.
"""
import importlib.util
import os
import subprocess
import sys
from importlib.abc import InspectLoader, MetaPathFinder
from pathlib import Path

HERE = Path(__file__).resolve()
WINDOWS = os.name == "nt"
REQUIREMENTS = ['numpy>=2.0', 'scipy>=1.14', 'pillow>=11.0', 'PySide6>=6.8']
PARTS = {}

# ------------------------------------------------------------ descreen
PARTS['descreen'] = r'''"""Scan moiré removal: detects which pattern a scan has and applies the descreen made for it."""
__version__ = "0.19.1"
'''


# ------------------------------------------------------------ descreen.app
PARTS['descreen.app'] = r'''"""Desktop window (PySide6)."""
from __future__ import annotations

import re
import shutil
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame,
                               QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar,
                               QPushButton, QScrollArea, QSlider, QStackedWidget, QToolTip, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from . import __version__, card, engine, files, patterns, places, report, reverse

FILTER = "Scans (" + " ".join("*" + e for e in files.EXTENSIONS) + ")"
NAMES = {"original": "Original", "filter": "Filter", "reverse": "Reverse print"}
METHODS = {"filter": ("filter",), "reverse": ("reverse",), "both": ("filter", "reverse")}
DARK, PANEL, RAISED, TEXT, ACCENT = "#0f172a", "#1e293b", "#334155", "#cbd5e1", "#4f46e5"
STYLE = f"""
QMainWindow, QScrollArea, #panel {{ background: {PANEL}; border: none; }}
QWidget {{ color: {TEXT}; font-size: 13px; }}
QLabel {{ background: transparent; }}
QToolTip {{ background: {DARK}; color: {TEXT}; border: 1px solid {RAISED}; }}
#title {{ font-size: 21px; font-weight: 700; }}
#small {{ font-size: 12px; color: #94a3b8; }}
#step {{ font-size: 14px; font-weight: 700; }}
QPushButton {{ background: {RAISED}; border: 2px solid transparent; border-radius: 17px; padding: 0 14px; min-height: 30px;
    font-weight: 500; }}
QPushButton:hover {{ background: #475569; }}
QPushButton:focus, #choice QPushButton:focus {{ border-color: #818cf8; }}
QPushButton:pressed {{ background: {DARK}; }}
QPushButton:disabled {{ color: #64748b; background: #273449; }}
#run {{ background: {ACCENT}; color: white; font-weight: 600; }}
#run:hover {{ background: #4338ca; }}
#run:pressed {{ background: #312e81; }}
#run:focus {{ border-color: white; }}
#run:disabled {{ background: #312e81; color: #8b8fc7; }}
#icon {{ min-height: 24px; max-height: 24px; min-width: 24px; max-width: 24px; padding: 0; border-radius: 14px; }}
QCheckBox {{ spacing: 8px; padding: 2px; border: 2px solid transparent; border-radius: 6px; }}
QCheckBox:focus {{ border-color: #818cf8; }}
#choice {{ background: {DARK}; border-radius: 19px; }}
#choice QPushButton {{ background: transparent; border-radius: 15px; min-height: 26px; padding: 0 11px; }}
#choice QPushButton:hover:enabled {{ background: {PANEL}; }}
#choice QPushButton:checked {{ background: {RAISED}; color: white; }}
#choice QPushButton:disabled {{ color: #526079; }}
QSlider {{ min-height: 22px; }}
QSlider::groove:horizontal {{ height: 8px; border-radius: 4px; background: {RAISED}; }}
QSlider::sub-page:horizontal {{ border-radius: 4px; background: #64748b; }}
QSlider::handle:horizontal {{ width: 18px; margin: -5px 0; border-radius: 9px; background: {TEXT}; }}
QSlider::handle:horizontal:focus {{ background: white; border: 3px solid #818cf8; }}
QTreeWidget {{ background: {DARK}; alternate-background-color: #131d33; border: none; font-size: 13px; }}
QTreeWidget:focus {{ border: 2px solid #818cf8; }}
QTreeWidget::item {{ padding: 6px 8px; }}
QTreeWidget::item:selected {{ background: {RAISED}; color: white; }}
QHeaderView::section {{ background: {DARK}; color: #94a3b8; border: none; padding: 10px 8px; }}
QProgressBar {{ height: 8px; border: none; border-radius: 4px; background: {DARK}; }}
QProgressBar::chunk {{ border-radius: 4px; background: #6366f1; }}
QScrollBar:vertical {{ width: 8px; background: transparent; }}
QScrollBar::handle:vertical {{ background: {RAISED}; border-radius: 4px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QMenu {{ background: {PANEL}; border: 1px solid {RAISED}; padding: 4px; }}
QMenu::item {{ padding: 6px 16px; border-radius: 4px; }}
QMenu::item:selected {{ background: {RAISED}; color: white; }}
QMessageBox {{ background: {PANEL}; }}
"""


def to_qimage(scan: files.Scan) -> QImage:
    pixels = scan.pixels
    if pixels.dtype == np.uint16:
        pixels = (pixels // 257).astype(np.uint8)
    if scan.mode == "CMYK":
        from PIL import Image
        pixels = np.asarray(Image.fromarray(pixels, "CMYK").convert("RGB"))
    pixels = np.ascontiguousarray(pixels)
    h, w, c = pixels.shape
    kind = QImage.Format_Grayscale8 if c == 1 else QImage.Format_RGB888
    return QImage(pixels.data, w, h, w * c, kind).copy()


def logo(size: int) -> QPixmap:
    """Print dots on the left turn into an even colour on the right."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    outline = QPainterPath()
    outline.addRoundedRect(QRectF(0, 0, size, size), size * .2, size * .2)
    painter.setClipPath(outline)
    painter.fillRect(0, 0, size, size, QColor("#e0e7ff"))
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor("#6366f1"))
    step = size / 7
    for row in range(8):
        for column in range(5):
            painter.drawEllipse(QPointF((column + row % 2 / 2) * step, row * step), step * .36, step * .36)
    painter.fillRect(QRectF(size / 2, 0, size / 2, size), QColor("#818cf8"))
    painter.fillRect(QRectF(size / 2 - size * .02, 0, size * .04, size), Qt.white)
    painter.end()
    return pixmap


class Choice(QFrame):
    """A row of buttons of which one is chosen."""
    chosen = Signal(str)

    def __init__(self, options: dict[str, str], parent=None):
        super().__init__(parent)
        self.setObjectName("choice")
        self.setAttribute(Qt.WA_StyledBackground)
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 4, 4, 4)
        row.setSpacing(2)
        self.group, self.buttons = QButtonGroup(self), {}
        for key, text in options.items():
            button = QPushButton(text)
            button.setCheckable(True)
            button.clicked.connect(lambda _=False, key=key: self.chosen.emit(key))
            self.group.addButton(button)
            self.buttons[key] = button
            row.addWidget(button)
        next(iter(self.buttons.values())).setChecked(True)

    def value(self) -> str:
        return next(key for key, button in self.buttons.items() if button.isChecked())

    def choose(self, key: str):
        self.buttons[key].setChecked(True)


class CompareView(QWidget):
    """Two pictures of the same scan, one on each side of a line. The line goes where you click.

    Keys: arrows move the line, with Shift the picture; + and - zoom; 0 fits the window, 1 is 100%.
    """
    HELP = ("Click or drag: move the line\nRight button: move the picture\nWheel: zoom\n"
            "Double-click: 100% or fit\nKeys: arrows, Shift and arrows, +, -, 0, 1")

    def __init__(self):
        super().__init__()
        self.setMinimumSize(560, 360)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Picture, before and after")
        self.setAccessibleDescription(self.HELP)
        self.images: dict[str, QImage] = {}
        self.working = ""               # what is being done right now, shown where its result will appear
        self.split = 0.5
        self.zoom = 0.0  # 0 fits the window
        self.centre = QPointF(0.5, 0.5)
        self._drag = None
        self._scaled: dict = {}
        self.sides = Choice(NAMES, self), Choice(NAMES, self)
        for side, name in zip(self.sides, ("Left of the line", "Right of the line")):
            side.setAccessibleName(name)
            side.chosen.connect(self.update)
            side.setToolTip("What to show on this side of the line")
            side.hide()

    def tell(self, working: str):
        if working != self.working:
            self.working = working
            self.update()

    def clear(self):
        """Nothing of an earlier scan stays on screen while another one is read."""
        self.images = {}
        self._scaled.clear()
        for side in self.sides:
            side.hide()
        self.update()

    def event(self, event):
        if event.type() == QEvent.ToolTip:
            middle = QPointF(self.split * self.width(), self.height() / 2)
            away = QPointF(event.pos()) - middle
            if len(self.images) > 1 and max(abs(away.x()), abs(away.y())) < 24:
                QToolTip.showText(event.globalPos(), self.HELP, self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        key, step = event.key(), {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1),
                                  Qt.Key_Down: (0, 1)}.get(event.key())
        if not self.images or not (step or key in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus, Qt.Key_0, Qt.Key_1)):
            super().keyPressEvent(event)
        elif step and event.modifiers() & Qt.ShiftModifier:
            scale, image = self._scale(), self.images["original"]
            self.centre = QPointF(min(1, max(0, self.centre.x() + step[0] * 60 / (image.width() * scale))),
                                  min(1, max(0, self.centre.y() + step[1] * 60 / (image.height() * scale))))
        elif step:
            self._move_line(self.split * self.width() + step[0] * self.width() / 50)
        elif key in (Qt.Key_0, Qt.Key_1):
            self.zoom = float(key == Qt.Key_1)
        else:
            self.zoom = min(16.0, max(0.05, self._scale() * (0.8 if key == Qt.Key_Minus else 1.25)))
        self.update()

    def _paint_working(self, painter):
        painter.setClipping(False)
        if self.hasFocus():
            painter.setPen(QPen(QColor("#818cf8"), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(self.rect().adjusted(1, 1, -1, -1))
        if not self.working:
            return
        room = painter.fontMetrics().horizontalAdvance(self.working) + 36
        pill = QRectF((self.width() - room) / 2, self.height() - 54, room, 34)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(15, 23, 42, 225))
        painter.drawRoundedRect(pill, 17, 17)
        painter.setPen(Qt.white)
        painter.drawText(pill, Qt.AlignCenter, self.working)

    def show_scan(self, image: QImage):
        self.images = {"original": image}
        self._scaled.clear()
        self.zoom, self.centre, self.split = 0.0, QPointF(0.5, 0.5), 0.5
        self._sides_changed("original", "original")

    def set_result(self, method: str, image: QImage):
        """Add or replace a result. A new one is put beside the most useful other picture."""
        self._scaled.pop(method, None)
        known = method in self.images
        self.images[method] = image
        if known:
            self.update()
        elif "filter" in self.images and "reverse" in self.images:
            self._sides_changed("filter", "reverse")
        else:
            self._sides_changed("original", method)

    def _sides_changed(self, left: str, right: str):
        for side, key in zip(self.sides, (left, right)):
            for name, button in side.buttons.items():
                button.setEnabled(name in self.images)
            side.choose(key)
            side.setVisible(len(self.images) > 1)
            side.adjustSize()
        self.resizeEvent(None)
        self.update()

    def resizeEvent(self, _event):
        left, right = self.sides
        left.move(14, 14)
        right.move(self.width() - right.width() - 14, 14 if self.width() > left.width() + right.width() + 42
                   else 22 + left.height())

    def _scale(self) -> float:
        """Image pixels to widget units."""
        image = self.images["original"]
        return self.zoom or min(self.width() / image.width(), self.height() / image.height(), 1.0)

    def _origin(self, scale: float) -> QPointF:
        def place(view, size, centre):
            if size <= view:
                return (view - size) / 2
            return min(0.0, max(view - size, view / 2 - centre * size))
        image = self.images["original"]
        return QPointF(place(self.width(), image.width() * scale, self.centre.x()),
                       place(self.height(), image.height() * scale, self.centre.y()))

    def _reduced(self, name: str, scale: float) -> QImage:
        # Skipping pixels when zoomed out would put false moiré on screen, so
        # reduced views are properly averaged.
        width = max(1, round(self.images[name].width() * scale * self.devicePixelRatioF()))
        cached = self._scaled.get(name)
        if cached is None or cached.width() != width:
            cached = self.images[name].scaledToWidth(width, Qt.SmoothTransformation)
            self._scaled[name] = cached
        return cached

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(DARK))
        if not self.images:
            painter.setPen(QColor("#94a3b8"))
            if not self.working:
                painter.drawText(self.rect(), Qt.AlignCenter, "Drop scans or folders here")
            self._paint_working(painter)
            return
        scale = self._scale()
        origin = self._origin(scale)
        image = self.images["original"]
        line, height = self.split * self.width(), self.height()
        left, right = (side.value() for side in self.sides)
        for name, clip in ((left, QRectF(0, 0, line, height)), (right, QRectF(line, 0, self.width() - line, height))):
            painter.setClipRect(clip)
            target = QRectF(origin.x(), origin.y(), image.width() * scale, image.height() * scale)
            small = scale * self.devicePixelRatioF() < 1
            painter.drawImage(target, self._reduced(name, scale) if small else self.images[name])
        painter.setClipping(False)
        if len(self.images) > 1:
            painter.setPen(QPen(Qt.white, 2))
            painter.drawLine(QPointF(line, 0), QPointF(line, height))
            painter.setBrush(QColor(15, 23, 42, 120))
            painter.drawEllipse(QPointF(line, height / 2), 20, 20)
            painter.setPen(Qt.NoPen)
            painter.setBrush(Qt.white)
            for way in (-1, 1):
                painter.drawPolygon(QPolygonF([QPointF(line + way * x, height / 2 + y)
                                               for x, y in ((4, -6), (12, 0), (4, 6))]))
        self._paint_working(painter)

    def wheelEvent(self, event):
        if not self.images:
            return
        old = self._scale()
        new = min(16.0, max(0.05, old * 1.25 ** (event.angleDelta().y() / 120)))
        at, origin, image = event.position(), self._origin(old), self.images["original"]
        px, py = (at.x() - origin.x()) / old, (at.y() - origin.y()) / old
        self.zoom = new
        self.centre = QPointF((px + (self.width() / 2 - at.x()) / new) / image.width(),
                              (py + (self.height() / 2 - at.y()) / new) / image.height())
        self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.zoom = 0.0 if self.zoom else 1.0
            self.update()

    def _move_line(self, x: float):
        self.split = min(1.0, max(0.0, x / self.width()))
        self.update()

    def mousePressEvent(self, event):
        if not self.images:
            return
        if event.button() == Qt.LeftButton and len(self.images) > 1:
            self._drag = ("line", event.position(), None)
            self._move_line(event.position().x())
        else:                       # another button, or nothing to compare yet
            self._drag = ("move", event.position(), QPointF(self.centre))
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return
        kind, start, centre = self._drag
        at = event.position()
        if kind == "line":
            self._move_line(at.x())
            return
        scale, image = self._scale(), self.images["original"]
        self.centre = QPointF(min(1, max(0, centre.x() - (at.x() - start.x()) / (image.width() * scale))),
                              min(1, max(0, centre.y() - (at.y() - start.y()) / (image.height() * scale))))
        self.update()

    def mouseReleaseEvent(self, _event):
        self._drag = None
        self.unsetCursor()


class Job(QThread):
    """Always works on complete scans: looks at one scan, cleans it, or cleans a list of files."""
    progress = Signal(float, str)
    opened = Signal(object, object, object)
    cleaned = Signal(str, object, float)
    finished_scan = Signal()
    item = Signal(int, str)                     # a scan of the list and its new state
    finished_batch = Signal(int, int, int, int)
    failed = Signal(str)

    def __init__(self, parent: QObject, settings: engine.Settings | None = None, methods=(), force: bool = False,
                 scan=None, pattern=None, path: Path | None = None, batch: list[tuple[Path, Path]] | None = None,
                 unsaved: bool = False):
        super().__init__(parent)
        self.settings, self.methods, self.force = settings, methods, force
        self.scan, self.pattern, self.path = scan, pattern, path
        self.batch = batch              # scans, each with the folder for its results
        self.unsaved = unsaved          # those folders only keep the results until the person saves them
        self.made: dict[int, list[Path]] = {}       # the files of each scan of the batch
        self.log = places.Log("open" if batch is None and scan is None else "run")

    def end(self, note: str = ""):
        """Waits for the work to end and closes its log."""
        self.wait()
        if note:
            self.log.write(note)
        self.log.close()
        self.deleteLater()

    def _clean(self, scan, pattern, label, start=0.0, share=1.0, item=None):
        """Gives (method, result, seconds) for each chosen method, and each result once."""
        chosen = {m: replace(self.settings, method=m) for m in self.methods}
        used = list(dict.fromkeys(engine.method_used(pattern, s, self.force) for s in chosen.values()))
        weights = [1 if m == "filter" else 20 for m in used]
        for n, method in enumerate(used):
            first, part = sum(weights[:n]) / sum(weights), weights[n] / sum(weights)

            def tell(done):
                if self.isInterruptionRequested():
                    raise engine.Cancelled
                self.progress.emit(start + share * (first + part * done), f"{label}{NAMES[method]}…")
            began = time.perf_counter()
            if item is not None:
                self.item.emit(item, f"{NAMES[method]}…")
            tell(0.0)
            result = engine.process(scan.pixels, pattern, replace(self.settings, method=method), self.force, tell)
            seconds = time.perf_counter() - began
            where = reverse.device_name() if method == "reverse" else "graphics card" if card.used else "processor"
            self.log.write("  nothing to remove" if result is scan.pixels else
                           f"  {NAMES[method]} took {seconds:.1f} s on the {where}")
            yield method, result, seconds

    def run(self):
        try:
            if self.settings:
                self.log.write(f"{self.settings}, modes {', '.join(self.methods)}, clean anyway {self.force}")
            if self.batch is not None:
                self._run_batch()
            elif self.scan is None:
                self._open()
            else:
                self.log.write(f"{self.path}: {self.pattern.describe()}")
                for method, result, seconds in self._clean(self.scan, self.pattern, ""):
                    self.cleaned.emit(method, result, seconds)
                self.finished_scan.emit()
        except engine.Cancelled:
            pass
        except Exception as error:  # shown to the person instead of closing the window
            self.log.write(traceback.format_exc())
            self.failed.emit(places.reason(error))

    def _open(self):
        self.progress.emit(0.0, "Reading the scan…")
        card.wake()
        scan = files.load(self.path)
        self.progress.emit(0.5, "Looking for a moiré pattern…")
        pattern = patterns.detect(scan.pixels, scan.dpi)
        self.log.write(f"{self.path}: {scan.pixels.shape}, {scan.dpi} dpi, {pattern.describe()}")
        self.opened.emit(self.path, scan, pattern)

    def _run_batch(self):
        saved, skipped, unknown, failed, total = 0, 0, 0, 0, len(self.batch)
        for i, (path, folder) in enumerate(self.batch):
            try:
                self.item.emit(i, "Reading…")
                self.progress.emit(i / total, f"{i + 1} of {total}: reading…")
                scan = files.load(path)
                pattern = patterns.detect(scan.pixels, scan.dpi)
                self.log.write(f"{path}: {scan.pixels.shape}, {scan.dpi} dpi, {pattern.describe()}")
                changed, took = False, 0.0
                for method, result, seconds in self._clean(scan, pattern, f"{i + 1} of {total}: ", i / total,
                                                           1 / total, i):
                    if result is not scan.pixels:
                        target = files.default_output(path, folder, method)
                        files.save(target, replace(scan, pixels=result), path)
                        self.log.write(f"  {'kept in' if self.unsaved else 'saved'} {target}")
                        self.made.setdefault(i, []).append(target)
                        changed, took = True, took + seconds
                state = f"✓ Cleaned, {took:.1f} s" if changed else "– No pattern to remove"
                if pattern.kind == patterns.UNKNOWN:
                    target = report.default_output(path, folder)
                    report.save(target, path, scan, pattern)
                    self.log.write(f"  {'kept in' if self.unsaved else 'saved'} {target}")
                    self.made.setdefault(i, []).append(target)
                    unknown += 1
                    state = "? Unknown pattern, report made"
                saved, skipped = saved + changed, skipped + (not changed and pattern.kind != patterns.UNKNOWN)
                self.item.emit(i, state)
            except engine.Cancelled:
                raise
            except Exception as error:
                failed += 1
                self.log.write(traceback.format_exc())
                self.item.emit(i, f"✕ Failed: {places.reason(error)}")
        self.finished_batch.emit(saved, skipped, unknown, failed)


def count(scans: int) -> str:
    return "1 scan" if scans == 1 else f"{scans} scans"


class Text(QLabel):
    """A text that may also wrap inside long paths and file names, so that it never widens the panel."""

    def setText(self, text: str):
        text = re.sub(r"([\\\\/_.\-])", "\\1\u200b", text.replace("\u200b", ""))
        super().setText(re.sub(r"([^\s\u200b]{20})", "\\1\u200b", text))


def label(text="", name="") -> QLabel:
    made = Text()
    made.setText(text)
    made.setObjectName(name)
    made.setWordWrap(True)
    return made


def folder_icon() -> QIcon:
    pixmap = QPixmap(48, 48)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor(TEXT), 4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in ((5, 10), (18, 10), (23, 16), (43, 16), (43, 39),
                                                              (5, 39))]))
    painter.end()
    return QIcon(pixmap)


def folder_button(name: str, clicked) -> QPushButton:
    button = QPushButton(folder_icon(), "")
    button.setObjectName("icon")
    button.setToolTip(name)
    button.setAccessibleName(name)
    button.clicked.connect(clicked)
    return button


class PathText(QWidget):
    """The only way a file or folder is named in the window: the button before it opens its place."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.path: Path | None = None
        self.text = label()
        self.button = folder_button("Show in folder", lambda: places.reveal(self.path))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(self.button, 0, Qt.AlignTop)
        row.addWidget(self.text, 1)

    def show_text(self, text: str, path: Path | None = None):
        self.path = path
        self.text.setText(text)
        self.button.setVisible(path is not None)
        self.setVisible(bool(text))


class Window(QMainWindow):
    def __init__(self, store: QSettings | None = None):
        super().__init__()
        self.store = store                       # remembers where to save and the check mark
        self.setWindowTitle("Scan Moiré Removal")
        self.setWindowIcon(QIcon(logo(64)))
        self.setStyleSheet(STYLE)
        self.resize(1280, 860)
        self.setAcceptDrops(True)
        self.path: Path | None = None
        self.scan = self.pattern = None
        self.results: dict[str, np.ndarray] = {}
        self.batch: list[Path] = []              # several scans, or those of whole folders; empty for a single scan
        self.picked: Path | None = None          # the folder picked for the results
        self.at_once = False                     # the scan that is being opened is to be cleaned
        self.unsaved: dict[int, list[Path]] = {}     # finished files of the batch that are not saved yet
        self.session: Path | None = None         # the folder that keeps them
        self.made: dict[int, list[Path]] = {}    # finished files of the batch, saved or not, that the list opens
        self.job: Job | None = None
        self.view = CompareView()
        self.table = QTreeWidget()               # every scan of a batch with its state
        self.table.setAccessibleName("Scans and their states")
        self.table.setRootIsDecorated(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setHeaderLabels(["Scan", "State", "Folder"])
        self.table.header().setStretchLastSection(True)
        self.table.header().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.itemActivated.connect(self.open_row)         # double-click or Enter
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.show_menu)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.view)
        self.stack.addWidget(self.table)
        self.began, self.stage = 0.0, ""
        self.clock = QTimer(self)                # shows that long work goes on
        self.clock.setInterval(500)
        self.clock.timeout.connect(self.show_time)
        QShortcut(QKeySequence(Qt.Key_Escape), self, lambda: self.job and self.run_or_stop())

        icon = QLabel()
        picture = logo(104)
        picture.setDevicePixelRatio(2)
        icon.setPixmap(picture)
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(label("Scan Moiré Removal", "title"))
        names.addWidget(label(f"Version {__version__}", "small"))
        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(icon)
        top.addLayout(names, 1)

        self.open_button = QPushButton("Select scans")
        self.open_button.setToolTip("One scan to compare before and after, or several to clean in one go")
        self.open_button.setShortcut(QKeySequence.Open)
        self.open_button.clicked.connect(self.choose_scans)
        self.folder_button = QPushButton("Select folder")
        self.folder_button.setToolTip("To choose several folders, drop them on the window")
        self.folder_button.clicked.connect(self.choose_folder)
        self.instant = QCheckBox("Process dropped files at once")
        self.instant.setToolTip("Starts on what you drop without “Remove moiré”")
        self.found = PathText()
        self.force = QCheckBox("Clean it anyway")
        self.force.setToolTip("This scan only has dots that are faint or in small spots")
        self.force.toggled.connect(self.show_state)
        self.report_button = QPushButton("Save pattern report…")
        self.report_button.setToolTip("A small file to pass on, so that a new pattern can be added")
        self.report_button.clicked.connect(self.choose_report)

        self.method = Choice({"filter": "Filter", "reverse": "Reverse print", "both": "Both"})
        self.method.choose("filter")
        for key, tip in (("filter", "Removes the dots with one filter over the whole picture. Takes seconds"),
                         ("reverse", "Runs the printing process backwards. Takes a minute or more"),
                         ("both", "Runs both, so that you can compare them")):
            self.method.buttons[key].setToolTip(tip)
        self.sliders, sliders = {}, QVBoxLayout()
        sliders.setSpacing(2)
        for name, text, tip in (
                ("strength", "Removal strength",
                 "Raise it if traces of dots remain; lower it to keep more fine detail"),
                ("sharpen", "Sharpen", "Extra crispness on cleaned scans")):
            caption, slider = QLabel(), QSlider(Qt.Horizontal)
            slider.setRange(0, 200)
            slider.setToolTip(tip)
            slider.setAccessibleName(text)
            slider.valueChanged.connect(
                lambda value, caption=caption, text=text: caption.setText(f"{text} ({value}%)"))
            self.sliders[name] = slider
            sliders.addWidget(caption)
            sliders.addWidget(slider)
        self.reset_settings()
        reset = QPushButton("Reset")
        reset.setToolTip("Put both sliders back")
        reset.clicked.connect(self.reset_settings)

        self.place = Choice({"subfolder": "Subfolder", "same": "Same folder", "picked": "Picked"})
        for key, tip in (("subfolder", f"Into a “{files.SUBFOLDER}” folder beside each scan"),
                         ("same", "Beside each scan"), ("picked", "Into one folder that you pick")):
            self.place.buttons[key].setToolTip(tip)
        self.place.choose("subfolder")
        self.place.buttons["picked"].clicked.connect(lambda: self.picked or self.choose_output())
        self.place.chosen.connect(self.show_state)
        self.save_now = QCheckBox("Save right away")
        self.save_now.setToolTip("Saves every result as soon as it is ready")
        self.output_label = PathText()
        self.output_button = QPushButton("Change folder")
        self.output_button.clicked.connect(self.choose_output)
        self.save_now.setChecked(bool(store and store.value("save_right_away", False, bool)))
        if store:
            self.instant.setChecked(store.value("at_once", False, bool))
            self.picked = Path(store.value("picked")) if store.value("picked") else None
            place = store.value("place", "subfolder")
            if place in self.place.buttons and (place != "picked" or self.picked):
                self.place.choose(place)
        self.run_button = QPushButton("Remove moiré")
        self.run_button.setObjectName("run")
        self.run_button.clicked.connect(self.run_or_stop)
        self.run_button.setMinimumWidth(140)       # the same size for both of its texts
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.status = PathText()
        self.status.show_text("")
        self.logs_button = folder_button("Open the logs folder", lambda: places.reveal(places.logs()))
        self.log_button = QPushButton("Open log")
        self.log_button.setToolTip("The log of this run, or of the last one")
        self.log_button.clicked.connect(self.open_log)

        self.save_title = label("Step 4", "step")
        self.save_buttons = {}
        for method in ("filter", "reverse"):
            button = QPushButton(f"Save {NAMES[method]}")
            button.clicked.connect(lambda _=False, method=method: self.save([method]))
            self.save_buttons[method] = button
        self.save_all_button = QPushButton("Save all")
        self.save_all_button.clicked.connect(self.save_all)

        def left(*widgets):
            row = QHBoxLayout()
            row.setSpacing(8)
            for widget in widgets:
                row.addWidget(widget)
            row.addStretch()
            return row

        side = QVBoxLayout()
        side.setContentsMargins(18, 20, 18, 16)
        side.setSpacing(8)
        for item in (top,
                     14, label("Step 1", "step"), left(self.open_button, self.folder_button), self.instant,
                     self.found, self.force,
                     left(self.report_button),
                     12, label("Step 2", "step"), left(self.method), 2, sliders, left(reset),
                     12, label("Step 3", "step"), label("Save results in"), left(self.place), self.output_label,
                     left(self.output_button), left(self.run_button, self.save_now),
                     self.bar, self.status,
                     12, self.save_title, left(*self.save_buttons.values(), self.save_all_button)):
            if isinstance(item, int):
                side.addSpacing(item)
            elif isinstance(item, QWidget):
                side.addWidget(item)
            else:
                side.addLayout(item)
        side.addStretch()
        side.addLayout(left(self.logs_button, self.log_button))
        panel = QWidget()
        panel.setObjectName("panel")
        panel.setLayout(side)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(340)
        body = QWidget()
        row = QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(scroll)
        row.addWidget(self.stack, 1)
        self.setCentralWidget(body)
        self.show_state()

    # ---- what the panel shows

    def show_state(self):
        """Make every button and text match what is open and what is running."""
        whole, busy = bool(self.batch), self.job is not None
        faint = not whole and self.pattern is not None and self.pattern.kind in engine.FORCED
        unknown = not whole and self.pattern is not None and self.pattern.kind == patterns.UNKNOWN
        if whole:
            folders = list(dict.fromkeys(path.parent for path in self.batch))
            one = folders[0] if len(folders) == 1 else None
            self.found.show_text(f"{count(len(self.batch))} in {one or f'{len(folders)} folders'}", one)
        elif self.scan:
            self.found.show_text(f"{self.path.name}\n{self.pattern.describe()}", self.path)
        else:
            self.found.show_text("")
        self.force.setVisible(faint)
        self.report_button.setVisible(unknown)
        picked = self.place.value() == "picked"
        self.output_label.show_text(str(self.picked) if picked and self.picked else "",
                                    self.picked if picked else None)
        self.output_button.setVisible(picked)
        self.stack.setCurrentWidget(self.table if whole else self.view)
        for part in (self.open_button, self.folder_button, self.instant, self.place, self.output_button, self.save_now, self.method,
                     *self.sliders.values(), self.force):
            part.setEnabled(not busy)
        self.run_button.setText("Stop" if busy else "Remove moiré")
        self.run_button.setEnabled(busy or whole or self.scan is not None)
        self.bar.setVisible(busy)
        self.save_all_button.setVisible(whole)
        self.save_all_button.setEnabled(bool(self.unsaved) and not busy)
        for method, button in self.save_buttons.items():
            button.setVisible(not whole)
            button.setEnabled(method in self.results and not busy)
        self.log_button.setEnabled(places.latest_log() is not None)

    def say(self, text: str, path: Path | None = None):
        self.status.show_text(text, path)

    def show_time(self):
        seconds = int(time.perf_counter() - self.began)
        self.say(f"{self.stage} {seconds // 60}:{seconds % 60:02}")

    def open_log(self):
        path = self.job.log.path if self.job else places.latest_log()
        if path:
            places.open_file(path)

    def ready_to_save(self) -> bool:
        """Asks for the folder if one is to be picked and none is yet."""
        if self.place.value() == "picked" and not self.picked:
            self.choose_output()
        return self.place.value() != "picked" or self.picked is not None

    # ---- choices

    def settings(self) -> engine.Settings:
        return engine.Settings(**{name: slider.value() / 100 for name, slider in self.sliders.items()})

    def reset_settings(self):
        for name, slider in self.sliders.items():
            slider.setValue(1)      # so that the caption is written even if the value was right already
            slider.setValue(round(getattr(engine.Settings(), name) * 100))

    def choose_scans(self):
        names, _ = QFileDialog.getOpenFileNames(self, "Open scans", "", FILTER)
        if names:
            self.take(names)

    def choose_folder(self):
        name = QFileDialog.getExistingDirectory(self, "Choose a folder of scans")
        if name:
            self.take([name])

    def choose_output(self):
        name = QFileDialog.getExistingDirectory(self, "Choose where the results go")
        if name:
            self.picked = Path(name)
        elif not self.picked:
            self.place.choose("subfolder")
        self.show_state()

    def save(self, methods):
        """Saves results of the open scan in the chosen place. True if they are saved."""
        if not self.ready_to_save():
            return False
        folder, = files.target_folders([self.path], self.place.value(), self.picked)
        try:
            for method in methods:
                target = files.default_output(self.path, folder, method)
                files.save(target, replace(self.scan, pixels=self.results[method]), self.path)
            self.say(f"✓ Saved in {folder}", target)
            return True
        except (OSError, ValueError) as error:
            self.show_error(f"{target.name} was not saved: {places.reason(error)}")
            return False

    def save_all(self) -> bool:
        """Saves the results of a batch that was cleaned without saving. True if all are saved."""
        if not self.ready_to_save():
            return False
        folders, where, failed = files.target_folders(self.batch, self.place.value(), self.picked), set(), []
        for i, made in list(self.unsaved.items()):
            try:
                folders[i].mkdir(parents=True, exist_ok=True)
                for path in made:
                    shutil.copyfile(path, folders[i] / path.name)
                where.add(folders[i])
                del self.unsaved[i]
                self.made[i] = [folders[i] / path.name for path in made]
            except OSError as error:
                failed.append(f"{self.batch[i].name}: {places.reason(error)}")
        if self.place.value() == "picked":
            where = {self.picked}
        folder = where.pop() if len(where) == 1 else None
        if failed:
            self.show_error("Not saved:\n" + "\n".join(failed))
        else:
            self.forget()
            self.say(f"✓ Saved in {folder}" if folder else "✓ Saved", folder)
        self.show_state()
        return not failed

    def forget(self):
        """Clears the results that were kept until they are saved."""
        self.unsaved = {}
        if self.session:
            shutil.rmtree(self.session, ignore_errors=True)
            self.session = None

    def may_forget(self) -> bool:
        """Asks before the unsaved results of a whole batch are lost."""
        if self.unsaved:
            answer = self.ask_unsaved(f"The results of {count(len(self.unsaved))} are not saved.")
            if answer == QMessageBox.Cancel or answer == QMessageBox.Save and not self.save_all():
                return False
        self.forget()
        return True

    def ask_unsaved(self, message: str):
        return QMessageBox.question(self, "Scan Moiré Removal", message,
                                    QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)

    def choose_report(self):
        name, _ = QFileDialog.getSaveFileName(
            self, "Save the pattern report", str(report.default_output(self.path)), "Report (*.zip)")
        if name:
            try:
                report.save(name, self.path, self.scan, self.pattern)
                self.say(f"✓ Saved {Path(name).name}", Path(name))
            except (OSError, ValueError) as error:
                self.show_error(f"{Path(name).name} was not saved: {places.reason(error)}")

    def dragEnterEvent(self, event):
        if self.job is None and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        event.acceptProposedAction()
        names = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        # Windows Explorer waits for the end of the drop, so questions and messages come after it.
        QTimer.singleShot(0, lambda: self.take(names, dropped=True))

    def take(self, items, dropped: bool = False):
        """Scans and folders, in any mix, that were selected or dropped. One scan is opened for comparing."""
        if self.job is not None or not items:
            return
        scans, other = files.chosen_scans(items)
        if not scans:
            self.show_error("That file type is not supported." if other else "There are no scans in that folder."
                            if len(items) == 1 else "There are no scans in those folders.")
            return
        if not self.may_forget():
            return
        at_once = dropped and self.instant.isChecked()
        if len(scans) == 1 and not Path(items[0]).is_dir():
            self.batch, self.at_once = [], at_once
            self.scan = self.pattern = None
            self.results = {}
            self.view.clear()
            self.start(Job(self, path=scans[0]))
            return
        self.batch, self.made = scans, {}
        self.table.clear()
        self.table.addTopLevelItems([QTreeWidgetItem([path.name, "Waiting", path.absolute().parent.name])
                                     for path in scans])
        self.table.setColumnHidden(2, len({path.absolute().parent for path in scans}) == 1)
        self.say(f"{other} other files are left out" if other else "")
        self.show_state()
        if at_once:
            self.run_or_stop()

    # ---- work

    def run_or_stop(self):
        if self.job is not None:
            self.unsaved = dict(self.job.made) if self.job.unsaved else {}
            self.stop()
            self.at_once = False
            for i in range(self.table.topLevelItemCount() if self.batch else 0):
                state = self.table.topLevelItem(i).text(1)
                if state == "Waiting" or state.endswith("…"):
                    self.set_state(i, "– Stopped")
            self.say("Stopped")
            self.show_state()
        elif self.batch:
            save = self.save_now.isChecked()
            if save and not self.ready_to_save():
                return
            self.forget()
            if save:
                folders = files.target_folders(self.batch, self.place.value(), self.picked)
            else:
                self.session = places.new_session()
                folders = [self.session / str(i) for i in range(len(self.batch))]
            for i in range(len(self.batch)):
                self.set_state(i, "Waiting")
            self.start(Job(self, self.settings(), METHODS[self.method.value()], batch=list(zip(self.batch, folders)),
                           unsaved=not save))
            self.made = self.job.made
        else:
            if self.save_now.isChecked() and not self.ready_to_save():
                return
            self.times, self.new = [], []        # of this run
            self.start(Job(self, self.settings(), METHODS[self.method.value()], self.force.isChecked(),
                           self.scan, self.pattern, self.path))

    def stop(self):
        if self.job is not None:
            self.job.blockSignals(True)
            self.job.requestInterruption()
            self.job.end("Stopped")
            self.end_work()

    def end_work(self):
        self.job = None
        self.clock.stop()
        self.view.tell("")

    def set_state(self, i: int, state: str):
        item = self.table.topLevelItem(i)
        item.setText(1, state)
        item.setToolTip(1, state)               # long reasons are cut off in the column
        if state.endswith("…"):
            self.table.scrollToItem(item)

    def open_row(self, item):
        """Opens the results of a scan, or the scan itself as long as there are none."""
        i = self.table.indexOfTopLevelItem(item)
        for path in [p for p in self.made.get(i, ()) if p.suffix != ".zip"] or [self.batch[i]]:
            try:
                if not path.exists():
                    raise FileNotFoundError(2, "it is no longer there")
                places.open_file(path)
            except OSError as error:
                self.show_error(f"{path.name} was not opened: {places.reason(error)}")

    def show_menu(self, at):
        item = self.table.itemAt(at)
        if item:
            menu = QMenu(self)
            menu.setAttribute(Qt.WA_DeleteOnClose)
            menu.addAction("Open Containing Folder", lambda: self.reveal_row(item))
            menu.popup(self.table.viewport().mapToGlobal(at))

    def reveal_row(self, item):
        """Shows the saved result in its folder, or the scan if nothing of it is saved."""
        i = self.table.indexOfTopLevelItem(item)
        saved = [p for p in self.made.get(i, ()) if not (self.session and p.is_relative_to(self.session))]
        places.reveal((saved or [self.batch[i]])[0])

    def start(self, job: Job):
        self.stop()
        self.job = job
        job.progress.connect(self.on_progress)
        job.opened.connect(self.on_opened)
        job.cleaned.connect(self.on_cleaned)
        job.finished_scan.connect(self.on_finished)
        job.item.connect(self.set_state)
        job.finished_batch.connect(self.on_batch)
        job.failed.connect(self.on_failed)
        self.bar.setValue(0)
        self.began = time.perf_counter()
        self.on_progress(0.0, "Starting…")
        self.clock.start()
        self.show_state()
        job.start()

    def finish(self, text: str, path: Path | None = None):
        self.job.end()
        if self.job.log.problem:
            text = f"{text}\nNo log was written: {self.job.log.problem}".strip()
        self.end_work()
        self.say(text, path)
        self.show_state()

    def on_progress(self, done: float, text: str):
        self.bar.setValue(round(done * 1000))
        self.stage = text
        self.view.tell(text)
        self.show_time()

    def on_opened(self, path, scan, pattern):
        self.path, self.scan, self.pattern, self.results = path, scan, pattern, {}
        self.view.show_scan(to_qimage(scan))
        self.force.setChecked(False)
        self.setWindowTitle(f"{path.name} – Scan Moiré Removal")
        self.finish("")
        if pattern.kind == patterns.UNKNOWN:
            self.show_notice("This scan has a pattern that is not known yet, so it is left as it is. To have it "
                             "added, save the pattern report and send it to Claude.")
        elif self.at_once:
            self.run_or_stop()

    def on_cleaned(self, method: str, result, seconds: float):
        if result is self.scan.pixels:
            return
        self.results[method] = result
        self.new.append(method)
        self.view.set_result(method, to_qimage(replace(self.scan, pixels=result)))
        self.save_buttons[method].setEnabled(True)
        self.times.append(f"✓ {NAMES[method]}: {seconds:.1f} s"
                          + (f" on the {reverse.device_name()}" if method == "reverse" or card.used else ""))

    def on_finished(self):
        text = "\n".join(self.times) or "– No pattern to remove"
        if "reverse" in self.job.methods and not reverse.handles(self.pattern, self.job.force) and self.times:
            text += "\nNo dots to reverse, so the filter was used"
        self.finish(text)
        if self.save_now.isChecked() and self.new and self.save(self.new):
            self.say(f"{text}\n{self.status.text.text()}", self.status.path)
        self.at_once = False

    def on_batch(self, saved: int, skipped: int, unknown: int, failed: int):
        folders = set(folder for _, folder in self.job.batch)
        if self.place.value() == "picked":
            folders = {self.picked}
        self.unsaved = dict(self.job.made) if self.job.unsaved else {}
        where = folders.pop() if saved + unknown and len(folders) == 1 and not self.job.unsaved else None
        parts = [f"{number} {text}" for number, text in (
            (saved, "cleaned"), (skipped, "without a pattern to remove"), (unknown, "with an unknown pattern"),
            (failed, "failed")) if number]
        self.finish(f"{len(self.batch)} of {len(self.batch)} done: {', '.join(parts)}"
                    + (f"\nSaved in {where}" if where else "\nNot saved yet" if self.unsaved else ""), where)
        if unknown:
            self.show_notice(f"{count(unknown)} with a pattern that is not known yet. To have it added, send the "
                             "_moire-report.zip files saved with the results to Claude.")

    def on_failed(self, message: str):
        self.at_once = False
        self.finish("")
        self.show_error(message)

    def show_error(self, message: str):
        QMessageBox.warning(self, "Scan Moiré Removal", message)

    def show_notice(self, message: str):
        QMessageBox.information(self, "Unknown pattern found", message)

    def closeEvent(self, event):
        if self.job is not None:
            self.run_or_stop()
        if not self.may_forget():
            event.ignore()
            return
        if self.store:
            self.store.setValue("at_once", self.instant.isChecked())
            self.store.setValue("save_right_away", self.save_now.isChecked())
            self.store.setValue("place", self.place.value())
            self.store.setValue("picked", str(self.picked or ""))
        event.accept()


def run(dropped=()) -> int:
    app = QApplication(sys.argv)
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    window = Window(QSettings(str(places.data() / "settings.ini"), QSettings.IniFormat))

    def unexpected(kind, error, trace):     # nothing may go wrong unseen: there is no console
        log = places.Log("error")
        log.write("".join(traceback.format_exception(kind, error, trace)))
        log.close()
        window.show_error(f"Something went wrong: {places.reason(error)}")
    sys.excepthook = unexpected
    window.show()
    if dropped:
        QTimer.singleShot(0, lambda: window.take(dropped, dropped=True))
    return app.exec()
'''


# ------------------------------------------------------------ descreen.card
PARTS['descreen.card'] = r'''"""The heavy steps of the filter on the graphics card.

The same formulas as in engine.apply_filter and mixtures.measure, only for many blocks at a
time. Without a usable card, or when its memory runs out, the processor does the work.
"""
from __future__ import annotations

import sys
from importlib.util import find_spec
from threading import Thread

import numpy as np

from . import joints, mixtures

NEEDS = 1.5e9        # bytes of free memory on the card
SAMPLES = 8          # places on the page, measured together
ROWS = 24            # pieces of lost rows, calculated together
used = False         # whether the last step ran on the card


def device():
    """The graphics card, or None."""
    if "torch" not in sys.modules and find_spec("torch") is None:
        return None
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > NEEDS:
            return torch.device("cuda")
    except (ImportError, OSError, RuntimeError):         # a damaged installation or a missing driver
        pass
    return None


def wake():
    """Gets the card ready in the background; PyTorch takes a few seconds to start."""
    def start():
        card = device()
        if card is not None:
            import torch
            torch.fft.irfft2(torch.fft.rfft2(torch.zeros(64, 64, device=card)))
    Thread(target=start, daemon=True).start()


def attempt(work, *arguments):
    """The result of work(device, ...), or None if there is no card or it has too little memory."""
    global used
    used = False
    card = device()
    if card is None:
        return None
    import torch
    try:
        with torch.inference_mode():
            done = work(card, *arguments)
        used = True
        return done
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        if card.type == "cuda":
            torch.cuda.empty_cache()         # Reverse print and other programs may need the room


class Reader(mixtures.Reader):
    """The reader for a stack of blocks: every spectrum is (block, channel, frequency, frequency)."""

    def __init__(self, found, size, device):
        import torch
        super().__init__(found, size)
        self.torch, self.device, self.kept = torch, device, {}
        self.tones = self.put(mixtures.TONES)

    def put(self, array):
        return self.torch.as_tensor(np.ascontiguousarray(array), device=self.device)

    def once(self, key, make):
        if key not in self.kept:
            made = make()
            self.kept[key] = tuple(map(self.put, made)) if isinstance(made, tuple) else self.put(made)
        return self.kept[key]

    def window(self, kx, ky, u, v, width):
        return self.once(("window", kx, ky, u, v, width), lambda: self._window(kx, ky, u, v, width))

    def read(self, spectrum, kx, ky, u, v, width):
        rows, cols, other = self.once(("where", kx, ky), lambda: self._where(kx, ky))
        part = spectrum[..., rows, cols]
        part = self.torch.where(other, part.conj(), part) * self.window(kx, ky, u, v, width)
        return self.torch.fft.ifft2(part) / self.step ** 2

    def seen_from(self, group, wave):
        fft = self.torch.fft
        return fft.ifft2(fft.fft2(wave) * self.window(*self.place(group), group.u, group.v, self.follow))

    def write(self, spectrum, wave, kx, ky):
        def where():
            n = self.size
            rows, cols = (ky + self.offsets) % n, (kx + self.offsets) % n
            keep, back = np.flatnonzero(cols <= n // 2), np.flatnonzero(-cols % n <= n // 2)
            return rows[:, None], cols[keep][None], keep, (-rows % n)[:, None], (-cols % n)[back][None], back
        rows, cols, keep, rows_back, cols_back, back = self.once(("write", kx, ky), where)
        part = self.torch.fft.fft2(wave) * self.step ** 2
        spectrum[..., rows, cols] -= part[..., keep]
        spectrum[..., rows_back, cols_back] -= part[..., back].conj()

    def shift(self, off):
        def make():
            line = np.arange(self.small) * self.step / self.size
            down, across = (np.exp(2j * np.pi * o * line).astype(np.complex64) for o in (off[1], off[0]))
            return down[:, None] * across
        return self.once(("shift", *off), make)

    def between(self, tone):
        """Which entry of TONES lies below a tone, and how far the tone is on the way to the next one."""
        low = (self.torch.searchsorted(self.tones, tone.contiguous(), right=True) - 1).clamp(0, len(self.tones) - 2)
        return low, (tone - self.tones[low]) / (self.tones[low + 1] - self.tones[low])

    def hats(self, tone):
        """Share of each entry of TONES in a tone, along a new dimension before the last."""
        low, part = self.between(tone)
        steps = self.torch.arange(len(self.tones), device=self.device)[:, None]
        return (1 - ((low + part)[..., None, :] - steps).abs()).clamp(0, 1)


def _picture(torch, image, device):
    """Channel, row, column."""
    if image.dtype != np.uint8:
        image = image.astype(np.int32)           # PyTorch can hardly work with 16-bit whole numbers
    image = np.require(image, requirements="CW")           # PyTorch complains about read-only pictures
    return torch.as_tensor(image, device=device).permute(2, 0, 1)


def measure(device, found, image, result, places, size, inner) -> dict:
    """The sums that mixtures.measure needs for its fits, for each channel and group."""
    import torch
    reader = Reader(found, size, device)
    top = float(np.iinfo(image.dtype).max)
    channels = image.shape[2]
    scan = _picture(torch, image, device)
    made = scan if result is image else _picture(torch, result, device)
    total = {}

    def spectra(picture, some):
        return torch.fft.rfft2(torch.stack([picture[:, y:y + size, x:x + size] for y, x in some]).float() / top)

    for start in range(0, len(places), SAMPLES):
        some = places[start:start + SAMPLES]
        spectrum = spectra(scan, some)
        seen = spectrum if made is scan else spectra(made, some)
        tone, groups = reader.expected(spectrum)

        def lined_up(wave):          # channel, place, pixel
            return wave[..., inner, inner].transpose(0, 1).flatten(2)
        shares = mixtures.beside(reader.hats(lined_up(tone)))
        for n, (group, waves) in enumerate(zip(found.groups, groups)):
            real = lined_up(reader.read(seen, *reader.place(group), group.u, group.v, reader.follow))
            weight = 1 / (real.abs() + .004)
            waves = torch.stack([lined_up(reader.seen_from(group, wave)) * weight for wave in waves], 2)
            # Place by place: the card multiplies many small tables far faster than one long one.
            new = [part.sum(1) for part in mixtures.sums(shares, waves, real * weight, torch.cat)]
            total[n] = [a + b for a, b in zip(total[n], new)] if n in total else list(new)
    total = {n: [a.cpu().numpy() for a in sums] for n, sums in total.items()}
    return {(c, n): [a[c] for a in sums] for n, sums in total.items() for c in range(channels)}


def subtract(reader, spectrum, target, strengths):
    """strengths: for each group and mixture its strength and the step to the next tone, one channel after
    the other, or None if it is zero everywhere."""
    tone, groups = reader.expected(spectrum)
    low, part = reader.between(tone)
    low = low + len(reader.tones) * reader.torch.arange(tone.shape[1], device=reader.device)[:, None, None]
    for group, waves, curves in zip(reader.found.groups, groups, strengths):
        total = 0
        for curve, wave in zip(curves, waves):
            if curve is not None:
                total = total + (curve[0][low] + part * curve[1][low]) * wave
        if curves.count(None) < len(curves):
            reader.write(target, total, *reader.place(group))


def apply_filter(device, image, chosen, scan, size, pad, response, softer, grey, rows_of, progress):
    """engine.apply_filter for all channels of a block at a time."""
    import torch
    h, w, channels = image.shape
    step = size - 2 * pad
    top = float(np.iinfo(image.dtype).max)
    share = min(chosen.strength, 1.0)
    picture = _picture(torch, image, device)
    dotted = None if scan is None else _picture(torch, scan, device)
    put = lambda array: torch.as_tensor(np.ascontiguousarray(array), device=device)
    response = put(response)
    if softer is not None:
        softer, grey = put(softer), put(grey).view(1, 3, 1, 1)
    if chosen.mixtures:
        reader = Reader(chosen.mixtures, size, device)

        def curve(strength):         # channel x tone
            steps = np.diff(strength, axis=1, append=strength[:, -1:])
            return tuple(put((share * a).astype(np.complex64).ravel()) for a in (strength, steps)) if strength.any() else None
        strengths = [[curve(mixture) for mixture in s.reshape(channels, len(g.mixtures), -1).transpose(1, 0, 2)]
                     for g, s in zip(chosen.mixtures.groups, chosen.mixtures.strengths)]
    down = {y: put(rows_of(y, h))[:, None] for y in range(0, h, step)}
    across = {x: put(rows_of(x, w))[None] for x in range(0, w, step)}
    places = [(y, x) for y in down for x in across]
    out = torch.empty_like(picture)

    def spectra(picture, some):
        return torch.fft.rfft2(torch.stack([picture[:, down[y], across[x]] for y, x in some]).float() / top)

    # One block at a time is as fast as several, and several do not fit beside other programs: Windows
    # then moves them to the main memory without a word, which takes ten times as long.
    for number, place in enumerate(places, 1):
        some = [place]
        parts = spectra(picture, some)
        if chosen.mixtures:
            subtract(reader, parts if dotted is None else spectra(dotted, some), parts, strengths)
        if softer is not None:
            middle = (parts * grey).sum(1, keepdim=True)
            parts = middle + (parts - middle) * softer
        parts = torch.fft.irfft2(parts * response, s=(size, size)) * top
        parts = (parts[..., pad:pad + step, pad:pad + step] + 0.5).clamp(0, top).to(out.dtype)
        for (y, x), part in zip(some, parts):
            target = out[:, y:y + step, x:x + step]
            target[...] = part[:, :target.shape[1], :target.shape[2]]
        if progress:
            progress(number / len(places))
    return out.permute(1, 2, 0).cpu().numpy().astype(image.dtype)


def lost_rows(device, page, lines, work, wide, beside, everywhere, share, tones, tell):
    """The heavy part of joints.mend: joint x column x (lost row, the one below) x channel, each piece
    times its `share`. `page` already has room for the lost rows."""
    import torch
    put = lambda array, kind=None: torch.as_tensor(np.ascontiguousarray(array), dtype=kind, device=device)
    h, w, channels = page.shape
    reach = joints.REACH
    page = _picture(torch, page, device).float() * float(tones)
    columns = torch.arange(w, device=device)
    where = put(lines + np.arange(len(lines))[:, None], torch.long)         # of the lost rows
    row = lambda at: at.clamp(0, h - 1)
    ends = [page[:, row(where + o), columns] for o in (-1, 2)]
    for o in (0, 1):                                                        # they are not known yet
        inside = (where + o >= 0) & (where + o < h)
        page[:, (where + o)[inside], columns.expand_as(where)[inside]] = ((ends[0] * (2 - o) + ends[1] * (o + 1)) / 3)[:, inside]
    around, across = put(joints.AROUND), torch.arange(-reach, reach + 1, device=device)
    start, share = put(everywhere), put(share, torch.float32)[:, None, None]      # channel, known pixel, wanted pixel
    beside = put(beside)
    total = torch.zeros(len(lines), w, 2, channels, device=device)

    def known(rows, cols):           # channel, piece, place, known pixel
        found = page[:, row(rows[..., None, None] + around[:, None]), (cols[..., None, None] + across).clamp(0, w - 1)].flatten(-2)
        usual = found.mean(-1, keepdim=True)
        return found - usual, usual

    for first in range(0, len(work), ROWS):
        some = work[first:first + ROWS]
        joint, left = (put(np.array(part)) for part in zip(*some))
        cols = left[:, None] + torch.arange(wide, device=device)            # piece, column
        line = where[joint[:, None], cols]
        rows = (line[:, None] + beside[:, None]).flatten(1)                 # piece, place
        there = cols[:, None].expand(-1, len(beside), -1).flatten(1)
        x, usual = known(rows, there)
        y = torch.stack([page[:, row(rows + o), there] for o in (0, 1)], -1) - usual
        inside = ((rows > reach) & (rows < h - reach - 2)).float()
        same = inside / ((x ** 2).mean((0, 3)) + 20).sqrt()                 # lettering does not decide
        x, y = x * same[..., None], y * same[..., None]
        square = x.mT @ x
        square.diagonal(dim1=-2, dim2=-1).add_(.1 * inside.sum(1)[:, None])
        start_here = start[:, None]
        weights = torch.linalg.solve(square, x.mT @ (y - x @ start_here)) + start_here
        near, usual = known(line, cols)
        made = ((near @ weights + usual).permute(1, 2, 3, 0) * share)       # piece, column, row, channel
        total.index_put_((joint[:, None].expand_as(cols), cols), made, accumulate=True)
        if tell:
            tell(min(1.0, (first + ROWS) / len(work)))
    return total.cpu().numpy()
'''


# ------------------------------------------------------------ descreen.cli
PARTS['descreen.cli'] = r'''"""Command line: python -m descreen scan.jpg folder ... [-o OUTPUT_FOLDER]"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import engine, files, patterns, places, report


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="descreen", description="Remove moiré and print dots from whole scans.")
    parser.add_argument("inputs", nargs="+", type=Path, help="scans or folders of scans")
    parser.add_argument("-o", "--output", type=Path,
                        help="output folder (default: next to each scan, with _clean_filter or _clean_reverse added)")
    defaults = engine.Settings()
    parser.add_argument("--strength", type=float, default=defaults.strength, help="0 to 2")
    parser.add_argument("--sharpen", type=float, default=defaults.sharpen, help="0 to 2")
    parser.add_argument("--reverse", action="store_true",
                        help="run the printing process backwards instead of filtering (slower, needs PyTorch)")
    parser.add_argument("--force", action="store_true",
                        help="also descreen scans whose dots are faint or only in small spots")
    args = parser.parse_args(argv)
    settings = engine.Settings(args.strength, args.sharpen, "reverse" if args.reverse else "filter")

    paths = [p for item in args.inputs for p in (files.scans_in(item) if item.is_dir() else [item])]
    failed, log = 0, places.Log("run")
    log.write(f"Command line: {settings}, force {args.force}, {len(paths)} scans")

    def tell(text, where=sys.stdout):
        log.write(text)
        print(text, file=where)
    for path in paths:
        start = time.perf_counter()
        try:
            scan = files.load(path)
            pattern = patterns.detect(scan.pixels, scan.dpi)
            result = engine.process(scan.pixels, pattern, settings, args.force)
            target = files.default_output(path, args.output, engine.method_used(pattern, settings, args.force))
            changed = result is not scan.pixels
            if changed:
                files.save(target, replace(scan, pixels=result), path)
            note = "" if changed else " Skipped, no file written."
            if pattern.kind == patterns.UNKNOWN:
                extra = report.default_output(path, args.output)
                report.save(extra, path, scan, pattern)
                note += f" UNKNOWN PATTERN: send {extra.name} to Claude to have it added."
        except (OSError, ValueError, RuntimeError) as error:
            failed += 1
            tell(f"{path.name}: failed, {places.reason(error)}", sys.stderr)
            continue
        tell(f"{path.name}{f' -> {target.name}' if changed else ''} ({time.perf_counter() - start:.1f} s). "
              f"{pattern.describe()}.{note}")
    if not paths:
        tell("No scans found.", sys.stderr)
    log.close()
    if log.problem:
        print(f"No log was written: {log.problem}", file=sys.stderr)
    return 1 if failed or not paths else 0
'''


# ------------------------------------------------------------ descreen.engine
PARTS['descreen.engine'] = r'''"""Step 2: one descreen algorithm per pattern type.

Each algorithm in `ALGORITHMS` turns the detected pattern into a fixed filter. The
filter is chosen once per scan and then applied to every pixel, first to last.

Rule: the descreen lands evenly on the whole image. Applying the filter is a plain
convolution, so what happens at a pixel never depends on what is pictured there. Do
not add clamping, edge-aware smoothing, masks or anything else that adapts to content.
"""
from __future__ import annotations

import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter, maximum_filter, maximum_filter1d, minimum_filter, uniform_filter, uniform_filter1d

from . import card, joints, mixtures, patterns, steady
from .patterns import Grid, Pattern, workers

Progress = Callable[[float], None]


class Cancelled(Exception):
    """Raise from a progress callback to stop processing."""


@dataclass(frozen=True)
class Settings:
    strength: float = 1.0   # 0..2, how firmly the pattern is removed
    sharpen: float = 0.0    # 0..2, extra crispness on descreened scans
    method: str = "filter"  # or "reverse": run the printing process backwards (reverse.py)


@dataclass(frozen=True)
class Notch:
    fx: float
    fy: float
    depth: float = 1.0


@dataclass(frozen=True)
class Seam:
    """Where dots jump at a vertical scanner seam: a band beside the dot peak (fx, fy)."""
    fx: float
    fy: float
    depth: float = 0.9


@dataclass
class Filter:
    """What share of each frequency stays. Frequencies are in cycles per pixel."""
    cutoff: float | None = None       # nothing at or above this stays; None keeps all
    notches: list[Notch] = field(default_factory=list)
    width: float = 0.003              # of the notches
    seams: list[Seam] = field(default_factory=list)
    strength: float = 1.0             # below 1 mixes the original back in
    sharpen: float = 0.0
    colour: float | None = None       # colour differences end at this frequency; brightness keeps the cutoff
    mixtures: "mixtures.Mixtures | None" = None   # patterns of overlapping inks, calculated and subtracted

    @property
    def reach(self) -> int:
        """How many pixels away a pixel can still have an influence worth counting."""
        far = max((4 / end for end in (self.cutoff, self.colour) if end), default=0)
        return int(np.ceil(max(far, 0.6 / self.width if self.notches or self.seams else 0,
                           8 / self.mixtures.dots if self.mixtures else 0, 8)))

    def response(self, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
        """fy is one column of frequencies, fx one row."""
        square = fx ** 2 + fy ** 2
        keep = np.ones(square.shape, np.float32)
        if self.cutoff:
            # A soft slope that ends exactly at the cutoff keeps edges crisp without outlines.
            slope = np.clip((np.sqrt(square) / self.cutoff - START) / (1 - START), 0, 1)
            keep = np.cos(slope * np.pi / 2)
        for notch in self.notches:
            for sign in (1, -1):
                down, across = fy[:, 0] - sign * notch.fy, fx[0] - sign * notch.fx
                # Beyond 7 widths a cut takes less than these numbers can hold.
                rows, cols = (np.flatnonzero(np.abs(off) < 7 * self.width) for off in (down, across))
                taken = (np.exp(-off[at] ** 2 / (2 * self.width ** 2)) for off, at in ((down, rows), (across, cols)))
                keep[np.ix_(rows, cols)] *= 1 - notch.depth * np.outer(*taken)
        for seam in self.seams:
            for sign in (1, -1):
                off = (fy - sign * seam.fy) ** 2
                side = fx * np.sign(sign * seam.fx) / abs(seam.fx)
                band = np.clip((side - SEAM_FROM) / 0.15, 0, 1)
                keep = keep * (1 - seam.depth * band * np.exp(-off / (2 * (SEAM_WIDTH * self.width) ** 2)))
        keep = 1 - min(self.strength, 1.0) * (1 - keep)
        if self.sharpen:
            keep = keep * (1 + self.sharpen * (1 - np.exp(-square / (2 * 0.12 ** 2))))
        return keep.astype(np.float32)


# ------------------------------------------------------------ the algorithms

FORCED = (patterns.SPOTS, patterns.FAINT_TRACE)
START = 0.3      # the slope starts at this share of the cutoff
SHARP = 2.5      # how far a peak stands out from the spectrum around it, as a natural logarithm
FAINTEST = 0.5   # tones of 0..255, page average; each notch adds a little texture elsewhere
SEAM_WIDTH = 2.0 # times the width of a notch
SEAM_FROM = 0.35  # the band starts at this share of the dot peak's fx
MOST = 20        # notches, strongest peaks first; more of them would echo beside letters
ARTWORK = 0.75   # share of the dot frequency up to which lettering and artwork reach
LIGHT = 0.3      # depth of cuts straight across and down when the ink mixtures are calculated: such a cut
                 # also takes from the edges of letters, which shows as fine lines beside them
SEEN = 0.4       # tones of 0..255: fainter waves are not worth a cut
HARM = 3.0       # a wave that a cut draws counts this much more than one that it leaves
THIN = 0.001     # width of cuts for a pattern that stays in step across the page
THIN_COSTS = 2.0 # they may leave this many times as much
DRAWN = 0.15     # tones of 0..255: a cut may not draw stronger lines than this in 98% of the plain places,
HIDDEN = 0.1     # or than this share of the pattern on the page
PLAIN = 12       # tones of 0..255: more contrast than this is lettering or artwork
COLOUR = 0.4     # colour differences end at this share of the dot frequency
GREY = np.array([0.299, 0.587, 0.114], np.float32)
BEYOND = 1.2     # Reverse print ends at this share of the dot frequency: a print holds nothing finer
BELOW = 0.98     # the cutoff sits this far below the dot frequency


def _dot_frequency(pattern: Pattern) -> float:
    """Lowest frequency of the inks' own dots; mixtures of inks lie below it."""
    main = pattern.main
    for g in pattern.grids:  # the diagonal of a dot grid can be stronger than its sides
        turned = abs((g.angle - main.angle) % 90 - 45)
        if (g.square and turned < 3 and abs(g.frequency * 2 ** 0.5 / main.frequency - 1) < 0.02
                and g.amplitude * g.coverage > 0.4 * main.amplitude * main.coverage):
            main = g
            break
    near = [g.frequency for g in pattern.grids
            if g.square and abs(g.frequency / main.frequency - 1) < 0.1
            and g.coverage > 0.2 * main.coverage and g.amplitude > 0.15 * main.amplitude]
    return min(near, default=main.frequency)


def _coarser_ink(pattern: Pattern, dots: float) -> tuple[float, list[Notch]]:
    """Yellow is often printed with slightly coarser dots than the other inks. Its few peaks
    can then go one by one, and the slope may end at the finer dots, which keeps more detail.
    Returns the frequency to end at and the notches for the coarser ink."""
    near = [g for g in pattern.grids if g.square and abs(g.frequency / dots - 1) < 0.1
            and g.coverage > 0.2 * pattern.main.coverage and g.amplitude > 0.15 * pattern.main.amplitude]
    coarse = [g for g in near if g.frequency < 1.02 * dots]
    finer = [g for g in near if g.frequency >= 1.02 * dots]
    angles = {round(g.angle / 5) for g in finer}
    if len(coarse) != 1 or len(angles) < 2 or round(coarse[0].angle / 5) in angles:
        return dots, []
    return min(g.frequency for g in finer), [Notch(float(u), float(v)) for u, v in coarse[0].points]


def _page_spectrum(image: np.ndarray, scale: int):
    """Average strength per frequency over tiles across the page: (tones, fy, fx) or None."""
    n = min(1024, *(s // scale for s in image.shape[:2]))
    if n < 256:
        return None
    window = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    span = n * scale
    ys, xs = (np.unique(np.linspace(0, s - span, 5).astype(int)) for s in image.shape[:2])

    def spectrum(place):
        y, x = place
        part = patterns.reduced(image[y:y + span, x:x + span], scale).astype(np.float32)
        part = (part - part.mean((0, 1))) * window[..., None]
        return np.abs(fft.rfft2(part, axes=(0, 1))) ** 2

    with ThreadPoolExecutor(workers()) as pool:
        total = sum(pool.map(spectrum, [(y, x) for y in ys for x in xs]))
    tones = 8 * np.sqrt(total / (len(ys) * len(xs))) / n ** 2 * 255 / np.iinfo(image.dtype).max
    tones = np.fft.fftshift(tones, axes=0)
    fy, fx = (np.arange(n) - n // 2)[:, None] / n, np.arange(n // 2 + 1)[None, :] / n
    return tones, fy, fx


def _ink_sums(pattern: Pattern, dots: float) -> tuple[np.ndarray, np.ndarray]:
    """Where inks can mix: all sums and differences of two and of three dot frequencies,
    folded back as the scan's pixels do, in cycles per pixel of the reduced image."""
    main = pattern.main
    inks = np.array([point for g in pattern.grids
                     if g.square and 0.9 < g.frequency / dots < 1.15
                     and g.coverage > 0.1 * main.coverage and g.amplitude > 0.1 * main.amplitude
                     for point in g.points]).reshape(-1, 2) * pattern.scale
    inks = np.concatenate([inks, -inks])
    two = (inks[:, None] + inks[None]).reshape(-1, 2)
    three = (two[:, None] + inks[None]).reshape(-1, 2)
    return two - np.round(two), three - np.round(three)


def _not_lettering(point, scale: int, sums) -> bool:
    """Lettering repeats too, straight across and down; a cut there would leave stripes beside the letters."""
    if min(np.abs(point)) > 0.05 * np.hypot(*point):
        return True
    return any(np.abs(np.hypot(*(side * at - np.array(point) * scale).T)).min(initial=1) < near
               for at, near in zip(sums, (0.006, 0.003)) for side in (1, -1))


def _mixtures(spectrum, below: float, scale: int, sums) -> list[Notch]:
    """Every sharp peak under the dot frequency: rosettes, and dots folded back by the scan.

    They are read from the page spectrum, finely enough for narrow notches. Each peak is
    lowered to the level around it, not beyond. Lettering and artwork can repeat too, so a
    peak well below the dots counts only where the inks can mix.
    """
    tones, fy, fx = spectrum
    n = len(fy)
    level = 2 * np.log(tones + 1e-6)
    radius = np.hypot(fy, fx)
    limit = below * scale
    inside = (radius > 0.25 * limit) & (radius < limit) & (fx > 2.5 / n) & (np.abs(fy) > 2.5 / n)
    best = {}
    for c in range(level.shape[2]):
        plane = level[..., c]
        around = (uniform_filter(plane, 25) * 625 - uniform_filter(plane, 9) * 81) / 544
        height = np.where(tones[..., c] > FAINTEST, plane - around, 0)
        for y, x in zip(*np.nonzero(inside & (maximum_filter(plane, 7) == plane) & (height > SHARP))):
            steps = np.array([-14, -10, 10, 14]) / n / radius[y, x]
            rows = np.clip(np.rint(y + fy[y, 0] * n * steps).astype(int), 0, n - 1)
            cols = np.clip(np.rint(x + fx[0, x] * n * steps).astype(int), 0, n // 2)
            if plane[y, x] - plane[rows, cols].max() > 1.5:  # not the streak of an edge
                on_axis = min(abs(fy[y, 0]), fx[0, x]) < 0.09 * radius[y, x]
                off_two, off_three = (np.hypot(at[:, 0] - fx[0, x], at[:, 1] - fy[y, 0]).min(initial=1)
                                      for at in sums)
                if radius[y, x] < ARTWORK * limit and off_two > 0.006 and off_three > 0.003:
                    continue
                if on_axis:
                    # Lines of text also repeat, along one axis. Dots repeat along both.
                    ty, tx = n // 2 - round(fx[0, x] * n), round(fy[y, 0] * n)
                    if tx < 0:
                        ty, tx = n - ty, -tx
                    if height[max(ty - 2, 0):ty + 3, max(tx - 2, 0):tx + 3].max() < SHARP:
                        continue
                left = np.exp(-height[y, x] / 2)
                best[y, x] = max(best.get((y, x), (0, 0)), (float(tones[y, x, c]), float(1 - left)))
    strongest = sorted(best.items(), key=lambda item: -item[1][0])[:MOST]
    return [Notch(float(fx[0, x] / scale), float(fy[y, 0] / scale), depth)
            for (y, x), (_, depth) in strongest]


def _jumps(image: np.ndarray, u: float, v: float, dots: float) -> np.ndarray:
    """Columns where the dot wave (u, v) is suddenly out of step, all the way down the page."""
    h, w = image.shape[:2]
    reach = round(2.5 / dots)
    apart = reach + 2
    down = np.exp(-2j * np.pi * v * np.arange(64)) * np.hanning(64)
    across = np.exp(-2j * np.pi * u * np.arange(w))

    def smooth(wave, size):
        return uniform_filter1d(wave.real, size) + 1j * uniform_filter1d(wave.imag, size)

    def row(y):
        part = image[y:y + 64].mean(2, dtype=np.float32)
        part = part - uniform_filter1d(part, 4 * reach, axis=1)
        wave = smooth(down @ part * across, 2 * reach)
        step = np.zeros(w, complex)
        step[apart:-apart] = wave[2 * apart:] * np.conj(wave[:-2 * apart])
        size = np.abs(step)
        return step / (size + np.median(size) + 1e-6)

    rows = np.linspace(0, h - 64, 40).astype(int)
    with ThreadPoolExecutor(workers()) as pool:
        step = sum(pool.map(row, rows)) / len(rows)
    usual = smooth(step / (np.abs(step) + 1e-9), 30 * reach)
    jump = np.abs(np.angle(step * np.conj(usual)))
    jump[np.abs(step) < 0.3] = 0
    return np.flatnonzero((jump == maximum_filter1d(jump, 8 * reach)) & (jump > 0.35))


def _evenly_spaced(places: np.ndarray, width: int) -> bool:
    """Seams come at a fixed distance; other disturbances do not."""
    if len(places) < 5:
        return False
    for first in places[:4]:
        for gap in np.unique(np.diff(places)):
            if width / 40 < gap < width / 4:
                off = (places - first) / gap
                fits = np.abs(off - np.round(off)) * gap < 0.02 * gap * (1 + np.abs(off) / 3)
                if fits.sum() >= max(5, 0.6 * len(places), 0.6 * width / gap):
                    return True
    return False


def _seams(image: np.ndarray, pattern: Pattern, dots: float) -> list[Seam]:
    """Scanners that join strips of the page can make the dots jump at every joint, which
    shows as thin broken lines. A jump smears each dot peak sideways, so the bands beside
    the peaks go as well, but only on scans that have such joints."""
    if min(image.shape[:2]) < 1000 or pattern.scale > 1:
        return []
    found = []
    for g in pattern.grids:
        if g.square and abs(g.frequency / dots - 1) < 0.1 and g.coverage > 0.3 * pattern.main.coverage:
            for u, v in g.points:
                u, v = (u, v) if u > 0 else (-u, -v)
                if (min(u, abs(v)) > 0.2 * dots and u > 0.5 * dots
                        and all(abs(v - o.fy) > 0.03 * dots for o in found)
                        and _evenly_spaced(_jumps(image, u, v, dots), image.shape[1])):
                    found.append(Seam(u, v))
    return found


def _grid_notches(grids: list[Grid], found: list[Notch], width: float) -> list[Notch]:
    """Notches for detected grids that the page-wide average is too faint to show."""
    extra = []
    for g in grids:
        for fx, fy in g.points:
            if all(min(np.hypot(fx - s * o.fx, fy - s * o.fy) for s in (1, -1)) > 1.5 * width for o in found):
                extra.append(Notch(fx, fy))
    return extra


def _worth(image: np.ndarray, notches: list[Notch], width: float, cutoff: float | None) -> tuple[list[Notch], float]:
    """Makes every cut only as deep as it helps the page as a whole.

    A narrow cut follows its wave over a long way. Where the wave is, it goes; but an edge of a letter
    holds a little of every wave, and there the cut draws lines beside it. So the wave is followed twice in
    the plain places of the page: over a short way, which is what can be seen there, and over the long way,
    which is what the cut takes. The depth with the least left over and drawn is used for the whole page,
    but never one that would draw visible lines where there is no wave.
    Also returns how much that is.
    """
    grey = image.mean(2, dtype=np.float32) * np.float32(255 / np.iinfo(image.dtype).max)
    h, w = grey.shape

    def blocks(part, k):
        rows, cols = part.shape[0] // k, part.shape[1] // k
        part = part[:rows * k, :cols * k]
        return sum(np.add.reduceat(part[i::k], np.arange(0, cols * k, k), 1) for i in range(k)) / k ** 2

    def soft(part, size):
        return gaussian_filter(part, size, truncate=3)

    def depth(notch):
        r = float(np.hypot(notch.fx, notch.fy))
        k = max(1, round(1 / r / 3))
        near, far = 0.8 / r / k, 1 / (2 * np.pi * width) / k
        smooth = soft(blocks(grey, k), 0.7 / r / k)
        size = 2 * round(2.2 * near) + 1
        plain = maximum_filter(smooth, size) - minimum_filter(smooth, size) < PLAIN
        plain[:size] = plain[-size:] = plain[:, :size] = plain[:, -size:] = False
        rows, cols = np.nonzero(plain)
        if len(rows) < 200:
            return notch.depth, 0.0
        some = np.linspace(0, len(rows) - 1, min(len(rows), 60000)).astype(int)
        rows, cols = rows[some], cols[some]
        across = np.exp(-2j * np.pi * notch.fx * np.arange(w)).astype(np.complex64)
        down = np.exp(-2j * np.pi * notch.fy * np.arange(h)).astype(np.complex64)
        wave = blocks(grey * across * down[:, None], k)
        m = max(1, int(far / 4))        # the long way is smooth, so fewer points are enough
        wide = blocks(wave, m)
        slope = np.clip((r / cutoff - START) / (1 - START), 0, 1) if cutoff else 0
        share = 2 * np.cos(slope * np.pi / 2)
        here = share * (soft(wave.real, near) + 1j * soft(wave.imag, near))[rows, cols]
        at = [np.minimum(part // m, n - 1) for part, n in zip((rows, cols), wide.shape)]
        cut = share * (soft(wide.real, far / m) + 1j * soft(wide.imag, far / m))[at[0], at[1]]

        def cost(d):
            left = np.maximum(np.abs(here - d * cut) - SEEN, 0) ** 2
            return float(np.mean(left + HARM * np.maximum(left - before, 0)))
        before = np.maximum(np.abs(here) - SEEN, 0) ** 2
        depths = np.linspace(0, 1, 21)
        costs = np.array([cost(d) for d in depths])
        best = min(notch.depth, float(depths[np.argmax(costs <= costs.min() * 1.02 + 1e-6)]))
        if cutoff:          # nothing but the cuts removes coarse bands, so there they may draw more
            lines = np.quantile(np.where(np.abs(here) < SEEN, np.abs(cut), 0), 0.98)
            most = max(DRAWN, HIDDEN * np.quantile(np.abs(here), 0.9))
            best = min(best, float(depths[depths * lines <= most][-1]))
        return best, cost(best)

    with ThreadPoolExecutor(min(4, workers())) as pool:
        deep = list(pool.map(depth, notches))
    return [replace(n, depth=d) for n, (d, _) in zip(notches, deep) if d > 0], sum(left for _, left in deep)


def _straight(notch: Notch) -> bool:
    return min(abs(notch.fx), abs(notch.fy)) < 0.05 * np.hypot(notch.fx, notch.fy)


def _dots(pattern: Pattern, image, strength: float) -> Filter:
    """Print dots, one ink or several: remove their frequency and all above it, and the
    separate peaks where inks mix. Detail that is coarser than the dots stays."""
    dots = _dot_frequency(pattern)
    finest, coarse = _coarser_ink(pattern, dots)
    cutoff = BELOW * finest / max(strength, 1.0)
    width = min(0.003, 0.009 * dots)
    spectrum = _page_spectrum(image, pattern.scale)
    notches = _mixtures(spectrum, BELOW * dots, pattern.scale, _ink_sums(pattern, dots)) if spectrum else []
    seams = _seams(image, pattern, dots) if pattern.kind in (patterns.SINGLE, patterns.ROSETTE) else []
    sums = _ink_sums(pattern, dots)
    local = [g for g in pattern.grids if g.frequency < cutoff and g.amplitude >= 3
             and g.coverage >= (0.03 if g.square else 0.25)
             and (g.frequency > ARTWORK * cutoff or not g.square or _not_lettering(g.points[0], pattern.scale, sums))]
    notches += coarse
    extra = _grid_notches(local, notches, width)
    chosen = Filter(cutoff, notches, width, seams)
    chosen.colour = COLOUR * dots / max(strength, 1.0)
    if pattern.kind != patterns.SINGLE:
        found = mixtures.find(pattern, dots)
        chosen.mixtures = mixtures.measure(found, image) if found else None
    if chosen.mixtures:
        extra = [replace(n, depth=LIGHT) if _straight(n) and np.hypot(n.fx, n.fy) < 0.8 * dots else n for n in extra]
    chosen.notches += extra
    return chosen


def _lines(pattern: Pattern, image, strength: float) -> Filter:
    """Parallel lines or bands already baked into the scan: only their own frequencies."""
    points = [Notch(fx, fy) for g in pattern.grids if g.amplitude > patterns.VISIBLE for fx, fy in g.points]
    return Filter(None, _exact(image, points[:16]))


def _exact(image: np.ndarray, notches: list[Notch]) -> list[Notch]:
    """Measure peak positions finely enough for a narrow notch."""
    n = min(1024, *image.shape[:2])
    window = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    total = np.zeros((n, n // 2 + 1), np.float32)
    ys, xs = (np.unique(np.linspace(0, s - n, 3).astype(int)) for s in image.shape[:2])
    for y in ys:
        for x in xs:
            part = image[y:y + n, x:x + n].mean(2, dtype=np.float32)
            total += np.abs(fft.rfft2((part - part.mean()) * window, workers=workers())) ** 2
    found = []
    reach = max(1, n // 256)  # as far as the detector can be off
    near = np.arange(-reach, reach + 1)
    for notch in notches:
        fx, fy = (notch.fx, notch.fy) if notch.fx >= 0 else (-notch.fx, -notch.fy)
        rows, cols = round(fy * n) + near, round(fx * n) + near
        box = total[np.ix_(rows % n, np.abs(cols) % (n // 2 + 1))]
        i, j = np.unravel_index(box.argmax(), box.shape)
        found.append(Notch(cols[j] / n, rows[i] / n))
    return found


def _stochastic(pattern: Pattern, image, strength: float) -> Filter:
    """Random dots have no fixed frequency, so all fine texture is averaged."""
    return Filter(0.27 / max(strength, 1.0))


ALGORITHMS: dict[str, Callable[[Pattern, np.ndarray, float], Filter]] = {
    patterns.SINGLE: _dots,
    patterns.ROSETTE: _dots,
    patterns.UNDERSAMPLED: _dots,
    patterns.SOFTENED: _dots,
    patterns.LINES: _lines,
    patterns.COARSE: _lines,
    patterns.STOCHASTIC: _stochastic,
}


def plan(image: np.ndarray, pattern: Pattern, settings: Settings = Settings(),
         force: bool = False) -> Filter | None:
    """The filter for this scan, or None if the scan must stay as it is.

    `force` also descreens a scan that only has dots in small or faint spots.
    """
    kind = pattern.kind
    if force and kind in FORCED:
        kind = patterns.SOFTENED if pattern.main.frequency > 0.35 else patterns.ROSETTE
    if kind not in ALGORITHMS or settings.strength <= 0:
        return None
    result = ALGORITHMS[kind](pattern, image, settings.strength)
    if result.notches and kind != patterns.LINES:         # stripes of the scanner cover the whole page anyway
        calculated = Filter(mixtures=result.mixtures)
        clean = apply_filter(image, calculated) if result.mixtures else image
        wide, left = _worth(clean, result.notches, result.width, result.cutoff)
        if not result.seams:        # the band at the seams is measured in widths of these cuts
            # Narrower cuts draw fainter lines beside letters, but they need a pattern that stays in step
            # across the page.
            thin, more = _worth(clean, result.notches, THIN, result.cutoff)
            if more <= THIN_COSTS * left + 1e-6:
                wide, result.width = thin, THIN
        result.notches = wide
    result.strength, result.sharpen = settings.strength, settings.sharpen
    return result


def leftovers(result: np.ndarray, scan: np.ndarray, pattern: Pattern, chosen: Filter) -> Filter:
    """What removes the pattern that is still in a `result` made from the scan another way: the
    same narrow cuts, and the dots and their mixtures as far as they show in the result."""
    dots = _dot_frequency(pattern)
    found = mixtures.find(pattern, dots, single=True)
    notches = chosen.notches + [Notch(*at, depth=0.8) for at in _echoes(pattern, dots, chosen.width)]
    return Filter(BEYOND * dots, notches, chosen.width, strength=chosen.strength, colour=chosen.colour,
                  mixtures=mixtures.measure(found, scan, result) if found else None)


def _echoes(pattern: Pattern, dots: float, width: float) -> list[tuple[float, float]]:
    """Dots with sharp edges hold finer waves too. Those too fine for the pixels come back as coarse
    ones: here all up to the fourth that land below the dots."""
    found = []
    for g in pattern.grids:
        if g.square and 0.9 < g.frequency / dots < 1.15 and g.coverage > 0.1 * pattern.main.coverage:
            a, b = np.array(g.points[:2])
            for i, j in ((2, 0), (0, 2), (1, 1), (1, -1), (3, 0), (0, 3), (2, 1), (2, -1), (1, 2), (1, -2),
                         (4, 0), (0, 4), (2, 2), (2, -2), (3, 1), (3, -1), (1, 3), (1, -3)):
                at = i * a + j * b
                back = at - np.round(at)
                if np.abs(back - at).max() > 0.5 and 0.6 < np.hypot(*back) / dots < 1:
                    # wider than one notch, for an echo is less sharp than the dots
                    found += [tuple(back + width * np.array(off)) for off in ((0, 0), (1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5))]
    return found


# ------------------------------------------------------------ applying it

def apply_filter(image: np.ndarray, chosen: Filter, progress: Progress | None = None,
                 scan: np.ndarray | None = None) -> np.ndarray:
    """Convolve the complete image with the filter.

    The ink dots are read from the `scan`, if the image is something already made from it.

    The work is cut into overlapping blocks so that all cores are busy and memory stays
    low. Every block gets the same filter and overlaps by more than the filter's reach,
    so the result is that of one pass over the whole image, without seams.
    """
    h, w, channels = image.shape
    pad = chosen.reach
    size = fft.next_fast_len(max(1024, 4 * pad), real=True)
    if chosen.mixtures:
        while size % chosen.mixtures.step:
            size = fft.next_fast_len(size + 1, real=True)
    step = size - 2 * pad
    response = chosen.response(np.fft.fftfreq(size).astype(np.float32)[:, None],
                               np.fft.rfftfreq(size).astype(np.float32)[None, :])
    top = np.float32(np.iinfo(image.dtype).max)

    def rows_of(start, length):
        """Indexes start - pad .. start + step + pad, mirrored at the edges."""
        at = np.arange(start - pad, start - pad + size) % (2 * length)
        return np.where(at < length, at, 2 * length - 1 - at)

    coloured = chosen.colour and channels == 3
    if coloured:
        across = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :])
        softer = np.cos(np.clip((across / chosen.colour - START) / (1 - START), 0, 1) * np.pi / 2)
        softer = (1 - min(chosen.strength, 1.0) * (1 - softer)).astype(np.float32)

    out = card.attempt(card.apply_filter, image, chosen, scan, size, pad, response, softer if coloured else None, GREY,
                       rows_of, progress)
    if out is not None:
        return out
    out = np.empty_like(image)
    if chosen.mixtures:
        reader = mixtures.Reader(chosen.mixtures, size)

    def block(place):
        y, x, wanted = place
        here = np.ix_(rows_of(y, h), rows_of(x, w))
        parts = []
        for c in wanted:
            part = fft.rfft2(image[..., c][here].astype(np.float32) / top, overwrite_x=True)
            if chosen.mixtures:
                dots = part if scan is None else fft.rfft2(scan[..., c][here].astype(np.float32) / top, overwrite_x=True)
                mixtures.subtract(reader, dots, c, part, min(chosen.strength, 1.0))
            parts.append(part)
        if coloured:       # printed dots are uneven, which shows as coloured grain; the eye needs no fine colour
            grey = sum(share * part for share, part in zip(GREY, parts))
            parts = [grey + (part - grey) * softer for part in parts]
        for c, part in zip(wanted, parts):
            part = fft.irfft2(part * response, s=(size, size), overwrite_x=True) * top
            target = out[y:y + step, x:x + step, c]
            part = part[pad:pad + target.shape[0], pad:pad + target.shape[1]]
            # The file format holds no tones beyond black and white.
            target[...] = np.clip(part + 0.5, 0, top)

    together = [range(channels)] if coloured else [(c,) for c in range(channels)]
    places = [(y, x, c) for y in range(0, h, step) for x in range(0, w, step) for c in together]
    with ThreadPoolExecutor(workers()) as pool:
        waiting = [pool.submit(block, place) for place in places]
        try:
            for done, job in enumerate(waiting, 1):
                job.result()
                if progress:
                    progress(done / len(waiting))
        finally:
            for job in waiting:
                job.cancel()
    return out


_kept: dict[int, tuple[weakref.ref, dict]] = {}


def _once(image: np.ndarray, what, make):
    """Filter and Reverse print need the same first steps, so with "Both" they are made only once.
    What is made is kept as long as the scan itself."""
    number = id(image)
    if number not in _kept or _kept[number][0]() is not image:
        _kept[number] = weakref.ref(image, lambda gone: _forget(number, gone)), {}
    made = _kept[number][1]
    if what not in made:
        made[what] = make()
    return made[what]


def _forget(number: int, gone: weakref.ref):
    if _kept and number in _kept and _kept[number][0] is gone:      # nothing is left of it when the program ends
        del _kept[number]


def _signature(pattern: Pattern) -> tuple:
    return pattern.kind, pattern.scale, tuple(pattern.grids)


def _without_lines(result: np.ndarray, scan: np.ndarray, pattern: Pattern, strength: float) -> np.ndarray:
    if ALGORITHMS.get(pattern.kind) is not _dots:
        return result
    return steady.remove(result, scan, pattern, _dot_frequency(pattern), strength)


def filtered(image: np.ndarray, pattern: Pattern, strength: float, force: bool = False,
             progress: Progress | None = None) -> tuple[Filter | None, np.ndarray]:
    """The filter for this scan and the filtered scan, without sharpening."""
    def make():
        chosen = plan(image, pattern, Settings(strength), force)
        if chosen is None:
            return chosen, image
        return chosen, _without_lines(apply_filter(image, chosen, progress), image, pattern, strength)
    return _once(image, ("filtered", _signature(pattern), strength, force), make)


def method_used(pattern: Pattern, settings: Settings, force: bool = False) -> str:
    """"filter" or "reverse". Patterns without print dots always get the filter."""
    from . import reverse
    return "reverse" if settings.method == "reverse" and reverse.handles(pattern, force) else "filter"


def process(image: np.ndarray, pattern: Pattern, settings: Settings = Settings(),
            force: bool = False, progress: Progress | None = None) -> np.ndarray:
    """Descreen a complete scan. The result has its size. A scan without moiré is returned as the same object."""
    return joints.fit(_process(image, pattern, settings, force, progress), image.shape)


def _process(image, pattern, settings, force, progress) -> np.ndarray:
    if progress:
        progress(0.0)
    if settings.strength > 0 and (pattern.kind in ALGORITHMS or force and pattern.kind in FORCED):
        scan = image
        found = _once(scan, ("joints", _signature(pattern)), lambda: joints.find(scan, pattern))
        if found:
            whole, share = progress, 0.3 if settings.method == "filter" else 0.03
            image = _once(scan, ("mended", found), lambda: joints.mend(
                scan, found, whole and (lambda done: whole(share * done))))
            progress = whole and (lambda done: whole(share + (1 - share) * done))
    if method_used(pattern, settings, force) == "reverse":
        from . import reverse
        return reverse.process(image, pattern, settings, force, progress)
    if not settings.sharpen:
        result = filtered(image, pattern, settings.strength, force, progress)[1]
        if progress:
            progress(1.0)
        return result
    chosen = plan(image, pattern, settings, force)
    if chosen is None:
        return image
    return _without_lines(apply_filter(image, chosen, progress), image, pattern, settings.strength)
'''


# ------------------------------------------------------------ descreen.files
PARTS['descreen.files'] = r'''"""Reading and writing scans without losing resolution, colour profile or metadata."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None  # large scans are normal here

EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
SUFFIXES = {"filter": "_clean_filter", "reverse": "_clean_reverse"}


@dataclass
class Scan:
    pixels: np.ndarray            # H×W×C, uint8 or uint16
    mode: str
    info: dict = field(default_factory=dict)

    @property
    def dpi(self) -> float | None:
        dpi = self.info.get("dpi")
        return float(dpi[0]) if dpi and dpi[0] > 1 else None


def load(path: str | Path) -> Scan:
    with Image.open(path) as image:
        info = {k: image.info[k] for k in ("dpi", "icc_profile") if image.info.get(k)}
        image = ImageOps.exif_transpose(image)
        exif = image.getexif().tobytes()
        if exif:
            info["exif"] = exif
        if image.mode in ("1", "P", "PA", "RGBA", "LA", "YCbCr", "LAB", "HSV"):
            if image.mode == "1":
                image = image.convert("L")
            elif image.has_transparency_data:
                flat = Image.new("RGBA", image.size, "white")
                flat.alpha_composite(image.convert("RGBA"))
                image = flat.convert("RGB")
            else:
                image = image.convert("RGB")
        if image.mode.startswith("I;16"):
            pixels, mode = np.asarray(image).astype(np.uint16), "I;16"
        elif image.mode in ("L", "RGB", "CMYK"):
            pixels, mode = np.asarray(image), image.mode
        else:
            raise ValueError(f"unsupported pixel format {image.mode}")
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    return Scan(pixels, mode, info)


def save(path: str | Path, scan: Scan, source: str | Path | None = None) -> None:
    path = Path(path)
    if source and path.exists() and path.samefile(source):
        raise ValueError("this would overwrite the original scan; choose another name")
    kind = path.suffix.lower()
    if kind not in EXTENSIONS:
        raise ValueError(f"unsupported file type '{path.suffix}'")
    pixels = scan.pixels[..., 0] if scan.pixels.shape[2] == 1 else scan.pixels
    options = dict(scan.info)
    if kind in (".jpg", ".jpeg", ".webp", ".bmp") and pixels.dtype == np.uint16:
        pixels = (pixels // 257).astype(np.uint8)
    image = Image.fromarray(pixels, "CMYK") if scan.mode == "CMYK" else Image.fromarray(pixels)
    if scan.mode == "CMYK" and kind in (".png", ".bmp", ".webp"):
        raise ValueError("CMYK scans can be saved as JPEG or TIFF only")
    if kind in (".jpg", ".jpeg"):
        options.update(quality=97, subsampling=0)
    elif kind in (".tif", ".tiff"):
        options.update(compression="tiff_lzw")
        options.pop("exif", None)  # its TIFF tags would clash with the new file's own
    elif kind == ".webp":
        options.update(quality=97)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, **options)


def default_output(source: str | Path, folder: str | Path | None = None, method: str = "filter") -> Path:
    source = Path(source)
    return Path(folder or source.parent) / f"{source.stem}{SUFFIXES[method]}{source.suffix}"


def scans_in(folder: str | Path) -> list[Path]:
    # "_clean" was used up to 0.8.3, the AI endings only in 0.17.0
    made_here = ("_clean", "_clean_ai_bendel", "_clean_ai_colords", *SUFFIXES.values())
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.stem.endswith(made_here))


SUBFOLDER = "clean"


def chosen_scans(items) -> tuple[list[Path], int]:
    """The scans in a mix of files and folders, each once, and how many files are no scans."""
    found, other = {}, 0
    for item in map(Path, items):
        inside = scans_in(item) if item.is_dir() else [item] if item.suffix.lower() in EXTENSIONS else None
        if inside is None:
            other += 1
        for path in inside or ():
            found.setdefault(path.absolute(), path)
    return list(found.values()), other


def target_folders(paths: list[Path], place: str = "subfolder", picked: Path | None = None) -> list[Path]:
    """Where the result of each scan goes: into a "subfolder" beside it, the "same" folder, or the "picked" one.

    Scans from different folders often have the same name. In a picked folder those go into
    subfolders named after where they come from, so that none replaces another.
    """
    if place == "same":
        return [path.parent for path in paths]
    if place == "subfolder":
        return [path.parent / SUBFOLDER for path in paths]
    names = [path.name.lower() for path in paths]
    given: dict[str, Path] = {}         # subfolder -> the folder it stands for
    targets = []
    for path, name in zip(paths, names):
        if names.count(name) == 1:
            targets.append(picked)
            continue
        base = path.absolute().parent.name or "scans"
        label, n = base, 1
        while given.setdefault(label.lower(), path.absolute().parent) != path.absolute().parent:
            n += 1
            label = f"{base} ({n})"
        targets.append(picked / label)
    return targets
'''


# ------------------------------------------------------------ descreen.grain
PARTS['descreen.grain'] = r'''"""Grain: what is left when the dots are gone, because printed dots are uneven in size and shape.

It is random, so it cannot be calculated from the dot grid. But its strength at every
frequency and tone can be measured in the calm places of the page. The picture is cut into
small overlapping squares, each is split into frequencies, and what is no stronger than the
grain is taken out, while lines and edges stand far above it and stay.

Rule: one table for the page and one formula for every square, from first to last.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter

from . import patterns

TONES = np.array([0, .1, .2, .35, .55, .8, 1.0], np.float32)
PLAIN = .02                      # squares with more change than this between their quarters hold a picture
CALM, CALM_SHARE = .3, .1485     # the quietest 30% of the plain squares; for pure grain, up to this share of its power
KEEP = .45                       # of the grain; with less, patches and streaks appear, as in a strongly compressed JPEG
TOGETHER = 1.4                   # neighbouring frequencies decide together; if each decides alone, streaks appear
MOST = 500.0                     # times the grain: a strong frequency speaks for its neighbours only up to this
ENOUGH = 200                     # squares, to measure a tone


def _share(tone):
    at = np.interp(tone, TONES, np.arange(len(TONES)))
    return np.clip(1 - np.abs(at[..., None] - np.arange(len(TONES))), 0, 1).astype(np.float32)


def _squares(plane, n, step):
    return np.lib.stride_tricks.sliding_window_view(plane, (n, n))[::step, ::step]


def _measure(plane, n):
    squares = _squares(plane, n, n // 2).reshape(-1, n, n)
    squares = squares[::max(1, len(squares) // 60000)]
    coarse = squares.reshape(-1, 4, n // 4, 4, n // 4).mean((2, 4))
    squares = squares[coarse.std((1, 2)) < PLAIN]        # letters, edges and texture would pass for strong grain
    if len(squares) < ENOUGH:
        return None
    tone = squares.mean((1, 2))
    power = fft.dctn(squares, axes=(1, 2), norm="ortho", workers=patterns.workers()) ** 2
    nearest = np.abs(tone[:, None] - TONES).argmin(1)
    known = [k for k in range(len(TONES)) if (nearest == k).sum() >= ENOUGH]
    if not known:
        return None
    table = {k: np.quantile(power[nearest == k], CALM, axis=0) / CALM_SHARE for k in known}
    return np.stack([table[min(known, key=lambda j: abs(j - k))] for k in range(len(TONES))]).astype(np.float32)


def remove(plane: np.ndarray, dots: float, strength: float = 1.0) -> np.ndarray:
    """Takes the grain out of one plane of brightness, 0..1. `dots` is the dot frequency."""
    n = 16
    while n * dots < 2.8:
        n *= 2
    step = n // 4
    h, w = plane.shape
    if min(h, w) < 2 * n:
        return plane
    table = _measure(plane, n)
    if table is None:
        return plane
    full = np.pad(plane.astype(np.float32), ((n, 2 * n), (n, 2 * n)), mode="symmetric")
    window = np.hanning(n + 2)[1:-1].astype(np.float32)
    window = np.outer(window, window)

    def row(y):
        squares = _squares(full[y:y + n], n, step)[0]
        parts = fft.dctn(squares, axes=(1, 2), norm="ortho")
        grain = np.tensordot(_share(squares.mean((1, 2))), table, 1)
        over = np.minimum(parts ** 2 / np.maximum(grain, 1e-12), MOST)
        over[:, 0, 0] = 1                                    # the tone itself
        over = gaussian_filter(over, (0, TOGETHER, TOGETHER), mode="nearest")
        stay = np.maximum(1 - strength / np.maximum(over, 1e-6), KEEP)
        stay[:, 0, 0] = 1
        parts = fft.idctn(parts * stay, axes=(1, 2), norm="ortho") * window
        out, weight = np.zeros((n, full.shape[1]), np.float32), np.zeros(full.shape[1], np.float32)
        for first in range(4):
            some = parts[first::4]
            left = first * step
            out[:, left:left + len(some) * n] += some.transpose(1, 0, 2).reshape(n, -1)
            weight[left:left + len(some) * n] += np.tile(window[n // 2], len(some))
        return y, out, weight

    total = np.zeros_like(full)
    weight = np.zeros_like(full)
    with ThreadPoolExecutor(patterns.workers()) as pool:
        for y, out, across in pool.map(row, range(0, full.shape[0] - n + 1, step)):
            total[y:y + n] += out
            weight[y:y + n] += np.outer(window[:, n // 2] / window[n // 2, n // 2], across)
    return (total / np.maximum(weight, 1e-6))[n:n + h, n:n + w]
'''


# ------------------------------------------------------------ descreen.joints
PARTS['descreen.joints'] = r'''"""Before the descreen: puts back rows of pixels that the scanner lost.

A contact scanner reads the page with a row of small sensors. Where two of them meet, a row of
pixels can be missing. The print dots are then out of step by one pixel, which stays visible as a
thin dotted line after any descreen. The joints are straight, evenly spaced lines across the whole
page, tilted if the scan was straightened later.

Each lost row is inserted again, so everything below it returns to its place. Only that row and the
one beside it, in which straightening has mixed both sides, are calculated from the rows around
them. The page is then one row longer for each joint, so after the descreen it is brought back to the size of the scan (fit), which
keeps every place within a pixel of where the scan has it.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from .patterns import Pattern, workers

PIECE = 32        # columns that are read together when the dots are followed
APART = 6         # rows above and below a line that are compared
TILTS = np.arange(-.03, .0301, .00125)
MOVES = np.arange(-1.6, 1.61, .1)
STANDS_OUT = 8    # how far the joints rise above the same lines moved elsewhere, in their usual variation
NEARLY = .35      # of a row: a joint that lost clearly more or less than one row is left alone
REACH = 6         # pixels around a lost one that it is calculated from
WIDE = 256        # columns that are calculated together


@dataclass(frozen=True)
class Joints:
    rows: tuple[float, ...]    # where the joints cross the middle column; the row there and those below are too high
    tilt: float                # rows down for each column to the left
    sideways: bool = False     # the joints run down the page, so rows and columns change places

    def across(self, width: int) -> np.ndarray:
        """First row below each joint, for every column: joints x columns."""
        slope = self.tilt * (np.arange(width) - width / 2)
        return np.rint(np.array(self.rows)[:, None] - slope).astype(int)


def fit(page: np.ndarray, shape: tuple) -> np.ndarray:
    """The page at this height and width again. Done after the descreen, when no fine dots are left to suffer from it."""
    if page.shape == shape:
        return page
    top = np.iinfo(page.dtype).max

    def one(c):
        plane = Image.fromarray(page[..., c].astype(np.float32)).resize((shape[1], shape[0]), Image.Resampling.LANCZOS)
        return np.clip(np.asarray(plane) + .5, 0, top).astype(page.dtype)

    with ThreadPoolExecutor(workers()) as pool:
        return np.stack(list(pool.map(one, range(page.shape[2]))), 2)


def _turns(grey: np.ndarray, dots: np.ndarray) -> np.ndarray:
    """How far each dot wave is out of step between the rows above and below: waves x rows x pieces."""
    h, w = grey.shape
    pieces = w // PIECE
    cut = grey[:, :pieces * PIECE].reshape(-1, PIECE)
    window = np.hanning(PIECE + 2)[1:-1]
    x, y = np.arange(PIECE), np.arange(h)
    waves = window[:, None] * np.exp(-2j * np.pi * x[:, None] * dots[None, :, 0])
    # Matrix products use all cores by themselves, so they never run inside the pool.
    parts = cut @ np.concatenate([waves.real, waves.imag], 1).astype(np.float32)

    def one(n):
        z = (parts[:, n] + 1j * parts[:, n + len(dots)]).reshape(h, pieces)
        z = z * np.exp(-2j * np.pi * dots[n, 1] * y)[:, None]
        z = gaussian_filter1d(z.real, 2.0, axis=0) + 1j * gaussian_filter1d(z.imag, 2.0, axis=0)
        turn = np.zeros(z.shape, np.complex64)
        turn[APART:-APART] = z[2 * APART:] * z[:-2 * APART].conj()
        size = np.abs(turn)
        return turn / (size + np.median(size) + 1e-6)

    with ThreadPoolExecutor(workers()) as pool:
        return np.array(list(pool.map(one, range(len(dots)))))


def _comb(gains: np.ndarray, least: int) -> tuple[float, float, float] | None:
    """The evenly spaced rows that gain most: (strength, spacing, first row)."""
    h = len(gains)
    gains = gains - np.median(gains)
    above = np.clip(gains, 0, None) / (1.48 * np.median(np.abs(gains)) + 1e-3)
    beyond = np.append(above, 0)
    best = None
    for spacing in np.arange(least, h / 2.5, .25):
        teeth = np.arange(int(np.ceil(h / spacing)))
        rows = np.rint(np.arange(int(spacing))[:, None] + teeth * spacing).astype(int)
        # No comb can be worth more than all it touches, so most of them need no closer look.
        most = beyond[np.minimum(rows, h)].sum(1) / np.sqrt((rows < h).sum(1))
        worth = np.flatnonzero(most * 1.000001 > (best[0] if best else -1))
        if not len(worth):
            continue
        rows = rows[worth]
        inside = rows < h
        heights = np.where(inside, above[np.minimum(rows, h - 1)], np.nan)
        shown = np.nanmedian(heights, axis=1, keepdims=True)
        # One strong line is not a comb: most of the joints have to show, and none counts for much more.
        value = np.nansum(np.minimum(heights, 2 * shown), axis=1) / np.sqrt(inside.sum(1))
        n = int(value.argmax())
        if best is None or value[n] > best[0]:
            best = float(value[n]), float(spacing), float(worth[n])
    return best


def _search(grey: np.ndarray, dots: np.ndarray):
    """(how clearly they stand out, tilt, spacing, first row, how far the page below a joint has moved) of the likeliest joints."""
    turns = _turns(grey, dots)
    h, pieces = turns.shape[1:]
    middle = (np.arange(pieces) + .5) * PIECE - grey.shape[1] / 2
    back = np.exp(2j * np.pi * MOVES[:, None] * dots[None, :, 1])            # moves x waves

    def at(tilt):
        total = np.zeros(turns.shape[:2], complex)
        for n, x in enumerate(middle):
            total += np.roll(turns[:, :, n], int(np.rint(tilt * x)), axis=1)
        return total / pieces

    def gained(total):
        gains = (back @ total).real / len(dots) - total.real.mean(0)         # moves x rows
        gains[:, :2 * APART] = gains[:, -2 * APART:] = 0
        return gaussian_filter1d(gains, 1.5, axis=1)

    with ThreadPoolExecutor(workers()) as pool:
        every = list(pool.map(at, TILTS))
    every = [gained(total) for total in every]
    lost = int(np.argmin(np.abs(MOVES + 1)))
    # A lost row is looked for; whether the move really is one row is checked afterwards.
    strengths = [np.sort(g[lost])[-h // 100:].sum() for g in every]
    best = None
    for n in np.argsort(strengths)[::-1][:3]:
        comb = _comb(every[n][lost], 200)
        if comb and (best is None or comb[0] > best[0]):
            best = (*comb[:1], float(TILTS[n]), *comb[1:], every[n])
    if best is None:
        return None
    _, tilt, spacing, first, gains = best
    rows = np.rint(np.arange(first, h, spacing)).astype(int)
    move = float(MOVES[gains[:, rows].mean(1).argmax()])

    # The same again in finer steps, all joints together: a joint is followed over the whole width.
    gain = (turns * back[lost][:, None, None]).real.mean(0) - turns.real.mean(0)
    gain = gaussian_filter1d(gain, 2.0, axis=0)
    numbers, column = np.arange(len(rows))[:, None], np.arange(pieces)

    def along(option):
        t, s, f = option
        at = np.rint(f + s * numbers - t * middle).astype(int)
        return float(np.where((at > APART) & (at < h - APART), gain[np.clip(at, 0, h - 1), column], 0).mean())

    fine = [(tilt + t, spacing + s, first + f) for t in np.arange(-4, 5) * .0003
            for s in np.arange(-.5, .51, .125) for f in np.arange(-4, 4.1, .5)]
    with ThreadPoolExecutor(workers()) as pool:
        tilt, spacing, first = fine[int(np.argmax(list(pool.map(along, fine))))]
    if abs(move + 1) >= NEARLY:
        return 0., float(tilt), float(spacing), float(first), move

    # The same lines are tried at other places on the page. Real joints show at one place only, even when each one is faint.
    def shown(start):
        teeth = np.arange(start % spacing, h, spacing)[:, None]
        best = -np.inf
        for t in np.arange(-3, 4) * .0004:
            for f in range(-3, 4):
                at = np.rint(teeth + f - (tilt + t) * middle).astype(int)
                sure = (at > APART) & (at < h - APART)
                best = max(best, float(gain[np.clip(at, 0, h - 1), column][sure].mean()))
        return best

    with ThreadPoolExecutor(workers()) as pool:
        here, *others = pool.map(shown, [first, *(first + spacing * np.arange(2, 13) / 14)])
    clear = (here - np.median(others)) / (np.std(others) + .004) if here > 0 else 0.
    return float(clear), float(tilt), float(spacing), float(first), move


def _known(image: np.ndarray, rows: np.ndarray, columns: np.ndarray, down: np.ndarray, reach: int = REACH) -> np.ndarray:
    """The pixels at these distances around each place: places x pixels x channels."""
    h, w = image.shape[:2]
    at = np.clip(rows[:, None, None] + down[None, :, None], 0, h - 1)
    across = np.clip(columns[:, None, None] + np.arange(-reach, reach + 1), 0, w - 1)
    return image[at, across].reshape(len(rows), -1, image.shape[2])


def _surprise(grey: np.ndarray, rows: np.ndarray, columns: np.ndarray, down: np.ndarray, weights) -> np.ndarray:
    known = _known(grey[..., None], rows, columns, down)[..., 0]
    usual = known.mean(1)
    return np.abs(grey[np.clip(rows, 0, len(grey) - 1), columns] - usual - (known - usual[:, None]) @ weights)


def _place(grey: np.ndarray, tilt: float, spacing: float, first: float) -> tuple[Joints, float]:
    """The exact rows, and how clearly they show there. A row is easy to foresee from those above it until a joint lies between, and
    from those below it in the same way."""
    h, w = grey.shape
    generator = np.random.default_rng(0)
    rows, columns = generator.integers(20, h - 20, 20000), generator.integers(REACH, w - REACH, 20000)
    above, below = np.arange(-REACH, 0), np.arange(1, REACH + 1)
    weights = {}
    for name, down in (("above", above), ("below", below)):
        known = _known(grey[..., None], rows, columns, down)[..., 0]
        usual = known.mean(1, keepdims=True)
        known, wanted = known - usual, grey[rows, columns] - usual[:, 0]
        same = 1 / np.sqrt((known ** 2).mean(1) + 20)           # lettering does not decide
        known, wanted = known * same[:, None], wanted * same
        weights[name] = np.linalg.solve(known.T @ known + np.eye(known.shape[1]) * 20, known.T @ wanted)
    teeth = np.arange(first, h - 3, spacing)
    columns = np.arange(REACH, w - REACH, 7)
    off = columns - w / 2
    span = np.arange(-9, 10)                                   # rows around the rough place
    base = np.rint(teeth[:, None] - tilt * off).astype(int)      # joints x columns
    maps = {}
    for name, down in (("above", above), ("below", below)):
        at = (base[..., None] + span).reshape(-1)
        error = _surprise(grey, at, np.broadcast_to(columns[None, :, None], (*base.shape, len(span))).reshape(-1), down,
                          weights[name]).reshape(*base.shape, len(span))
        maps[name] = np.minimum(error / (np.median(error, axis=-1, keepdims=True) + 1), 6)
    numbers = np.arange(len(teeth)) - (len(teeth) - 1) / 2
    joint, column = np.ogrid[:len(teeth), :len(columns)]

    def value(more_tilt, more_space, shift):
        line = teeth[:, None] + shift + more_space * numbers[:, None] - (tilt + more_tilt) * off
        at = np.rint(line).astype(int) - base + 9
        sure = (at > 2) & (at < len(span) - 3)
        at = np.clip(at, 3, len(span) - 4)
        a, b = (lambda o: maps["above"][joint, column, at + o]), (lambda o: maps["below"][joint, column, at + o])
        return float(((a(0) + a(1) - 2 * a(-1) + b(0) + b(-1) - 2 * b(1)) * sure).mean())

    options = [(t / w, s, d) for t in np.arange(-2, 2.1, .5) for s in (-.25, -.125, 0, .125, .25)
               for d in np.arange(-2, 2.1, .25)]
    with ThreadPoolExecutor(workers()) as pool:
        best = options[int(np.argmax(list(pool.map(lambda o: value(*o), options))))]
    return Joints(tuple(float(r) for r in teeth + best[2] + best[1] * numbers), tilt + best[0]), value(*best)


def find(image: np.ndarray, pattern: Pattern) -> Joints | None:
    """The joints where a row is missing, or None. They show only where the scan holds print dots."""
    if pattern.scale > 1 or not pattern.grids or min(image.shape[:2]) < 900:
        return None
    from .engine import _dot_frequency
    dots = _dot_frequency(pattern)
    points = []             # one wave for each direction: a fainter one close to it would be read as the strong one
    for g in sorted(pattern.grids, key=lambda g: -g.amplitude * g.coverage):
        if g.square and abs(g.frequency / dots - 1) < .1 and g.coverage > .3 * pattern.main.coverage:
            points += [p for p in g.points if all(min(np.hypot(p[0] - s * q[0], p[1] - s * q[1]) for s in (1, -1)) > .05
                                                  for q in points)]
    if not points:
        return None
    points = np.array(points)
    grey = image.mean(2, dtype=np.float32) * np.float32(255 / np.iinfo(image.dtype).max)
    for sideways in (False, True):
        page, waves = (np.ascontiguousarray(grey.T), points[:, ::-1]) if sideways else (grey, points)
        found = _search(page, waves)
        if found and found[0] > STANDS_OUT:
            place, _ = _place(page, *found[1:4])
            return Joints(place.rows, place.tilt, sideways)
    return None


def _learn(known: np.ndarray, wanted: np.ndarray, start=None, firm: float = .1) -> np.ndarray:
    """Weights that give the wanted pixels from the known ones, for each channel."""
    same = 1 / np.sqrt((known ** 2).mean((1, 2)) + 20)[:, None]
    out = []
    for c in range(known.shape[2]):
        x, y = known[..., c] * same, wanted[..., c] * same
        if start is not None:
            y = y - x @ start[c]
        square = x.T @ x
        square[np.diag_indices_from(square)] += firm * len(x)
        out.append(np.linalg.solve(square, x.T @ y) + (0 if start is None else start[c]))
    return np.array(out, np.float32)


AROUND = np.array([o for o in range(-REACH, REACH + 2) if o not in (0, 1)])       # rows beside the two calculated ones


def _examples(image, rows, columns):
    known = _known(image, rows, columns, AROUND)
    usual = known.mean(1, keepdims=True)
    wanted = np.stack([image[np.clip(rows + o, 0, len(image) - 1), columns] for o in (0, 1)], 1)
    return known - usual, wanted - usual, usual


def mend(image: np.ndarray, joints: Joints, tell=None) -> np.ndarray:
    """The page with the lost rows put back."""
    if joints.sideways:
        turned = mend(np.ascontiguousarray(image.transpose(1, 0, 2)), Joints(joints.rows, joints.tilt), tell)
        return np.ascontiguousarray(turned.transpose(1, 0, 2))
    h, w, channels = image.shape
    top = np.iinfo(image.dtype).max
    lines = joints.across(w)                                        # first row below each joint
    count = len(lines)
    rows = np.arange(h + count)[:, None]
    source = rows - sum((rows > line + k) for k, line in enumerate(lines))
    columns = np.arange(w)
    out = image[np.clip(source, 0, h - 1), columns]
    del source, rows

    generator = np.random.default_rng(0)
    some = generator.integers(REACH + 2, h - REACH - 4, 30000), generator.integers(REACH, w - REACH, 30000)
    tones = np.float32(255 / top)
    everywhere = _learn(*_examples(image.astype(np.float32) * tones, *some)[:2], firm=.001)
    wide = min(WIDE, w)
    starts = np.unique(np.r_[np.arange(0, w - wide, wide // 2), w - wide])
    share = (np.hanning(wide + 2)[1:-1] + 1e-3)[:, None, None]
    beside = np.r_[np.arange(-36, -REACH - 2, 2), np.arange(REACH + 3, 37, 2)]        # rows to learn from

    def piece(job):
        k, x = job
        line = lines[k, x:x + wide] + k
        first = max(int(line.min()) - 50, 0)
        x0, x1 = max(x - REACH, 0), min(x + wide + REACH, w)
        part = out[first:int(line.max()) + 52, x0:x1].astype(np.float32) * tones
        if len(part) < 100:                                          # at the edge of the page
            part = np.pad(part, ((0, 100 - len(part)), (0, 0), (0, 0)), mode="edge")
        whole = lines[k, x0:x1] + k - first                          # the lost rows are not known yet
        at = np.arange(x1 - x0)
        ends = [part[np.clip(whole + o, 0, len(part) - 1), at] for o in (-1, 2)]
        for o in (0, 1):
            part[np.clip(whole + o, 0, len(part) - 1), at] = (ends[0] * (2 - o) + ends[1] * (o + 1)) / 3
        line, across = line - first, np.arange(x - x0, x - x0 + wide)
        there = (line + beside[:, None]).ravel()
        inside = (there > REACH) & (there < len(part) - REACH - 2)
        examples = _examples(part, there[inside], np.tile(across, len(beside))[inside])[:2]
        known, _, usual = _examples(part, line, across)
        return examples, known, usual

    weight = np.zeros((w, 1, 1), np.float32)
    for x in starts:
        weight[x:x + wide] += share
    work = [(k, x) for k in range(count) for x in starts]
    from . import card
    total = card.attempt(card.lost_rows, out, lines, work, wide, beside, everywhere, share[:, 0, 0], tones, tell)
    if total is None:
        total = np.zeros((count, w, 2, channels), np.float32)
        ahead = 2 * workers()
        with ThreadPoolExecutor(workers()) as pool:
            for n in range(0, len(work), ahead):
                for (k, x), (examples, known, usual) in zip(work[n:n + ahead], pool.map(piece, work[n:n + ahead])):
                    weights = _learn(*examples, everywhere)          # matrix products: outside the pool
                    made = np.stack([known[..., c] @ weights[c] for c in range(channels)], 2) + usual
                    total[k, x:x + wide] += made * share
                if tell:
                    tell(min(1.0, (n + ahead) / len(work)))
    made = np.clip(total / weight / tones + .5, 0, top).astype(image.dtype)
    for k, line in enumerate(lines):
        for o in (0, 1):
            inside = (line + k + o >= 0) & (line + k + o < h + count)
            out[(line + k + o)[inside], columns[inside]] = made[k, inside, o]
    return out
'''


# ------------------------------------------------------------ descreen.mixtures
PARTS['descreen.mixtures'] = r'''"""Patterns that arise where the dots of two inks overlap (rosettes).

Overlapping inks multiply, so two dot waves also make a wave at the sum or difference of
their frequencies. That wave is coarser than the dots and fades in and out with them, so
where a dark area is small or shades into a light one, no narrow frequency cut can hold it.
It can be calculated instead: read each ink's dot wave from the scan, multiply the two, and
subtract the result. How strong the mixture is for each tone is measured once per page.

Rule: one formula with the same numbers for every pixel. No masks, no edge detection.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement

import numpy as np
from scipy import fft

from . import patterns

TONES = np.array([0, .08, .2, .4, .7, 1.0], np.float32)   # the strength is measured at these and runs straight between
SMOOTH = 2.2       # the dot waves are followed over this many dot periods
LOWEST = 0.25      # mixtures coarser than this share of the dot frequency are left alone
HIGHEST = 0.98
EXPLAINS = 0.03    # share of the wave that the formula must explain, else it is left out
FLOOR = 0.05
SAME = 2.5         # mixtures closer than this many widths of a wave cannot be told apart
USUAL = 3.0        # strength
TOGETHER = 4       # at most so many mixtures are fitted at one place
MOST_BLOCKS = 160


@dataclass
class Group:
    """Mixtures that fall on the same frequency (u, v). A mixture is a tuple of (wave, sign)."""
    u: float
    v: float
    mixtures: list[tuple]


@dataclass
class Mixtures:
    dots: float
    waves: np.ndarray                     # one row per dot wave: cycles per pixel
    groups: list[Group]
    strengths: list | None = None         # per group: channel x (mixture * tone)

    @property
    def step(self) -> int:
        """The waves are smooth, so it is enough to follow them at every 2nd, 4th, .. pixel."""
        return 2 ** max(0, int(np.floor(np.log2(1.13 / self.dots))))


def find(pattern, dots: float, single: bool = False) -> Mixtures | None:
    """All mixtures of two or three dot waves that are coarser than the dots; `single` adds the dots themselves."""
    main = pattern.main
    # Yellow is so light that few places show its dots, but the wave that it makes with the others is seen.
    grids = [g for g in pattern.grids if g.square and 0.9 < g.frequency / dots < 1.15
             and g.coverage > 0.03 * main.coverage and g.amplitude > 0.1 * main.amplitude]
    own = []             # the same grid can be listed twice with slightly different numbers
    for g in sorted(grids, key=lambda g: -g.amplitude * g.coverage):
        if all(abs((g.angle - o.angle + 45) % 90 - 45) > 5 for o in own):
            own.append(g)
    waves = [(n, np.array(p)) for n, g in enumerate(own[:4]) for p in g.points]
    ends = [(n, sign) for n in range(len(waves)) for sign in (1, -1)]
    choices = list(combinations(ends, 2)) + list(combinations_with_replacement(ends, 3))
    width = SAME / (2 * np.pi * SMOOTH / dots)
    groups = [Group(*p, [((i, 1),)]) for i, (_, p) in enumerate(waves)] if single else []
    for mix in choices:
        if any((n, -sign) in mix for n, sign in mix) or len({waves[n][0] for n, _ in mix}) < 2:
            continue     # a wave with its own mirror image is no pattern; one ink alone makes no rosette
        at = sum(sign * waves[n][1] for n, sign in mix)
        at = at - np.round(at)
        if not LOWEST < np.hypot(*at) / dots < HIGHEST or at[0] < -1e-9 or (abs(at[0]) <= 1e-9 and at[1] < 0):
            continue
        for g in groups:
            for flip in (1, -1):
                if np.hypot(flip * at[0] - g.u, flip * at[1] - g.v) < width:
                    if len(g.mixtures) < TOGETHER:
                        g.mixtures.append(tuple((n, flip * sign) for n, sign in mix))
                    break
            else:
                continue
            break
        else:
            groups.append(Group(*at, [mix]))
    return Mixtures(dots, np.array([p for _, p in waves]), groups) if groups else None


class Reader:
    """Reads and writes waves in the spectrum of a square block."""

    def __init__(self, found: Mixtures, size: int):
        self.found, self.size, self.step = found, size, found.step
        self.small = size // self.step
        self.offsets = np.rint(np.fft.fftfreq(self.small) * self.small).astype(int)
        self.bins = np.rint(found.waves * size).astype(int)
        self.follow = 1 / (2 * np.pi * SMOOTH / found.dots)
        self.level = 2 * self.follow
        self.at = {}

    def _where(self, kx, ky):
        if (kx, ky) not in self.at:
            n = self.size
            rows, cols = (ky + self.offsets) % n, (kx + self.offsets) % n
            other = cols > n // 2
            r = np.where(other[None], (-rows[:, None]) % n, rows[:, None])
            c = np.broadcast_to(np.where(other, n - cols, cols)[None], r.shape)
            self.at[kx, ky] = r, c, other
        return self.at[kx, ky]

    def _window(self, kx, ky, u, v, width):
        fx = (kx + self.offsets) / self.size - u
        fy = (ky + self.offsets) / self.size - v
        return (np.exp(-fy ** 2 / (2 * width ** 2))[:, None] * np.exp(-fx ** 2 / (2 * width ** 2))[None]).astype(np.float32)

    def read(self, spectrum, kx, ky, u, v, width):
        rows, cols, other = self._where(kx, ky)
        part = spectrum[rows, cols]
        part = np.where(other[None], part.conj(), part) * self._window(kx, ky, u, v, width)
        return fft.ifft2(part, overwrite_x=True) / self.step ** 2

    def seen_from(self, group, wave):
        """A computed wave as `read` would show it, which looks only near the group's frequency."""
        window = self._window(*self.place(group), group.u, group.v, self.follow)
        return fft.ifft2(fft.fft2(wave) * window)

    def write(self, spectrum, wave, kx, ky):
        """Subtracts the real wave whose half with positive frequency is `wave`."""
        part = fft.fft2(wave) * self.step ** 2
        n = self.size
        rows, cols = (ky + self.offsets) % n, (kx + self.offsets) % n
        keep = cols <= n // 2
        spectrum[rows[:, None], cols[keep][None]] -= part[:, keep]
        rows, cols = -rows % n, -cols % n
        keep = cols <= n // 2
        spectrum[rows[:, None], cols[keep][None]] -= part[:, keep].conj()

    def place(self, group):
        """Which bin of the spectrum the group is read from and written to."""
        return round(group.u * self.size), round(group.v * self.size)

    def expected(self, spectrum):
        """The tone, and for each group its waves, computed from the dot waves."""
        tone = self.read(spectrum, 0, 0, 0, 0, self.level).real.clip(0, 1)
        less = 1 / (tone + FLOOR)
        waves = {}
        for n, at in enumerate(self.found.waves):
            waves[n, 1] = self.read(spectrum, *self.bins[n], *at, self.follow)
            waves[n, -1] = waves[n, 1].conj()
        products = {}
        groups = []
        for group in self.found.groups:
            found = []
            for mix in group.mixtures:
                if mix[:2] not in products:
                    products[mix[:2]] = waves[mix[0]] * waves[mix[1]] * less if len(mix) > 1 else waves[mix[0]]
                wave = products[mix[:2]]
                for end in mix[2:]:
                    wave = wave * waves[end] * less
                off = sum(sign * self.bins[n] for n, sign in mix) - self.place(group)
                off = (off + self.size // 2) % self.size - self.size // 2
                if off.any():
                    wave = wave * self.shift(off)
                found.append(wave)
            groups.append(found)
        return tone, groups

    def shift(self, off):
        """Moves a wave by whole bins of the spectrum."""
        line = np.arange(self.small) * self.step / self.size
        down, across = (np.exp(2j * np.pi * o * line).astype(np.complex64) for o in (off[1], off[0]))
        return down[:, None] * across

    def hats(self, tone):
        """Share of each entry of TONES in a tone: a straight line between neighbours."""
        at = np.interp(tone, TONES, np.arange(len(TONES)))
        return np.clip(1 - np.abs(at[None] - np.arange(len(TONES)).reshape(-1, *[1] * tone.ndim)), 0, 1).astype(np.float32)


def beside(hats):
    """What `sums` needs of the shares of the tones (.. x tone x pixel). A tone lies between two entries
    of TONES, so only neighbouring entries ever meet at a pixel."""
    return hats, hats * hats, hats[..., :-1, :] * hats[..., 1:, :]


def sums(shares, waves, real, join=np.concatenate):
    """The sums for the fit of real (.. x pixel) by waves (.. x mixture x pixel), each with a strength for
    every tone. The arrays can be NumPy's or PyTorch's; `join` is its concatenate. `equations` puts the
    sums together."""
    def over(share, wave):
        both, half = share @ join([wave.real, wave.imag], -2).swapaxes(-1, -2), wave.shape[-2]
        return both[..., :half] + 1j * both[..., half:]
    hats, same, neighbours = shares
    one, other = np.triu_indices(waves.shape[-2])            # the other pairs are the same, mirrored
    pairs = waves[..., one, :].conj() * waves[..., other, :]
    return (over(same, pairs), over(neighbours, pairs), over(hats, waves.conj() * real[..., None, :]),
            (abs(real) ** 2).sum(-1))


def equations(same, neighbours, right, power):
    """The left and the right side of the fit for one channel, and the power of the wave."""
    tones, count = right.shape
    left = np.zeros((count, tones, count, tones), np.complex64)
    t = np.arange(tones)
    for pair, (one, other) in enumerate(zip(*np.triu_indices(count))):
        for a, b, turn in ((one, other, np.asarray), (other, one, np.conj)):
            left[a, t, b, t] = turn(same[:, pair])
            left[a, t[:-1], b, t[1:]] = left[a, t[1:], b, t[:-1]] = turn(neighbours[:, pair])
    return left.reshape(count * tones, -1), right.T.reshape(-1), power


def measure(found: Mixtures, image: np.ndarray, result: np.ndarray | None = None) -> Mixtures | None:
    """Fits the strengths, for the scan itself or for a `result` made from it."""
    result = image if result is None else result
    h, w, channels = image.shape
    size = 512 if min(h, w) >= 512 else 256
    if min(h, w) < size:
        return None
    reader = Reader(found, size)
    top = np.float32(np.iinfo(image.dtype).max)
    skip = int(np.ceil(3 * SMOOTH / found.dots / found.step))
    inner = slice(skip, reader.small - skip)

    def look(place):
        y, x = place
        found_here = {}
        for c in range(channels):
            spectrum = fft.rfft2(image[y:y + size, x:x + size, c].astype(np.float32) / top)
            seen = spectrum if result is image else fft.rfft2(result[y:y + size, x:x + size, c].astype(np.float32) / top)
            tone, groups = reader.expected(spectrum)
            shares = beside(reader.hats(tone[inner, inner].ravel()))
            for n, (group, waves) in enumerate(zip(found.groups, groups)):
                real = reader.read(seen, *reader.place(group), group.u, group.v, reader.follow)[inner, inner].ravel()
                weight = 1 / (np.abs(real) + .004)        # letters and edges must not decide
                waves = np.stack([reader.seen_from(group, wave)[inner, inner].ravel() * weight for wave in waves])
                found_here[c, n] = sums(shares, waves, real * weight)
        return found_here

    ys, xs = (range(0, s - size + 1, size // 2) for s in (h, w))
    places = [(y, x) for y in ys for x in xs]
    places = places[::int(np.ceil(len(places) / MOST_BLOCKS))]
    from . import card
    total = card.attempt(card.measure, found, image, result, places, size, inner)
    if total is None:
        total = {}
        with ThreadPoolExecutor(patterns.workers()) as pool:
            for one in pool.map(look, places):
                for key, new in one.items():
                    total[key] = [a + b for a, b in zip(total[key], new)] if key in total else list(new)
    tones = len(TONES)
    count_of = len(places) * (reader.small - 2 * skip) ** 2
    change = np.diff(np.eye(tones), axis=0)
    groups, strengths = [], []
    for n, group in enumerate(found.groups):
        count = len(group.mixtures)
        fits = np.zeros((channels, count * tones), np.complex64)
        for c in range(channels):
            left, right, power = equations(*total[c, n])
            size_of = np.repeat([np.trace(left[k:k + tones, k:k + tones]).real / tones
                                 for k in range(0, count * tones, tones)], tones) + 1e-12
            # Overlapping layers of ink give strengths of about 1 to 3. Large ones would only fit chance.
            alike = np.pi * (2 * SMOOTH / found.dots / found.step) ** 2      # neighbours that say the same
            doubt = alike * power / max(count_of, 1) / USUAL ** 2
            steady = left + doubt * np.eye(count * tones) + np.diag(size_of) @ np.kron(np.eye(count), 1e-3 * change.T @ change + 1e-4 * np.eye(tones))
            fit = np.linalg.solve(steady, right)
            if (2 * (fit.conj() @ right) - fit.conj() @ left @ fit).real > EXPLAINS * power:
                fits[c] = fit
        if fits.any():
            groups.append(group)
            strengths.append(fits)
    return Mixtures(found.dots, found.waves, groups, strengths) if groups else None


def subtract(reader: Reader, spectrum, channel: int, target=None, share: float = 1.0):
    """Removes the calculated mixtures from the spectrum of a block (or from `target`, made from it)."""
    target = spectrum if target is None else target
    tone, groups = reader.expected(spectrum)
    hats = reader.hats(tone.ravel())
    for group, waves, strength in zip(reader.found.groups, groups, reader.found.strengths):
        curves = (share * strength[channel].reshape(len(waves), -1)).astype(np.complex64)
        total = sum((curve @ hats).reshape(wave.shape) * wave for curve, wave in zip(curves, waves) if curve.any())
        if not np.isscalar(total):
            reader.write(target, total, *reader.place(group))
'''


# ------------------------------------------------------------ descreen.patterns
PARTS['descreen.patterns'] = r'''"""Step 1: find out whether a scan has moiré, and which type.

The scan is cut into tiles and each tile's 2D spectrum is searched for the marks a
print screen leaves: sharp peaks that repeat after a quarter turn, because a dot
grid is square. Peaks that return at the same place in many tiles belong to the
print; a pattern in one part of the picture (a mesh, a fence, a barcode) does not
repeat across the page and is ignored.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import fft
from scipy.ndimage import maximum_filter, uniform_filter

N = 256                  # tile size
VISIBLE = 1.2            # tones of 0..255; fainter patterns cannot be seen
SMALL_SPOTS = 0.015      # share of the page below which only spots are dotted

NONE, FAINT_TRACE, SPOTS = "none", "trace", "spots"
SINGLE, ROSETTE, UNDERSAMPLED, SOFTENED = "single", "rosette", "undersampled", "softened"
LINES, COARSE, STOCHASTIC, UNKNOWN = "lines", "coarse", "stochastic", "unknown"

TITLES = {
    NONE: "No moiré",
    FAINT_TRACE: "No visible moiré",
    SPOTS: "Dots only in small spots",
    SINGLE: "One-ink halftone",
    ROSETTE: "Multi-ink halftone (rosette)",
    UNDERSAMPLED: "Halftone near the scan's resolution limit",
    SOFTENED: "Softened halftone (resized, compressed or blurred)",
    LINES: "Line pattern",
    COARSE: "Coarse moiré bands",
    STOCHASTIC: "Random-dot (stochastic) screen",
    UNKNOWN: "Unknown pattern",
}
UNTOUCHED = (NONE, FAINT_TRACE, SPOTS, UNKNOWN)


@dataclass(frozen=True)
class Grid:
    """One set of peaks: a dot grid, or a single direction of lines."""
    frequency: float   # cycles per pixel
    angle: float       # degrees
    amplitude: float   # tones of 0..255
    coverage: float    # share of tiles that show it
    square: bool = True

    @property
    def points(self) -> list[tuple[float, float]]:
        """(fx, fy) of the peaks, without their mirror images."""
        turns = (0, 90) if self.square else (0,)
        return [(self.frequency * np.cos(np.radians(self.angle + t)),
                 self.frequency * np.sin(np.radians(self.angle + t))) for t in turns]


@dataclass
class Pattern:
    kind: str
    grids: list[Grid] = field(default_factory=list)   # strongest first
    reason: str = ""
    dpi: float | None = None
    scale: int = 1                                    # how far the scan was reduced to see it
    tiles: list[tuple[int, int]] = field(default_factory=list)  # (y, x) where it is clearest

    @property
    def main(self) -> Grid | None:
        return self.grids[0] if self.grids else None

    @property
    def inks(self) -> list[Grid]:
        return _inks(self.grids)

    @property
    def title(self) -> str:
        return TITLES[self.kind]

    def describe(self) -> str:
        text = self.title
        if self.main and self.kind not in (NONE, FAINT_TRACE):
            ruling = self.main.frequency * (self.dpi or 0)
            if 40 <= ruling <= 230:
                text += f", {ruling:.0f} lines per inch"
            else:
                text += f", repeats every {1 / self.main.frequency:.1f} pixels"
            if self.kind in (SINGLE, ROSETTE, UNDERSAMPLED, SOFTENED):
                angles = sorted({round(g.angle) % 90 for g in self.inks})
                text += " at " + ", ".join(f"{a}°" for a in angles)
        return text + (f". {self.reason}" if self.reason else "")


def workers() -> int:
    return os.cpu_count() or 1


def _inks(grids: list[Grid]) -> list[Grid]:
    if not grids:
        return []
    main, found = grids[0], []
    for g in grids:
        if (g.square and abs(g.frequency / main.frequency - 1) < 0.1
                and g.coverage > 0.3 * main.coverage and g.amplitude > 0.15 * main.amplitude
                and all(abs((g.angle - f.angle + 45) % 90 - 45) > 6 for f in found)):
            found.append(g)
    return found


# ------------------------------------------------------------ one tile

_wave = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
_WINDOW = np.outer(_wave, _wave).astype(np.float32)
_FY, _FX = np.meshgrid(np.arange(N) - N // 2, np.arange(N) - N // 2, indexing="ij")
_RADIUS = np.hypot(_FY, _FX)
_HALF = (_FY > 0) | ((_FY == 0) & (_FX > 0))
_SEARCH = (_RADIUS > 0.05 * N) & (_RADIUS < 0.64 * N) & _HALF
_LOW_BAND = (_RADIUS > 0.04 * N) & (_RADIUS < 0.08 * N)
_HIGH_BAND = (_RADIUS > 0.18 * N) & (_RADIUS < 0.36 * N)


def _read_tile(block: np.ndarray, scale: float):
    """Peaks as rows (fx, fy, amplitude, square?) and the random-dot measures."""
    block = block.astype(np.float32) * scale
    block -= block.mean((0, 1))
    rows, grain = [], (0.0, 0.0)
    for c in range(block.shape[2]):
        size = np.abs(fft.fftshift(fft.fft2(block[..., c] * _WINDOW)))
        power = size * size
        level = np.log(power + N * N * 0.02)
        around = (uniform_filter(level, 17, mode="wrap") * 289
                  - uniform_filter(level, 5, mode="wrap") * 25) / 264
        height = level - around
        top = (maximum_filter(level, 5, mode="wrap") == level) & _SEARCH & (height > 5)
        turned = np.roll(np.rot90(maximum_filter(height, 3, mode="wrap")), 1, axis=0) > 4
        ys, xs = np.nonzero(top)
        if len(ys):
            fy, fx = ys - N // 2, xs - N // 2
            # Edges draw streaks that point at the centre; a real peak drops off that way too.
            along = np.stack([level[np.rint(ys + fy * d / _RADIUS[ys, xs]).astype(int) % N,
                                    np.rint(xs + fx * d / _RADIUS[ys, xs]).astype(int) % N]
                              for d in (-7, -5, 5, 7)]).max(0)
            here = level[ys, xs]
            keep = here - along > 2.5

            def shift(before, after):
                bend = before - 2 * here + after
                return np.where(bend < 0, 0.5 * (before - after) / np.minimum(bend, -1e-9), 0)

            fine_y = fy + shift(level[(ys - 1) % N, xs], level[(ys + 1) % N, xs])
            fine_x = fx + shift(level[ys, (xs - 1) % N], level[ys, (xs + 1) % N])
            square = turned[ys, xs]
            strong = square | (height[ys, xs] > 6)
            keep &= strong
            rows.append(np.stack([fine_x / N, fine_y / N, size[ys, xs] * 8 / N / N, square],
                                 axis=1)[keep])
        noise = float(np.sqrt(power[_RADIUS > 0.12 * N].sum() / 0.1406) / N / N)
        blue = float(np.median(power[_HIGH_BAND]) / (np.median(power[_LOW_BAND]) + 1))
        if noise > grain[0]:
            grain = (noise, blue)
    return (np.concatenate(rows) if rows else np.zeros((0, 4))), grain


# ------------------------------------------------------------ whole scan

def _starts(length: int) -> list[int]:
    if length <= N:
        return [0]
    starts = list(range(0, length - N, N))
    return starts + [length - N]


def _group(peaks: np.ndarray, count: int, square: bool) -> list[tuple[Grid, np.ndarray]]:
    """Collect peaks that return at the same frequency in several tiles."""
    peaks = peaks.copy()
    if square:  # bring all four turns of a grid to the same place
        for _ in range(4):
            angle = np.degrees(np.arctan2(peaks[:, 1], peaks[:, 0]))
            turn = (angle < -3) | (angle >= 87)
            peaks[turn, 0], peaks[turn, 1] = peaks[turn, 1].copy(), -peaks[turn, 0].copy()
    groups, left = [], np.ones(len(peaks), bool)
    while left.sum() > 1:
        now = peaks[left]
        cell = np.round(now[:, :2] * N / 1.5).astype(int)
        _, member, votes = np.unique(cell[:, 0] * 4096 + cell[:, 1],
                                     return_inverse=True, return_counts=True)
        if votes.max() < 2:
            break
        first = now[member == votes.argmax(), :2].mean(0)
        close = np.abs(now[:, :2] - first).max(1) < 1.5 / N
        centre = np.median(now[close, :2], axis=0)
        near = left & (np.abs(peaks[:, :2] - centre).max(1) < 2 / N)
        if not near.any():
            near = np.zeros(len(peaks), bool)
            near[np.nonzero(left)[0][member == votes.argmax()]] = True
        tiles = np.unique(peaks[near, 4])
        if len(tiles) > 1:
            groups.append((Grid(float(np.hypot(*centre)),
                                float(np.degrees(np.arctan2(centre[1], centre[0]))),
                                float(np.percentile(peaks[near, 2], 80)),
                                len(tiles) / count, square), peaks[near]))
        left &= ~near
    groups.sort(key=lambda g: -g[0].coverage * g[0].amplitude)
    return groups


def _dots_first(grids: list) -> list:
    """Overlapping inks make a pattern at about half the dot frequency, and it can be stronger than the dots.
    Unlike dots, it comes at one angle only, while at least two finer grids lie at other angles; those are
    then the dots and go first."""
    found = [g for g, _ in grids]
    main = found[0]
    if len(_inks(found)) > 1:
        return grids
    finer = [g for g in found[1:] if 1.9 < g.frequency / main.frequency < 2.1 and g.frequency < 0.35
             and g.coverage > 0.3 * main.coverage and g.amplitude > 0.25 * main.amplitude]
    turned = [abs((g.angle - main.angle + 45) % 90 - 45) for g in finer]
    if len(_inks(finer)) < 2 or min(turned) < 3:         # an overtone of real dots lies at their own angle
        return grids
    return sorted(grids, key=lambda g: g[0] not in finer)


def reduced(image: np.ndarray, scale: int) -> np.ndarray:
    """Average blocks of scale × scale pixels into one."""
    if scale == 1:
        return image
    h, w = (n // scale for n in image.shape[:2])
    out = np.empty((h, w, image.shape[2]), image.dtype)

    def rows(top):
        part = image[top * scale:min(top + 64, h) * scale, :w * scale]
        out[top:top + 64] = part.reshape(-1, scale, w, scale, image.shape[2]).mean((1, 3), dtype=np.float32)

    with ThreadPoolExecutor(workers()) as pool:
        list(pool.map(rows, range(0, h, 64)))
    return out


def detect(image: np.ndarray, dpi: float | None = None) -> Pattern:
    """Classify an H×W×C uint8/uint16 scan.

    At very high resolution one dot is dozens of pixels wide, so a scan that shows
    nothing is looked at again in smaller versions.
    """
    # Above 2400 dpi even the finest print dots span 10 pixels, so start smaller there.
    scale = max(1, int(dpi // 2400)) if dpi and dpi >= 150 else 1
    first = None
    while True:
        found = _detect(reduced(image, scale), dpi / scale if dpi else None)
        found = replace(found, dpi=dpi, scale=scale, tiles=[(y * scale, x * scale) for y, x in found.tiles],
                        grids=[replace(g, frequency=g.frequency / scale) for g in found.grids])
        if found.kind not in (NONE, FAINT_TRACE, SPOTS):
            return found
        first = first or found
        scale *= 2
        if not (dpi / scale >= 300 if dpi and dpi >= 150 else max(image.shape[:2]) / scale >= 5000):
            return first


def _detect(image: np.ndarray, dpi: float | None) -> Pattern:
    pad = [(0, max(0, N - s)) for s in image.shape[:2]]
    if any(p[1] for p in pad):
        image = np.pad(image, pad + [(0, 0)], mode="symmetric")
    h, w = image.shape[:2]
    places = [(y, x) for y in _starts(h) for x in _starts(w)]
    scale = 255 / np.iinfo(image.dtype).max
    with ThreadPoolExecutor(workers()) as pool:
        read = list(pool.map(lambda p: _read_tile(image[p[0]:p[0] + N, p[1]:p[1] + N], scale), places))
    count = len(places)
    peaks = np.concatenate([np.column_stack([rows, np.full(len(rows), i)])
                            for i, (rows, _) in enumerate(read)])
    grain = np.array([g for _, g in read])

    def result(kind, groups=(), reason=""):
        pattern = Pattern(kind, [g for g, _ in groups], reason, dpi)
        if groups:
            rows = groups[0][1]
            order = rows[np.argsort(-rows[:, 2]), 4].astype(int)
        else:
            order = np.argsort(-grain[:, 0])
        pattern.tiles = [places[i] for i in dict.fromkeys(order.tolist())][:3]
        return pattern

    is_square = peaks[:, 3] > 0
    # Very coarse repeats are often picture content, so they must cover more of the page.
    grids = [g for g in _group(peaks[is_square], count, True)
             if g[0].frequency > 0.09 or g[0].coverage > 0.2]
    overlap = 0.0
    if grids:
        before, grids = grids[0][0], _dots_first(grids)
        if grids[0][0] != before:
            overlap = before.amplitude
    # JPEG blocks repeat every 8 pixels along the axes.
    def one_way(g: Grid) -> bool:
        fx, fy = g.points[0]
        on_axis = min(abs(fx), abs(fy)) < 2.5 / N
        jpeg = on_axis and abs(g.frequency * 8 - round(g.frequency * 8)) < 0.04
        return not jpeg and g.amplitude > 1.5 and g.coverage > (0.3 if on_axis else 0.12)
    lines = [g for g in _group(peaks[~is_square], count, False) if one_way(g[0])]

    if lines and grids:
        # A dot grid that only echoes stronger lines of the same spacing is not a print screen.
        def strength(g: Grid) -> float:
            return g.amplitude * g.coverage
        grids = [g for g in grids if g[0].frequency > 0.35 or not any(
            abs(g[0].frequency - o[0].frequency) < 2 / N and strength(o[0]) > strength(g[0]) for o in lines)]
    also = ""
    if grids:
        main = grids[0][0]
        odd = lines[0][0] if lines else None
        if odd and odd.amplitude * odd.coverage > 1.5 * main.amplitude * main.coverage:
            if min(main.frequency, odd.frequency) > 0.35:
                pass  # both are print dots; folding hides one direction of the odd one
            elif main.amplitude >= VISIBLE and main.coverage >= 0.1:
                also = "Another repeating pattern is also there and is left alone"
            else:
                grids = []
    if grids:
        if max(main.amplitude, overlap) < VISIBLE:         # overlapping inks can show more than the dots
            weak = result(FAINT_TRACE, grids, "The dots are too faint to see")
        elif main.coverage < SMALL_SPOTS:
            weak = result(SPOTS, grids, f"Only about {max(main.coverage * 100, 0.1):.1f}% of the page has dots, "
                                        "such as a printed logo")
        else:
            ruling = main.frequency * dpi if dpi and dpi >= 150 else None
            if main.frequency < 0.06 or (ruling and ruling < 40):
                return result(COARSE, grids, also)
            if main.frequency > 0.35:
                # Folding at the limit also leaves waves that go in one direction only.
                return result(UNDERSAMPLED if main.amplitude >= 8 else SOFTENED, grids + lines, also)
            return result(ROSETTE if len(_inks([g for g, _ in grids])) > 1 else SINGLE, grids, also)
    else:
        weak = result(NONE)

    if lines:
        first = lines[0][0]
        same = [g for g in lines if abs((g[0].angle - first.angle + 90) % 180 - 90) < 4]
        if len(same) == len(lines):
            return result(LINES, lines)
        return result(UNKNOWN, lines, "It repeats, but not as a dot grid or as lines")
    noisy = grain[:, 0] > 6
    if np.mean(noisy & (grain[:, 1] > 3)) > 0.2:
        return result(STOCHASTIC)
    if np.mean(noisy & (grain[:, 1] > 1.5)) > 0.2:
        return result(UNKNOWN, reason="There is strong fine texture that fits no known screen")
    return weak
'''


# ------------------------------------------------------------ descreen.places
PARTS['descreen.places'] = r'''"""Where the program keeps what is its own: packages, logs and settings. Never beside the scans."""
from __future__ import annotations

import os
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

NAME = "Scan Moire Removal"


def documents() -> Path:
    if os.name == "nt":                     # the folder may have been moved to another drive
        import ctypes
        path = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, path) == 0 and path.value:
            return Path(path.value)
    return Path.home() / "Documents"


def data() -> Path:
    """The variable is for the tests, which must not touch the real folder."""
    given = os.environ.get("SCAN_MOIRE_REMOVAL_DATA")
    return Path(given) if given else documents() / "Karpuzikov Tools" / NAME


def logs() -> Path:
    return data() / "logs"


def latest_log() -> Path | None:
    try:
        return max(logs().glob("*.log"), key=lambda path: path.stat().st_mtime_ns, default=None)
    except OSError:
        return None


def new_session() -> Path:
    """A folder for results that are not saved yet. What a crash left behind goes after a week."""
    home = data() / "sessions"
    for old in home.glob("*") if home.exists() else ():
        if time.time() - old.stat().st_mtime > 7 * 86400:
            shutil.rmtree(old, ignore_errors=True)
    path = home / f"{datetime.now():%Y-%m-%d-%H-%M-%S}-{uuid.uuid4().hex[:6]}"
    path.mkdir(parents=True)
    return path


class Log:
    """A new file for one run. Work goes on when it cannot be written; `problem` then says why."""

    def __init__(self, kind: str):
        self.path, self.problem, self._file = None, "", None
        try:
            logs().mkdir(parents=True, exist_ok=True)
            path = logs() / f"{kind}-{datetime.now():%Y-%m-%d-%H-%M-%S}-{uuid.uuid4().hex[:6]}.log"
            self._file, self.path = open(path, "x", encoding="utf-8"), path
        except OSError as error:
            self.problem = error.strerror or type(error).__name__
        from . import __version__
        self.write(f"Scan Moiré Removal {__version__}, Python {sys.version.split()[0]}, {sys.platform}")

    def write(self, text: str):
        if self._file is None:
            return
        try:
            self._file.write(f"{datetime.now():%H:%M:%S.%f}"[:-3] + f"  {text}\n")
            self._file.flush()
        except OSError as error:
            self.problem = error.strerror or type(error).__name__
            self.close()

    def close(self):
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None


def reason(error: BaseException) -> str:
    """What went wrong, without the full path that system errors carry."""
    if isinstance(error, OSError) and error.strerror:
        return error.strerror
    if type(error).__name__ == "UnidentifiedImageError":
        return "not a readable picture"
    return str(error) or type(error).__name__


def reveal(path: Path):
    """Shows a file in its folder, or opens a folder. If it is gone, the nearest folder that is there."""
    import subprocess
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    if os.name == "nt":
        subprocess.Popen(f'explorer "{path}"' if path.is_dir() else f'explorer /select,"{path}"')
    else:
        subprocess.Popen(["xdg-open", str(path if path.is_dir() else path.parent)])


def open_file(path: Path):
    if os.name == "nt":
        os.startfile(path)
    else:
        import subprocess
        subprocess.Popen(["xdg-open", str(path)])
'''


# ------------------------------------------------------------ descreen.report
PARTS['descreen.report'] = r'''"""A small file that shows a pattern well enough to write an algorithm for it."""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__
from .files import Scan
from .patterns import Pattern

CROP = 512


def default_output(source: str | Path, folder: str | Path | None = None) -> Path:
    source = Path(source)
    return Path(folder or source.parent) / f"{source.stem}_moire-report.zip"


def _png(pixels: np.ndarray, mode: str = "") -> bytes:
    if mode == "CMYK":
        image = Image.fromarray(pixels, "CMYK").convert("RGB")
    else:
        image = Image.fromarray(pixels[..., 0] if pixels.shape[2] == 1 else pixels)
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def _spectrum(crop: np.ndarray) -> np.ndarray:
    """Brightness is the strength of each frequency, zero in the middle."""
    grey = crop.mean(2)
    window = np.outer(np.hanning(grey.shape[0]), np.hanning(grey.shape[1]))
    size = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((grey - grey.mean()) * window))))
    low, high = np.percentile(size, (5, 99.98))
    return (np.clip((size - low) / max(high - low, 1e-9), 0, 1) * 255).astype(np.uint8)[..., None]


def save(path: str | Path, source: str | Path, scan: Scan, pattern: Pattern) -> None:
    h, w = scan.pixels.shape[:2]
    facts = {"program": __version__, "scan": Path(source).name, "size": [w, h], "dpi": scan.dpi,
             "colour": scan.mode, "type": pattern.kind, "found": pattern.describe(),
             "grids": [asdict(g) for g in pattern.grids[:40]], "crops": []}
    with Image.open(source) as image:
        facts["format"] = image.format
        # The compression tables tell how much quality the file has lost.
        facts["jpeg_tables"] = {k: list(v) for k, v in getattr(image, "quantization", {}).items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as pack:
        for i, (y, x) in enumerate(pattern.tiles, 1):
            side = CROP * pattern.scale
            y, x = (max(0, min(at - side // 4, size - side)) for at, size in ((y, h), (x, w)))
            crop = scan.pixels[y:y + side, x:x + side]
            facts["crops"].append({"x": x, "y": y})
            pack.writestr(f"crop{i}.png", _png(crop, scan.mode))
            pack.writestr(f"spectrum{i}.png", _png(_spectrum(crop)))
        step = max(1, max(h, w) // 1000)
        small = scan.pixels[:h // step * step, :w // step * step]
        small = small.reshape(h // step, step, w // step, step, -1).mean((1, 3)).astype(small.dtype)
        pack.writestr("overview.png", _png(small, scan.mode))
        pack.writestr("report.json", json.dumps(facts, indent=1, ensure_ascii=False))
'''


# ------------------------------------------------------------ descreen.reverse
PARTS['descreen.reverse'] = r'''"""Reverse print: run the printing process backwards.

A digital picture becomes a print by comparing the amount of each ink with a repeating
grid of thresholds; ink lands where the amount is higher. The scanner then blurs and
samples those dots. Here that chain is a formula, and the picture is found whose
simulated print and scan matches the real scan.

Rule: one model with the same settings for every pixel, from first to last. There are no
masks, no edge detection and no special areas.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter

from . import engine, grain, patterns
from .patterns import Pattern

KINDS = (patterns.SINGLE, patterns.ROSETTE, patterns.UNDERSAMPLED, patterns.SOFTENED)
C, M, Y, K = range(4)
# How the solid inks look in a scan, 0..1 (sRGB); fitted to each scan afterwards.
INKS = np.array([[.05, .62, .86], [.84, .10, .45], [.97, .88, .10], [.14, .13, .13]])
LUMA = np.array([.299, .587, .114])
SMOOTH = 0.3       # weight of the smoothness of the picture
BLOCK, EDGE = 448, 32              # size of a piece on the processor, and how far neighbours reach into each other
LARGE, NEEDS = 1088, 2100          # a graphics card is fastest with large pieces; bytes of its memory for each pixel
SPLIT = 2          # points per pixel, each way, at which dots are drawn


class Unavailable(RuntimeError):
    """The mode needs PyTorch, which is not installed."""


def _torch():
    try:
        import torch
    except ImportError as error:
        raise Unavailable("Reverse print needs PyTorch. Close the program and start it again "
                          "with an internet connection, so that it can be installed.") from error
    return torch


def available() -> bool:
    from importlib.util import find_spec
    return find_spec("torch") is not None


def device_name() -> str:
    torch = _torch()
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "processor"


def to_light(v):
    return np.where(v < .04045, v / 12.92, ((np.maximum(v, 0) + .055) / 1.055) ** 2.4)


@dataclass
class Screen:
    """The dot grid of one ink."""
    ink: int
    peaks: list[tuple[float, float]]   # two directions, cycles per pixel
    weights: np.ndarray                # of R, G, B, for reading the dots


# ------------------------------------------------------------ finding the grids

def _separate(rgb: np.ndarray) -> np.ndarray:
    """Rough ink amounts for a picture, 0..1."""
    x = 1 - rgb
    low = x.min(-1, keepdims=True)
    k = np.minimum(np.clip(low - .3, 0, 1) * 1.1, low)
    return np.concatenate([np.clip((x - k) / (1 - k + 1e-6), 0, 1), k], -1)


def _samples(image: np.ndarray, size: int, count: int) -> list[tuple[int, int]]:
    h, w = image.shape[:2]
    side = int(np.ceil(np.sqrt(count)))
    ys, xs = (np.unique(np.linspace(0, max(0, s - size), side).astype(int)) for s in (h, w))
    return [(y, x) for y in ys for x in xs]


def _spectrum(image: np.ndarray, size=512) -> tuple[np.ndarray, int]:
    """How strong each frequency is over the page, fine enough to follow the dots from end to end."""
    size = min(size, *image.shape[:2])
    window = np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)[..., None]
    pad = 4 * size
    total = 0
    for y, x in _samples(image, size, 16):
        part = image[y:y + size, x:x + size]
        total = total + np.abs(fft.rfft2((part - part.mean((0, 1))) * window, s=(pad, pad), axes=(0, 1),
                                         workers=patterns.workers())) ** 2
    return total, pad


def _refine(total: np.ndarray, pad: int, peaks):
    """The exact place of each peak in the spectrum."""
    found = []
    reach = np.arange(-round(.004 * pad), round(.004 * pad) + 1)
    for u, v in peaks:
        if u < 0:
            u, v = -u, -v
        rows, cols = (round(v * pad) + reach) % pad, np.clip(round(u * pad) + reach, 0, pad // 2)
        box = total[np.ix_(rows, cols)]
        i, j = np.unravel_index(box.sum(2).argmax(), box.shape[:2])
        found.append((cols[j] / pad, (round(v * pad) + reach[i]) / pad, np.sqrt(box[i, j])))
    return found


def find_screens(image: np.ndarray, pattern: Pattern) -> list[list[Screen]]:
    """Which grid belongs to which ink, as a few candidates with the likeliest first.

    Yellow lies 15 degrees from its neighbours, the others 30 degrees apart. Among those,
    the ink is the one whose expected dots, judged from the local colour, best match the
    dots that are really there.
    """
    main = pattern.main
    grids = []
    for g in pattern.grids:
        if (g.square and .88 < g.frequency / main.frequency < 1.14 and g.coverage > .1 * main.coverage
                and g.amplitude > .1 * main.amplitude
                and all(abs((g.angle - o.angle + 45) % 90 - 45) > 6 for o in grids)):
            grids.append(g)
    grids = _own(grids)[:4]
    spectrum = _spectrum(image)
    refined = [_refine(*spectrum, g.points) for g in grids]
    amps = np.array([np.mean([p[2] for p in r], 0) for r in refined])       # grid x RGB
    weights = amps / (amps.sum(1, keepdims=True) + 1e-9)
    peaks = [[(p[0], p[1]) for p in r] for r in refined]
    if len(grids) == 1 and image.shape[2] == 1:
        return [[Screen(K, peaks[0], np.ones(1))]]
    orders = _assign(image, grids, peaks, weights, main.frequency)
    return [[Screen(ink, p, w) for ink, p, w in zip(order, peaks, weights)] for order in orders]


def _own(grids):
    """Leave out grids that are only a mixture of stronger ones. Real inks lie at steps of 15 degrees."""
    kept = []
    for g in grids:
        inks = np.array([p for o in kept for p in o.points]).reshape(-1, 2)
        inks = np.concatenate([inks, -inks])
        two = (inks[:, None] + inks[None]).reshape(-1, 2)
        sums = np.concatenate([two, (two[:, None] + inks[None]).reshape(-1, 2)])
        sums = sums - np.round(sums)
        at = np.array(g.points[0])
        mixed = len(sums) and np.hypot(*(sums - at).T).min() < .008
        turn = (g.angle - grids[0].angle) % 15
        if not mixed or min(turn, 15 - turn) < 2.5:
            kept.append(g)
    return kept


def _assign(image, grids, peaks, weights, frequency) -> list[tuple[int, ...]]:
    size = round(16 / frequency)
    places = _samples(image, size, 900)
    window = np.outer(np.hanning(size), np.hanning(size))
    window /= window.sum()
    y, x = np.mgrid[:size, :size]
    waves = [[np.exp(-2j * np.pi * (u * x + v * y)) * window for u, v in p] for p in peaks]
    real, colour = [], []
    for top, left in places:
        part = image[top:top + size, left:left + size]
        mean = part.mean((0, 1))
        flat = gaussian_filter(part @ LUMA, 1.2 / frequency).std() < .05
        if flat:
            colour.append(mean)
            real.append([np.mean([abs((wave * ((part - mean) @ w)).sum()) for wave in both])
                         for both, w in zip(waves, weights)])
    if len(real) < 20:   # hardly any calm places to judge from
        real, colour = real or [[0.0] * len(grids)], colour or [np.ones(3)]
    real, colour = np.array(real), np.array(colour)
    amount = _separate(np.clip(colour / max(.8, np.quantile(colour, .99)), 0, 1))
    solid = to_light(INKS)
    expected = np.empty((len(colour), 4, len(grids)))
    for i in range(4):
        others = np.ones((len(colour), 3))
        for j in range(4):
            if j != i:
                others *= 1 - amount[:, j:j + 1] * (1 - solid[j])
        contrast = others ** .45 * (1 - solid[i] ** .45)
        bump = np.sin(np.pi * np.clip(amount[:, i], 0, 1))
        for g, w in enumerate(weights):
            expected[:, i, g] = bump * (contrast @ w)

    coloured = min(1.0, 5 * np.abs(weights - 1 / 3).max())   # JPEG often keeps no dot colour
    def fit(i, g):
        a, b = expected[:, i, g], real[:, g]
        shape = np.corrcoef(a, b)[0, 1] if a.std() > 1e-6 and b.std() > 1e-6 else 0
        tint = -np.abs(weights[g] - (1 - INKS[i]) / (1 - INKS[i]).sum()).sum()
        return shape + 1.5 * coloured * tint

    table = np.array([[fit(i, g) for g in range(len(grids))] for i in range(4)])

    def total(order):
        score = sum(table[i, g] for g, i in enumerate(order))
        for g, i in enumerate(order):
            if i == Y:       # yellow stands 15 degrees off, or shows in the blue channel alone
                beside = sum(abs((grids[g].angle - o.angle + 45) % 90 - 45) < 21
                             for q, o in enumerate(grids) if q != g)
                if beside < min(2, len(grids) - 2) and weights[g][2] < .5 or len(grids) == 1 and weights[g][2] < .5:
                    score -= 3
        return score
    orders = sorted(permutations(range(4), len(grids)), key=total, reverse=True)
    orders = [o for o in orders if total(o) > total(orders[0]) - 2]
    if len(grids) > 2:              # yellow is known by its place; the other three are tried out
        orders = [o for o in orders if set(o) == set(orders[0]) and [i == Y for i in o] == [i == Y for i in orders[0]]]
    return orders[:6]


# ------------------------------------------------------------ the print as a formula

def _spread() -> np.ndarray:
    """Turns the grid's wave into thresholds that ink an equal share at every level."""
    turn = np.cos(2 * np.pi * np.arange(500) / 500)
    wave = np.sort(((turn[:, None] + turn) / 4 + .5).ravel())
    return (np.searchsorted(wave, np.arange(4097) / 4096) / wave.size).astype(np.float32)


SPREAD = _spread()


def _smooth(torch, x, size: float):
    """The same as scipy's gaussian_filter for a stack of planes (N x H x W), on any device."""
    reach = int(4 * size + .5)
    at = torch.arange(-reach, reach + 1, device=x.device, dtype=torch.float64)
    k = torch.exp(-at * at / 2 / size ** 2)
    k = (k / k.sum()).float()
    x = x[:, None]
    for side, shape in ((2, (1, 1, -1, 1)), (3, (1, 1, 1, -1))):
        n = x.shape[side]
        mirrored = torch.arange(-reach, n + reach, device=x.device) % (2 * n)
        x = x.index_select(side, torch.minimum(mirrored, 2 * n - 1 - mirrored))
        x = torch.nn.functional.conv2d(x, k.view(shape))
    return x[:, 0]


def thresholds(torch, part, screens: list[Screen], frequency: float) -> list[tuple]:
    """The grid of thresholds of each ink for `part` (H x W x 3), read from where its dots really are."""
    h, w = part.shape[:2]
    y, x = (torch.arange(n, device=part.device, dtype=torch.float32) for n in (h, w))
    fine_y, fine_x = (((torch.arange(n * SPLIT, device=part.device) + .5) / SPLIT - .5) for n in (h, w))
    spread = torch.tensor(SPREAD, device=part.device)
    near, far = 4.0 / frequency, 16.0 / frequency

    def turning(across, down, sign):
        """A wave as its two halves, real and imaginary."""
        turn = sign * 2 * np.pi * (down[:, None] + across[None])
        return torch.cos(turn), torch.sin(turn)

    out = []
    for screen in screens:
        dark = 1 - part @ torch.tensor(screen.weights, dtype=torch.float32, device=part.device)
        dark = dark - _smooth(torch, dark[None], 2 / frequency)[0]
        wave = 0
        for u, v in screen.peaks:
            turn = dark * torch.stack(turning(u * x, v * y, -1))
            # Where an ink is absent, its surroundings count.
            seen = _smooth(torch, turn, near) + .15 * _smooth(torch, turn, far)
            seen = torch.nn.functional.interpolate(seen[None], scale_factor=SPLIT, mode="bilinear", align_corners=False)[0]
            size = torch.hypot(seen[0], seen[1]).clamp_min(1e-9)
            real, imaginary = turning(u * fine_x, v * fine_y, 1)
            wave = wave + (seen[0] * real - seen[1] * imaginary) / size
        at = (wave / 4 + .5).clamp(0, 1) * 4095.99
        low = at.long()
        grid = 1 - (spread[low] + (at - low) * (spread[low + 1] - spread[low]))
        out.append((screen.ink, grid[None, None]))
    return out


@cache
def _formulas(torch):
    """The formulas that every step needs, each with its slope written out. PyTorch finds the same slopes
    by itself, but passes over the memory several times as often."""
    F, Function = torch.nn.functional, torch.autograd.Function

    class Dots(Function):
        """sigmoid(log(expm1(c / soft)) - log(-expm1((c - 1) / soft)) - grid / soft)"""
        @staticmethod
        def forward(ctx, c, grid, soft):
            a, b = torch.expm1(c / soft), (c - 1).div_(soft).expm1_().neg_()
            dots = a / torch.addcmul(a, b, torch.exp(grid / soft))
            ctx.save_for_backward(a, b, dots)
            ctx.soft = soft
            return dots

        @staticmethod
        def backward(ctx, slope):
            a, b, dots = ctx.saved_tensors
            return (1 / a).add_(1 / b).mul_(dots).mul_(1 - dots).mul_(slope).div_(ctx.soft), None, None

    class Light(Function):
        """What the inks leave of the light of the paper, averaged over squares of `split` points."""
        @staticmethod
        def forward(ctx, paper, absorb, split, *amounts):
            light, one = paper, paper.new_ones(())
            for a, share in zip(amounts, absorb):
                light = light * torch.addcmul(one, a, share.view(1, 3, 1, 1), value=-1)
            ctx.save_for_backward(light, absorb, *amounts)
            ctx.split = split
            return F.avg_pool2d(light, split) if split > 1 else light

        @staticmethod
        def backward(ctx, slope):
            light, absorb, *amounts = ctx.saved_tensors
            if ctx.split > 1:
                slope = F.interpolate(slope / ctx.split ** 2, scale_factor=ctx.split, mode="nearest")
            slope = slope * light
            return None, None, None, *((slope / (a - 1 / share.view(1, 3, 1, 1))).sum(1, keepdim=True)
                                       for a, share in zip(amounts, absorb))

    def gather(slope):
        """Slopes at the points between the pixels, brought back to the pixels."""
        n, share = slope.shape[1], slope.new_tensor([.25, .75, .75, .25])
        slope = F.pad(slope, (1, 1, 1, 1), mode="replicate")
        slope = F.conv2d(slope, share.view(1, 1, 1, 4).expand(n, 1, 1, 4), stride=(1, 2), groups=n)
        return F.conv2d(slope, share.view(1, 1, 4, 1).expand(n, 1, 4, 1), stride=(2, 1), groups=n)

    class Finer(Function):
        """Twice as many points each way, with even steps between the pixels."""
        @staticmethod
        def forward(ctx, x):
            return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        @staticmethod
        def backward(ctx, slope):
            return gather(slope)

    class Encode(Function):
        @staticmethod
        def forward(ctx, light):
            straight, power = light < .0031308, light.clamp_min(1e-6).pow_(1 / 2.4).mul_(1.055)
            ctx.save_for_backward(light, power, straight)
            return torch.where(straight, light * 12.92, power - .055)

        @staticmethod
        def backward(ctx, slope):
            light, power, straight = ctx.saved_tensors
            return torch.where(straight, 12.92, power / light / 2.4).mul_(slope)

    class Decode(Function):
        @staticmethod
        def forward(ctx, v):
            straight, base = v < .04045, v.clamp_min(0).add_(.055).div_(1.055)
            power = base ** 1.4
            ctx.save_for_backward(power, straight)
            return torch.where(straight, v / 12.92, power * base)

        @staticmethod
        def backward(ctx, slope):
            power, straight = ctx.saved_tensors
            return torch.where(straight, 1 / 12.92, power * (2.4 / 1.055)).mul_(slope)

    class Roughness(Function):
        """How much the picture bends: down, across and diagonally."""
        @staticmethod
        def forward(ctx, x):
            slope, total = torch.zeros_like(x), 0
            for side in (-2, -1):
                n = x.shape[side]
                first, middle, last = (slice(0, n - 2), slice(1, n - 1), slice(2, n))
                part = (lambda t, at: t[..., at, :]) if side == -2 else (lambda t, at: t[..., at])
                bend = (part(x, last) + part(x, first)).sub_(part(x, middle), alpha=2)
                total = total + (bend * bend).mean()
                bend.mul_(2 / bend.numel())
                part(slope, first).add_(bend)
                part(slope, last).add_(bend)
                part(slope, middle).sub_(bend, alpha=2)
            bend = x[..., 1:, 1:] - x[..., 1:, :-1]
            bend.sub_(x[..., :-1, 1:]).add_(x[..., :-1, :-1])
            total = total + 2 * (bend * bend).mean()
            bend.mul_(4 / bend.numel())
            slope[..., 1:, 1:].add_(bend)
            slope[..., :-1, :-1].add_(bend)
            slope[..., 1:, :-1].sub_(bend)
            slope[..., :-1, 1:].sub_(bend)
            ctx.save_for_backward(slope)
            return total

        @staticmethod
        def backward(ctx, by):
            return ctx.saved_tensors[0] * by

    return SimpleNamespace(**{f.__name__.lower(): f.apply for f in (Dots, Light, Finer, Encode, Decode, Roughness)},
                           gather=gather)


# The part of the chain at the drawn points: ink amounts between the pixels, dots, light through the inks.
# It is what Printer.scan does without it, step by step, but a card does it here in one go for each point,
# instead of passing over its memory for every sign in the formula. `leave` also gives the slopes.
PROGRAM = """
#define HERE __device__ __forceinline__
HERE float between(const float* c, int x, int y, int w, int h) {
    int x0 = x / 2, y0 = y / 2, x1 = x & 1 ? x0 + 1 : x0 - 1, y1 = y & 1 ? y0 + 1 : y0 - 1;
    x1 = x1 < 0 ? 0 : x1 >= w ? w - 1 : x1;
    y1 = y1 < 0 ? 0 : y1 >= h ? h - 1 : y1;
    return .75f * (.75f * c[y0 * w + x0] + .25f * c[y0 * w + x1]) + .25f * (.75f * c[y1 * w + x0] + .25f * c[y1 * w + x1]);
}
// The share a[i] of the paper that each ink covers at a point. With slopes: by the amount, and by how clearly the dots show.
HERE void cover(const float* c, const float* grid, const float* shown, const int* inks, int grids, float soft,
                int x, int y, int w, int h, float* a, float* by_amount, float* by_shown) {
    long at = (long)y * 2 * w + x, points = 4L * w * h;
    const float least = 1e-4f, most = 1 - 1e-4f;
    for (int i = 0; i < 4; i++) {
        float v = between(c + (long)i * w * h, x, y, w, h);
        by_amount[i] = v >= least && v <= most;
        a[i] = v < least ? least : v > most ? most : v;
    }
    for (int n = 0; n < grids; n++) {
        int i = inks[n];
        float v = a[i], p = expm1f(v / soft), q = -expm1f((v - 1) / soft);
        float dots = p / (p + q * expf(grid[n * points + at] / soft)), clear = shown[n * points + at];
        by_shown[n] = dots - v;
        by_amount[i] *= 1 - clear + clear * (1 / p + 1 / q) * dots * (1 - dots) / soft;
        a[i] = v + clear * (dots - v);
    }
}
extern "C" __global__ void draw(const float* c, const float* grid, const float* shown, const int* inks, const float* colours,
                                float* out, int grids, int w, int h, double soft) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float sum[3] = {0, 0, 0}, a[4], d[4], s[4];
    for (int k = 0; k < 4; k++) {
        cover(c, grid, shown, inks, grids, (float)soft, 2 * x + (k & 1), 2 * y + (k >> 1), w, h, a, d, s);
        for (int j = 0; j < 3; j++) {
            float light = colours[j];
            for (int i = 0; i < 4; i++) light *= 1 - a[i] * colours[3 + 3 * i + j];
            sum[j] += light;
        }
    }
    for (int j = 0; j < 3; j++) out[((long)j * h + y) * w + x] = sum[j] / 4;
}
extern "C" __global__ void leave(const float* c, const float* grid, const float* shown, const int* inks, const float* colours,
                                 const float* slope, float* by_c, float* by_clear, int grids, int w, int h, double soft) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 2 * w || y >= 2 * h) return;
    float a[4], d[4], s[4], by_a[4] = {0, 0, 0, 0};
    cover(c, grid, shown, inks, grids, (float)soft, x, y, w, h, a, d, s);
    for (int j = 0; j < 3; j++) {
        float light = colours[j] * slope[((long)j * h + y / 2) * w + x / 2] / 4;
        for (int i = 0; i < 4; i++) light *= 1 - a[i] * colours[3 + 3 * i + j];
        for (int i = 0; i < 4; i++) by_a[i] -= light * colours[3 + 3 * i + j] / (1 - a[i] * colours[3 + 3 * i + j]);
    }
    long at = (long)y * 2 * w + x, points = 4L * w * h;
    for (int n = 0; n < grids; n++) by_clear[n * points + at] = by_a[inks[n]] * s[n];
    for (int i = 0; i < 4; i++) by_c[i * points + at] = by_a[i] * d[i];
}
"""


@cache
def _program(torch):
    """PROGRAM, ready for the graphics card, or None where this PyTorch or card cannot take it."""
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils import cpp_extension
        home = cpp_extension.CUDA_HOME
        cpp_extension.CUDA_HOME = home or str(Path(torch.__file__).parent)   # no installed CUDA is needed, but PyTorch asks
        try:
            draw, leave = (torch.cuda._compile_kernel(PROGRAM, name) for name in ("draw", "leave"))
        finally:
            cpp_extension.CUDA_HOME = home
    except Exception:            # an inner part of PyTorch, which may change; the long way gives the same picture
        return None

    def run(kernel, w, h, *arguments):
        kernel(grid=(-(-w // 16), -(-h // 16), 1), block=(16, 16, 1), args=list(arguments))
    return _printed(torch, run, draw, leave)


def _printed(torch, run, draw, leave):
    class Printed(torch.autograd.Function):
        """Light of the paper for each pixel from ink amounts and from how clearly the dots show."""
        @staticmethod
        def forward(ctx, c, shown, grid, inks, colours, soft):
            h, w = c.shape[2:]
            c, shown = c.contiguous(), shown.contiguous()
            ctx.save_for_backward(c, shown, grid, inks, colours)
            ctx.soft = float(soft)
            out = torch.empty(1, 3, h, w, device=c.device)
            run(draw, w, h, c, grid, shown, inks, colours, out, len(inks), w, h, ctx.soft)
            return out

        @staticmethod
        def backward(ctx, slope):
            c, shown, grid, inks, colours = ctx.saved_tensors
            h, w = c.shape[2:]
            by_c, by_shown = torch.empty(1, 4, 2 * h, 2 * w, device=c.device), torch.empty_like(shown)
            run(leave, 2 * w, 2 * h, c, grid, shown, inks, colours, slope.contiguous(), by_c, by_shown,
                len(inks), w, h, ctx.soft)
            return _formulas(torch).gather(by_c), by_shown, None, None, None, None
    return Printed.apply


class Printer:
    """The chain from ink amounts to a scan, for PyTorch."""

    def __init__(self, torch, device, frequency, inks=None, paper=None, black=None, blur=.7, sharp=.3, coarse_colour=True):
        self.torch, self.F, self.device, self.frequency = torch, torch.nn.functional, device, frequency
        self.coarse_colour = coarse_colour
        self.kernels = {}
        solid = torch.tensor(1 - to_light(INKS), dtype=torch.float32, device=device)
        self.start = torch.logit(solid.clamp(.03, .97))
        self.inks = self.start.clone() if inks is None else inks
        self.paper, self.black = paper, black
        self.lens = torch.tensor([blur, sharp], device=device)
        self.sheet = self.stack = None      # colours and grids as PROGRAM takes them
        self.fixed_lens = None       # plain numbers once learned: no waiting for the graphics card
        self.luma = torch.tensor(LUMA, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.fast = _formulas(torch)

    def blur(self, x, size):
        if size in self.kernels:
            k = self.kernels[size]
        else:
            reach = max(1, int(3.5 * float(size.detach() if hasattr(size, "detach") else size) + .5))
            at = self.torch.arange(-reach, reach + 1., device=self.device)
            k = self.torch.exp(-at * at / 2 / size / size)
            k = k / k.sum()
            if isinstance(size, float):
                self.kernels[size] = k
        reach, n = len(k) // 2, x.shape[1]
        x = self.F.pad(x, (reach,) * 4, mode="reflect")
        x = self.F.conv2d(x, k.view(1, 1, 1, -1).expand(n, 1, 1, -1), groups=n)
        return self.F.conv2d(x, k.view(1, 1, -1, 1).expand(n, 1, -1, 1), groups=n)

    def encode(self, light):
        return self.fast.encode(light)

    def decode(self, v):
        return self.fast.decode(v)

    def enlarge(self, x, shape):
        """Even steps between a few cells: the same as F.interpolate, whose slope is slow on graphics cards."""
        sides = []
        for cells, points in zip(x.shape[2:], shape):
            if (cells, points) not in self.kernels:
                at = ((self.torch.arange(points, device=self.device) + .5) * cells / points - .5).clamp(0, cells - 1)
                away = (at[:, None] - self.torch.arange(cells, device=self.device)).abs()
                self.kernels[cells, points] = (1 - away).clamp_min(0)
            sides.append(self.kernels[cells, points])
        return sides[0] @ x @ sides[1].T

    def colour(self, amounts, split=1):
        """Light from paper under layers of ink, averaged over squares of `split` points.
        Ink on black is hardly darker than black alone."""
        black = self.torch.sigmoid(self.black).view(1, 3, 1, 1)
        if self.fixed_lens:          # nothing is learned about the inks any more
            paper = self.torch.sigmoid(self.paper).view(1, 3, 1, 1)
            return black + (1 - black) * self.fast.light(paper, self.torch.sigmoid(self.inks), split, *amounts)
        absorb = self.torch.sigmoid(self.inks)
        light = self.torch.sigmoid(self.paper).view(1, 3, 1, 1)
        for i in range(4):
            light = light * (1 - amounts[i] * absorb[i].view(1, 3, 1, 1))
        light = black + (1 - black) * light
        return self.F.avg_pool2d(light, split) if split > 1 else light

    def cover(self, c, grids, soft, shown):
        """The share of the paper that each ink covers at the drawn points."""
        amounts = list(self.fast.finer(c).clamp(1e-4, 1 - 1e-4).split(1, 1))
        for n, (ink, grid) in enumerate(grids):
            dots = self.fast.dots(amounts[ink], grid, soft)
            amounts[ink] = dots if shown is None else self.torch.lerp(amounts[ink], dots, shown[:, n:n + 1])
        return amounts

    def scan(self, c, grids, soft, shown=None):
        """Dots with slightly soft edges that cover exactly the share c, then the scanner.

        `shown` says how clearly the dots of each grid stand out: 1 for sharp dots, 0 for an even tint.
        """
        torch = self.torch
        points = [SPLIT * n for n in c.shape[2:]]
        if shown is not None:
            shown = self.enlarge(torch.sigmoid(shown), points)
        printed = _program(torch) if shown is not None and len(c) == 1 and self.fixed_lens else None
        if printed:
            if self.sheet is None:
                self.sheet = torch.cat([torch.sigmoid(self.paper)[None], torch.sigmoid(self.inks)]).contiguous()
            if self.stack is None or self.stack[0] is not grids:
                self.stack = (grids, torch.cat([grid for _, grid in grids], 1).contiguous(),
                              torch.tensor([ink for ink, _ in grids], dtype=torch.int32, device=self.device))
            black = torch.sigmoid(self.black).view(1, 3, 1, 1)
            light = black + (1 - black) * printed(c, shown, *self.stack[1:], self.sheet, soft)
        else:
            light = self.colour(self.cover(c, grids, soft, shown), SPLIT)
        spread, sharp = self.fixed_lens or (self.lens[0].clamp(.3, 2), self.lens[1].clamp(0, 3))
        seen = self.encode(self.blur(light, spread))
        return seen + sharp * (seen - self.blur(seen, 1.0))


def solve(printer: Printer, part, grids, steps: int, smooth: float, learn: bool = False, check=None):
    """The ink amounts whose print and scan matches `part` (1 x 3 x H x W, 0..1)."""
    torch, f = printer.torch, printer.frequency
    light = printer.decode(part)
    wide, near = printer.encode(printer.blur(light, 1.1 / f)), printer.encode(printer.blur(light, .55 / f))
    grey = (part * printer.luma).sum(1, keepdim=True)
    tint = printer.blur(part - grey, 1.5) if printer.coarse_colour else part - grey
    first = torch.tensor(_separate(wide.cpu().numpy().transpose(0, 2, 3, 1)).transpose(0, 3, 1, 2),
                         dtype=torch.float32, device=printer.device)
    z = torch.logit(first.clamp(.03, .97)).requires_grad_()
    groups = [{"params": [z], "lr": .12}]
    shown = None
    if not learn:         # some prints and scans hold faint dots, or none, in places
        cells = [max(1, round(s * f / 4)) for s in part.shape[2:]]
        shown = torch.full((len(part), len(grids), *cells), 5.0, device=printer.device, requires_grad=True)
        groups.append({"params": [shown], "lr": .06})
    if learn:
        for p in (printer.inks, printer.paper, printer.black, printer.lens):
            p.requires_grad_()
        groups.append({"params": [printer.inks, printer.paper, printer.black, printer.lens], "lr": .012})
    adam = torch.optim.Adam(groups)
    warm, scale = steps // 4, (.25 / f) ** 2.5   # finer dots need less smoothing per pixel
    for step in range(steps):
        if check:
            check(step / steps)
        done = max(0, (step - warm) / (steps - warm))
        adam.param_groups[0]["lr"] = .12 * (1 - .85 * done)
        c = torch.sigmoid(z)
        flat = printer.colour(c.split(1, 1))
        rough = printer.fast.roughness
        loss = smooth * scale * rough(c) + SMOOTH_COLOUR * scale * smooth / SMOOTH * rough(printer.encode(flat))
        if step < warm:
            loss = loss + 3 * ((printer.encode(printer.blur(flat, 1.1 / f)) - wide) ** 2).mean()
        else:
            seen = printer.scan(c, grids, .3 * (1 - done) + .1 * done, shown)
            seen_grey = (seen * printer.luma).sum(1, keepdim=True)
            seen_tint = seen - seen_grey
            if printer.coarse_colour:
                seen_tint = printer.blur(seen_tint, 1.5)
            loss = (loss + ((seen_grey - grey) ** 2).mean() + ((seen_tint - tint) ** 2).mean()
                    + 3 * ((printer.encode(printer.blur(printer.decode(seen), .55 / f)) - near) ** 2).mean())
        if learn:
            loss = loss + .03 * ((printer.inks - printer.start) ** 2).mean()
        else:
            loss = loss * (grey.numel() / BLOCK ** 2)      # pieces of any size are solved equally well
        adam.zero_grad()
        loss.backward()
        adam.step()
    printer.error = float(loss.detach())
    if learn:
        for p in (printer.inks, printer.paper, printer.black, printer.lens):
            p.requires_grad_(False)
        printer.fixed_lens = float(printer.lens[0].clamp(.3, 2)), float(printer.lens[1].clamp(0, 3))
    with torch.no_grad():
        c = torch.sigmoid(z)
        return printer.encode(printer.colour(c.split(1, 1)))


SMOOTH_COLOUR = 1.0


# ------------------------------------------------------------ the whole picture

def _calibrate(torch, device, frequency, whole, candidates, no_dot_colour, steps, check):
    """Which ink is which, ink colours, paper colour and scanner sharpness, once per page, from places with many dots."""
    size = 192
    lacking = [(0, max(0, size - s)) for s in whole.shape[:2]]
    whole = np.pad(whole, lacking + [(0, 0)], mode="symmetric")
    places = _samples(whole, size, 64)
    colours = np.array([whole[y:y + size, x:x + size].mean((0, 1)) for y, x in places])
    dots = np.array([(lambda p: (p - gaussian_filter(p, 1 / frequency)).std())(
        whole[y:y + size, x:x + size] @ LUMA.astype(np.float32)) for y, x in places])
    chosen = [int(dots.argmax())]
    while len(chosen) < min(4, len(places)):         # the next one differs most in colour
        far = np.min([np.abs(colours - colours[i]).sum(1) for i in chosen], 0)
        chosen.append(int((far * (dots > .3 * dots.max())).argmax()))
    paper = np.clip(to_light(np.quantile(whole[::7, ::7].reshape(-1, 3), .995, axis=0)), .5, .985)
    paper = torch.logit(torch.tensor(paper, dtype=torch.float32, device=device))
    black = np.clip(to_light(np.quantile(whole[::7, ::7].reshape(-1, 3), .0005, axis=0)), .0005, .05)
    black = torch.logit(torch.tensor(black, dtype=torch.float32, device=device))
    parts = [whole[y:y + size, x:x + size] for y, x in (places[i] for i in chosen)]
    batch = torch.tensor(np.stack(parts), dtype=torch.float32, device=device)
    each = [thresholds(torch, part, candidates[0], frequency) for part in batch]
    grids = [(ink, torch.cat([one[n][1] for one in each])) for n, (ink, _) in enumerate(each[0])]
    batch = batch.permute(0, 3, 1, 2)

    def attempt(screens, steps, start, share):
        printer = Printer(torch, device, frequency, paper=paper.clone(), black=black.clone(),
                          coarse_colour=no_dot_colour)
        solve(printer, batch, [(s.ink, grid) for s, (_, grid) in zip(screens, grids)], steps, SMOOTH, learn=True,
              check=lambda d: check(start + share * d))
        return printer

    best = candidates[0]
    if len(candidates) > 1:         # the right inks explain the scan best
        errors = [attempt(c, steps // 3, .7 * n / len(candidates), .7 / len(candidates)).error
                  for n, c in enumerate(candidates)]
        best = candidates[int(np.argmin(errors))]
    return attempt(best, steps, .7, .3), best


def handles(pattern: Pattern, force: bool = False) -> bool:
    """Whether the scan has print dots to reverse."""
    return bool(pattern.main) and (pattern.kind in KINDS or (force and pattern.kind in engine.FORCED))


def prepare(small: np.ndarray, pattern: Pattern, steps: int, check=None):
    """Everything that is decided once for the page: the dot grids, inks, paper and scanner."""
    torch = _torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidates = find_screens(small, pattern)
    whole = small.repeat(3, 2) if small.shape[2] == 1 else small
    if small.shape[2] == 1:
        candidates = [[replace(s, weights=np.ones(3) / 3) for s in c] for c in candidates]
    no_dot_colour = max(np.abs(s.weights - s.weights.mean()).max() for s in candidates[0]) < .06
    printer, screens = _calibrate(torch, device, pattern.main.frequency, whole, candidates, no_dot_colour, steps,
                                  check or (lambda done: None))
    return printer, screens, whole


def process(image: np.ndarray, pattern: Pattern, settings: engine.Settings = engine.Settings(),
            force: bool = False, progress=None, steps: int = 240) -> np.ndarray:
    """Reverse the print of a complete scan. A scan without a dot grid is returned as the same object."""
    torch = _torch()
    try:
        return _process(image, pattern, settings, force, progress, steps, LARGE if torch.cuda.is_available() else BLOCK)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError("The graphics card has too little free memory. Close other programs that use it "
                           "and try again.") from error


def _roomy(torch, part) -> bool:
    """Whether the card has room to solve this piece. Windows would otherwise use the far slower main memory."""
    if part.device.type != "cuda":
        return True
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return free > NEEDS * part.shape[2] * part.shape[3]


def _solve_piece(printer, part, grids, steps, smooth, check):
    """Solves one piece, in halves while other programs leave too little memory on the card."""
    torch = printer.torch
    side = 2 if part.shape[2] >= part.shape[3] else 3
    middle = part.shape[side] // 2
    small = middle < 128
    if small or _roomy(torch, part):
        try:
            return solve(printer, part, grids, steps, smooth, check=check)
        except torch.cuda.OutOfMemoryError:
            if small:
                raise
    torch.cuda.empty_cache()          # after the error is forgotten, for it holds on to the memory
    halves = []
    for n, (first, size) in enumerate(((0, middle + EDGE), (middle - EDGE, part.shape[side] - middle + EDGE))):
        halves.append(_solve_piece(printer, part.narrow(side, first, size),
                                   [(ink, grid.narrow(side, first * SPLIT, size * SPLIT)) for ink, grid in grids],
                                   steps, smooth, lambda done: check((n + done) / 2)))
    ramp = torch.tensor(_ramp(4 * EDGE)[:2 * EDGE], device=part.device)     # how much the second half counts where both are
    ramp = ramp.view(1, 1, -1, 1) if side == 2 else ramp.view(1, 1, 1, -1)
    one, two = halves
    both = torch.lerp(one.narrow(side, middle - EDGE, 2 * EDGE), two.narrow(side, 0, 2 * EDGE), ramp)
    return torch.cat([one.narrow(side, 0, middle - EDGE), both,
                      two.narrow(side, 2 * EDGE, two.shape[side] - 2 * EDGE)], side)


def _ramp(size) -> np.ndarray:
    """How much a piece counts from edge to edge, so that neighbours blend into each other."""
    ramp = np.clip((np.arange(size) - EDGE / 2 + .5) / EDGE, 0, 1)
    return np.minimum(ramp, ramp[::-1]).astype(np.float32)


def _process(image, pattern, settings, force, progress, steps, size) -> np.ndarray:
    if not handles(pattern, force) or settings.strength <= 0:
        return image
    if image.shape[2] == 4:
        raise ValueError("Reverse print works with colour (RGB) and grey scans, not with CMYK files")
    torch = _torch()
    tell = progress or (lambda done: None)
    tell(0.0)
    chosen, usual = engine.filtered(image, pattern, settings.strength, force)
    tell(.03)
    top = np.iinfo(image.dtype).max
    reduce = 1                              # dots of very fine scans are drawn with fewer pixels
    while pattern.main.frequency * reduce < .11:
        reduce *= 2
    small = patterns.reduced(image, reduce).astype(np.float32) / top
    grids = Pattern(pattern.kind, [_scaled(g, reduce) for g in pattern.grids])
    h, w = small.shape[:2]
    rows, columns = (-(-n // (size - 2 * EDGE)) for n in (h, w))
    down, right = -(-h // rows), -(-w // columns)           # pieces of equal size that just cover the page
    tall, wide = down + 2 * EDGE, right + 2 * EDGE
    places = [(y, x) for y in range(0, rows * down, down) for x in range(0, columns * right, right)]
    share = np.outer(_ramp(tall), _ramp(wide))[..., None]
    smooth = SMOOTH * settings.strength ** 2

    printer, screens, whole = prepare(small, grids, steps, lambda d: tell(.05 + .1 * d))
    full = np.pad(whole, ((EDGE, EDGE + rows), (EDGE, EDGE + columns), (0, 0)), mode="symmetric")
    out = np.zeros_like(full)
    weight = np.zeros(full.shape[:2] + (1,), np.float32)
    for n, (y, x) in enumerate(places):
        part = torch.tensor(full[y:y + tall, x:x + wide], device=printer.device)
        waves = thresholds(torch, part, screens, grids.main.frequency)
        got = _solve_piece(printer, part.permute(2, 0, 1)[None], waves, steps, smooth,
                           lambda d: tell(.15 + .82 * (n + d) / len(places)))
        out[y:y + tall, x:x + wide] += got[0].permute(1, 2, 0).cpu().numpy() * share
        weight[y:y + tall, x:x + wide] += share
    out = (out / np.maximum(weight, 1e-6))[EDGE:EDGE + h, EDGE:EDGE + w]
    if small.shape[2] == 1:
        out = out.mean(2, keepdims=True)
    if reduce > 1:
        out = np.stack([_enlarge(out[..., c], image.shape[:2]) for c in range(out.shape[2])], -1)
    out = _same_colours(out, usual.astype(np.float32) / top, 1.5 / pattern.main.frequency)
    out = np.clip(out * top + .5, 0, top).astype(image.dtype)
    # Where print and model differ a little, a trace of the dots is left. It is known where the
    # dots are, so the trace is measured over the page and taken out everywhere in one go.
    out = engine.apply_filter(out, engine.leftovers(out, image, pattern, chosen), scan=image)
    out = engine._without_lines(out, image, pattern, settings.strength)
    out = _without_grain(out, pattern, settings.strength)
    if settings.sharpen:
        out = engine.apply_filter(out, engine.Filter(sharpen=settings.sharpen))
    tell(1.0)
    return out


def _without_grain(picture, pattern, strength):
    top = np.float32(np.iinfo(picture.dtype).max)
    share = LUMA.astype(np.float32) if picture.shape[2] == 3 else np.ones(1, np.float32)
    grey = picture.astype(np.float32) @ share / top
    change = (grain.remove(grey, pattern.main.frequency, strength ** 2) - grey) * top
    return np.clip(picture + change[..., None] + .5, 0, top).astype(picture.dtype)


def _scaled(grid, by):
    return replace(grid, frequency=grid.frequency * by)


def _enlarge(plane, shape):
    from PIL import Image
    return np.asarray(Image.fromarray(plane).resize(shape[::-1], Image.BICUBIC))


def _same_colours(picture, usual, size):
    """Hold the colours to those of the usual descreen, with one wide blur over the whole picture."""
    return np.stack([picture[..., c] + gaussian_filter(usual[..., c] - picture[..., c], size)
                     for c in range(picture.shape[2])], -1)
'''


# ------------------------------------------------------------ descreen.steady
PARTS['descreen.steady'] = r'''"""After the descreen: takes out faint straight lines that the print itself left.

Dots of overlapping inks, and the raster of the printing plate, also make waves of 7 to 10 pixels that
run straight across or down. The descreen lowers them, but in even areas a trace can remain that looks like fine
stripes. Such a wave stays in step over a long way, unlike anything in the picture. So each is followed over that
way, only where the page is plain enough to read it, and the wave found is subtracted under everything there,
in proportion to the print dots at each place.

Rule: one formula with the same numbers for every pixel, and one brightness for all colours.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .patterns import Pattern, workers

LOWEST, HIGHEST = .25, .65   # shares of the dot frequency between which waves are looked for
NEAR, FAR = 2.2, 7.0         # dot periods over which a wave is read, and over which it has to stay in step
PLAIN = 3.0                  # tones of 0..255: more contrast than this is lettering or artwork and is not read
FAINT = 2.0                  # tones: weaker dots than this make no waves
STEADY = .2, .7              # share of a wave that is in step: nothing is done below the first, all above the second
ROOM = .1                    # share of the surroundings that has to be plain
MOST = 4.0                   # tones: a trace is never stronger


def _bands(rows: int, k: int) -> list[slice]:
    """Rows in portions for the cores, each a multiple of k."""
    size = max(1, rows // k // (4 * workers()) + 1) * k
    return [slice(y, min(y + size, rows)) for y in range(0, rows, size)]


def _all(work, rows: int, k: int):
    with ThreadPoolExecutor(workers()) as pool:
        list(pool.map(work, _bands(rows, k)))


def _read(grey: np.ndarray, at, size: float, step: int, wide: int) -> np.ndarray:
    """The wave `at` over `size` pixels, at every `wide`-th pixel. `grey` holds every `step`-th, averaged."""
    u, v = at
    k = wide // step
    h, w = (n // k for n in grey.shape)
    down, across = (np.exp(-2j * np.pi * f * (np.arange(n * k) * step + (step - 1) / 2)).astype(np.complex64).reshape(n, k)
                    for f, n in ((v, h), (u, w)))
    wave = np.empty((h, w), np.complex64)

    def band(rows):
        part = grey[rows, :w * k].reshape(-1, k, w, k)
        real, imag = (np.einsum("akwb,wb->akw", part, turn) for turn in (across.real, across.imag))
        wave[rows.start // k:rows.stop // k] = np.einsum("akw,ak->aw", real + 1j * imag, down[rows.start // k:rows.stop // k])

    _all(band, h * k, k)
    wave /= k * k * np.sinc(u * step) / np.sinc(u) * np.sinc(v * step) / np.sinc(v)      # what averaging took from it
    return _soft(wave, size / wide)


def _soft(plane: np.ndarray, size: float) -> np.ndarray:
    if np.iscomplexobj(plane):
        return _soft(plane.real, size) + 1j * _soft(plane.imag, size)
    first, out = np.empty(plane.shape, np.float32), np.empty(plane.shape, np.float32)

    def across(rows):
        gaussian_filter1d(plane[rows], size, axis=1, truncate=3, output=first[rows])

    def down(columns):
        gaussian_filter1d(first[:, columns], size, axis=0, truncate=3, output=out[:, columns])

    _all(across, plane.shape[0], 1)
    _all(down, plane.shape[1], 1)
    return out


def _blocks(plane: np.ndarray, k: int) -> np.ndarray:
    h, w = (n // k for n in plane.shape)
    out = np.empty((h, w), np.float32)

    def band(rows):
        part = plane[rows, :w * k]
        out[rows.start // k:rows.stop // k] = sum(part[i::k, j::k] for i in range(k) for j in range(k)) / k ** 2

    _all(band, h * k, k)
    return out


def _draw(wave: np.ndarray, at, shape, wide: int, step: int) -> np.ndarray:
    """The wave at every `step`-th pixel, averaged, from its values at every `wide`-th pixel."""
    turned = []
    for n, small, f in zip(shape, wave.shape, at[::-1]):
        x = np.arange(n // step) * step + (step - 1) / 2
        place = np.clip((x - (wide - 1) / 2) / wide, 0, small - 1)
        first = np.minimum(place.astype(int), max(small - 2, 0))
        turned.append((first, np.minimum(first + 1, small - 1), (place - first).astype(np.float32),
                       (np.exp(2j * np.pi * f * x) * np.sinc(f * step) / np.sinc(f)).astype(np.complex64)))
    (a, b, part, down), (c, d, side, across) = turned
    out = np.empty((len(a), len(c)), np.float32)
    one, two = wave[:, c] * ((1 - side) * across), wave[:, d] * (side * across)
    both = one + two

    def band(rows):
        first, second = both[a[rows]], both[b[rows]]
        share, turn = part[rows][:, None], down[rows][:, None]
        out[rows] = ((first.real * (1 - share) + second.real * share) * turn.real
                     - (first.imag * (1 - share) + second.imag * share) * turn.imag)

    _all(band, len(a), 1)
    return out


def waves(pattern: Pattern, dots: float) -> tuple[list, list]:
    """The waves of the dots themselves, and the coarser ones that the page was seen to hold."""
    main, own, coarse = pattern.main, [], []
    for g in pattern.grids:
        if not g.square:
            continue
        if .9 < g.frequency / dots < 1.15 and g.coverage > .03 * main.coverage and g.amplitude > .1 * main.amplitude:
            found, near = own, .05 * dots
        elif LOWEST < g.frequency / dots < HIGHEST:
            found, near = coarse, .015 * dots
        else:
            continue
        found += [p for p in g.points if all(min(np.hypot(p[0] - s * o[0], p[1] - s * o[1]) for s in (1, -1)) > near
                                             for o in found)]
    return own, coarse


def remove(result: np.ndarray, scan: np.ndarray, pattern: Pattern, dots: float, strength: float = 1.0) -> np.ndarray:
    """`result`, made from the `scan`, without the traces."""
    own, coarse = waves(pattern, dots)
    if not own or not coarse or min(result.shape[:2]) < 8 * FAR / dots:
        return result
    top = np.iinfo(result.dtype).max
    tones = np.float32(255 / top)
    share = np.array([.299, .587, .114] if result.shape[2] == 3 else [1 / result.shape[2]] * result.shape[2], np.float32)
    step = max(1, int(.56 / dots))
    wide = 2 * step
    near, far = NEAR / dots, FAR / dots
    shape = result.shape[:2]

    dotted = _grey(scan, share * tones)
    inks = np.sqrt(sum(np.abs(_read(dotted, at, near, 1, wide)) ** 2 for at in own)).astype(np.float32)
    grey = _blocks(_grey(result, share * tones), step)
    grey -= _soft(grey, 1.7 / dots / step)
    contrast = _blocks(grey * grey, 2)
    h, w = (min(a, b) for a, b in zip(inks.shape, contrast.shape))
    inks = inks[:h, :w]
    plain = 1 / (1 + _soft(contrast, near / wide)[:h, :w] ** 2 / PLAIN ** 4)

    def along(part):                    # so smooth that every 4th value is enough
        if np.iscomplexobj(part):
            return along(part.real) + 1j * along(part.imag)
        return _soft(_blocks(part, 4), far / wide / 4)

    def everywhere(part):
        return _draw(part, (0, 0), (h, w), 4, 1)

    weight = plain * inks
    room = np.clip(along(plain) / ROOM, 0, 1)
    there = along(weight * inks)
    total = np.zeros(shape, np.float32)
    for at in coarse:
        wave = 2 * _read(grey, at, near, step, wide)[:h, :w]
        steady = along(weight * wave) / (there + .02 * FAINT)      # for each tone of the dots
        in_step = np.abs(steady) ** 2 * there / (along(plain * np.abs(wave) ** 2) + 1e-6)
        steady = steady * room * np.clip((in_step - STEADY[0]) / (STEADY[1] - STEADY[0]), 0, 1)
        found = (everywhere(steady) + 1j * everywhere(-1j * steady)) * inks
        found = (found / np.maximum(np.abs(found) / MOST, 1)).astype(np.complex64)
        grey -= _draw(found, at, tuple(n * step for n in grey.shape), wide, step)
        total += _draw(found, at, shape, wide, 1)
    total *= min(strength, 1.0) / tones
    out = np.empty_like(result)

    def band(rows):
        out[rows] = np.clip(result[rows] - total[rows][..., None] + .5, 0, top)

    _all(band, len(out), 1)
    return out


def _grey(image: np.ndarray, share: np.ndarray) -> np.ndarray:
    out = np.empty(image.shape[:2], np.float32)

    def band(rows):
        out[rows] = sum(image[rows, :, c] * s for c, s in enumerate(share))

    _all(band, len(image), 1)
    return out
'''


class Parts(MetaPathFinder, InspectLoader):
    """Lets Python import the parts from this file."""

    def find_spec(self, name, path=None, target=None):
        if name in PARTS:
            return importlib.util.spec_from_loader(name, self, origin=str(HERE), is_package=name == "descreen")

    def is_package(self, name):
        return name == "descreen"

    def get_source(self, name):
        return PARTS[name]


sys.meta_path.insert(0, Parts())
from descreen import places  # noqa: E402

HOME = places.data() / "dependencies"


def python(windowed=False) -> Path:
    if WINDOWS:
        return HOME / "Scripts" / ("pythonw.exe" if windowed else "python.exe")
    return HOME / "bin" / "python"


def read(name) -> str:
    try:
        return (HOME / name).read_text()
    except OSError:
        return ""


def ready() -> bool:
    return python().exists() and read("installed.txt").split() == REQUIREMENTS and bool(read("torch.txt"))


def tell(message):
    if WINDOWS:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "Scan Moiré Removal", 0x30)
    else:
        print(message, file=sys.stderr)


def install() -> bool:
    """Runs in a window of its own that shows the progress. False if the program cannot start."""
    log = places.Log("startup")
    pip = [str(python()), "-m", "pip", "install", *(["--log", str(log.path)] if log.path else [])]
    try:
        if read("installed.txt").split() != REQUIREMENTS or not python().exists():
            print("Installing what the program needs. This takes a few minutes.", flush=True)
            if not python().exists():
                HOME.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, "-m", "venv", str(HOME)], check=True)
            subprocess.run([*pip, *REQUIREMENTS], check=True)
            (HOME / "installed.txt").write_text("\n".join(REQUIREMENTS) + "\n")
    except (OSError, subprocess.CalledProcessError) as error:
        log.write(f"Installation failed: {error}")
        print(f"\nInstallation failed: {places.reason(error)}\nCheck the internet connection and start the program again.")
        return False
    if not read("torch.txt"):
        from shutil import which
        kind = "cu132" if which("nvidia-smi") else "cpu"
        print("Installing PyTorch for the Reverse print mode. This is a large download, only once.", flush=True)
        if subprocess.run([*pip, "torch", "--index-url", f"https://download.pytorch.org/whl/{kind}"]).returncode:
            print("\nPyTorch could not be installed. The Filter mode works without it; Reverse print will not.")
            input("Press Enter to start the program. ")
        else:
            (HOME / "torch.txt").write_text(kind + "\n")
    return True


def start(arguments) -> int:
    """The program itself, inside its own Python."""
    if arguments[:1] == ["--window"] or not arguments:
        try:
            from descreen.app import run
            return run(arguments[1:])
        except Exception as error:      # there is no console that could show it
            import traceback
            places.Log("startup").write(traceback.format_exc())
            tell(f"The program could not start: {places.reason(error)}")
            return 1
    from descreen.cli import main
    return main(arguments)


def open_window(arguments):
    subprocess.Popen([str(python(windowed=True)), str(HERE), "--window", *arguments])


def launch(arguments) -> int:
    """Hand over to the program's own Python, after installing it if needed."""
    if sys.version_info < (3, 11):
        tell("Python 3.11 or newer is needed. Get it from https://www.python.org/downloads/")
        return 1
    if arguments[:1] == ["--install"]:
        arguments = arguments[1:]
        if not install():
            input("Press Enter to close. ")
            return 1
        open_window(arguments)
        return 0
    if sys.stdout is not None and arguments:         # a command line waits for the result
        if not ready() and not install():
            return 1
        return subprocess.call([str(python()), str(HERE), *arguments])
    if ready():
        open_window(arguments)          # with the scans and folders that were dropped on this file, if any
        return 0
    console = Path(sys.executable).with_name("python.exe") if WINDOWS else sys.executable
    subprocess.Popen([str(console), str(HERE), "--install", *arguments],
                     creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
    return 0


if __name__ == "__main__":
    inside = HOME.exists() and Path(sys.prefix).resolve() == HOME.resolve()
    sys.exit((start if inside else launch)(sys.argv[1:]))

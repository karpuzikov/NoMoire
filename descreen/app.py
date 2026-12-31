"""Desktop window (PySide6)."""
from __future__ import annotations

import re
import shutil
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame,
                               QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton,
                               QScrollArea, QSlider, QStackedWidget, QToolTip, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from . import __version__, card, engine, files, patterns, places, report, reverse

FILTER = "Scans (" + " ".join("*" + e for e in files.EXTENSIONS) + ")"
NAMES = {"original": "Original", "filter": "Filter", "reverse": "Reverse print"}
METHODS = {"filter": ("filter",), "reverse": ("reverse",), "both": ("filter", "reverse")}
OPEN = 3                            # the column of the list with the buttons that open results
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
#row {{ min-height: 24px; border-radius: 14px; padding: 0 10px; }}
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
QTreeWidget::item {{ padding: 0 8px; }}
QTreeWidget::item:selected {{ background: {RAISED}; color: white; }}
QHeaderView::section {{ background: {DARK}; color: #94a3b8; border: none; padding: 10px 8px; }}
QProgressBar {{ height: 8px; border: none; border-radius: 4px; background: {DARK}; }}
QProgressBar::chunk {{ border-radius: 4px; background: #6366f1; }}
QScrollBar:vertical {{ width: 8px; background: transparent; }}
QScrollBar::handle:vertical {{ background: {RAISED}; border-radius: 4px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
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
            # A result can be a few rows larger: each lost row of the scan is put back. It is never stretched.
            shown = self.images[name]
            target = QRectF(origin.x() - (shown.width() - image.width()) // 2 * scale,
                            origin.y() - (shown.height() - image.height()) // 2 * scale,
                            shown.width() * scale, shown.height() * scale)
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
                           f"  {NAMES[method]} took {seconds:.1f} s on the {where}{restored(scan.pixels, result)}")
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


def restored(scan, result) -> str:
    rows = sum(result.shape[:2]) - sum(scan.shape[:2])
    return f", {rows} lost row{'s' * (rows > 1)} put back" if rows else ""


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

    def __init__(self, parent=None, button: str = ""):
        super().__init__(parent)
        self.path: Path | None = None
        self.text = label()
        self.button = folder_button("Show in folder", lambda: places.reveal(self.path))
        if button:                              # with its name on it, above the text
            self.button.setObjectName("")
            self.button.setText(button)
            self.button.setAccessibleName(button)
        row = QVBoxLayout(self) if button else QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(self.button, 0, Qt.AlignTop | Qt.AlignLeft)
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
        self.table.setHeaderLabels(["Scan", "State", "Folder", "Open result"])
        self.table.header().setStretchLastSection(False)
        self.table.header().setSectionResizeMode(QHeaderView.Stretch)
        self.table.header().setSectionResizeMode(OPEN, QHeaderView.Fixed)
        self.table.setColumnWidth(OPEN, 250)
        self.table.itemActivated.connect(        # double-click or Enter
            lambda item, _: self.open_results(self.made.get(self.table.indexOfTopLevelItem(item), ())))
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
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
        self.status = PathText(button="Open folder")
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
                self.show_results(i, [folders[i] / path.name for path in made])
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
        rows = [QTreeWidgetItem([path.name, "Waiting", path.absolute().parent.name]) for path in scans]
        for row in rows:
            row.setSizeHint(OPEN, QSize(0, 34))     # room for the buttons, so that no row grows when they come
        self.table.addTopLevelItems(rows)
        self.table.setColumnHidden(2, len({path.absolute().parent for path in scans}) == 1)
        self.say(f"{other} other files are left out" if other else "")
        self.show_state()
        if at_once:
            self.run_or_stop()

    # ---- work

    def run_or_stop(self):
        if self.job is not None:
            made, unsaved = self.job.made, self.job.unsaved
            self.stop()
            self.unsaved = made if unsaved else {}
            self.at_once = False
            for i in range(self.table.topLevelItemCount() if self.batch else 0):
                state = self.table.topLevelItem(i).text(1)
                if state == "Waiting" or state.endswith("…"):
                    self.set_state(i, "– Stopped")
                self.show_results(i, made.get(i, []), saved=not unsaved)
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
                self.show_results(i, [])
            self.start(Job(self, self.settings(), METHODS[self.method.value()], batch=list(zip(self.batch, folders)),
                           unsaved=not save))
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
        elif self.job and i in self.job.made:
            self.show_results(i, self.job.made[i], saved=not self.job.unsaved)

    def show_results(self, i: int, made: list[Path], saved: bool = True):
        """One button in the row for each finished file, after the button for their folder once they are saved."""
        item = self.table.topLevelItem(i)
        if self.table.itemWidget(item, OPEN):
            self.table.itemWidget(item, OPEN).hide()        # it is deleted a moment later
        self.table.removeItemWidget(item, OPEN)
        self.made[i] = list(made)
        if not made:
            return
        buttons = QWidget()
        row = QHBoxLayout(buttons)
        row.setContentsMargins(4, 0, 4, 0)
        row.setSpacing(6)
        if saved:
            row.addWidget(folder_button("Show in folder", lambda: places.reveal(made[0])))
        for path in made:
            method = next((m for m, end in files.SUFFIXES.items() if path.stem.endswith(end)), None)
            button = QPushButton(NAMES.get(method, "Report"))
            button.setObjectName("row")
            button.setToolTip(f"Open {path.name}")
            button.setAccessibleName(f"Open {path.name}")
            button.clicked.connect(lambda _=False, path=path: self.open_results([path]))
            row.addWidget(button)
        row.addStretch()
        self.table.setItemWidget(item, OPEN, buttons)

    def open_results(self, paths):
        for path in paths:
            try:
                if not path.exists():
                    raise FileNotFoundError(2, "it is no longer there")
                places.open_file(path)
            except OSError as error:
                self.show_error(f"{path.name} was not opened: {places.reason(error)}")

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
                          + (f" on the {reverse.device_name()}" if method == "reverse" or card.used else "")
                          + restored(self.scan.pixels, result))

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
        self.unsaved = self.job.made if self.job.unsaved else {}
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

"""Desktop window (PySide6)."""
from __future__ import annotations

import re
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider,
                               QVBoxLayout, QWidget)

from . import __version__, card, engine, files, patterns, report, reverse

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
QPushButton {{ background: {RAISED}; border: none; border-radius: 17px; padding: 0 16px; min-height: 34px;
    font-weight: 500; }}
QPushButton:hover {{ background: #475569; }}
QPushButton:focus {{ border: 1px solid #818cf8; }}
QPushButton:disabled {{ color: #64748b; background: #273449; }}
#run {{ background: {ACCENT}; color: white; font-weight: 600; }}
#run:hover {{ background: #6366f1; }}
#run:disabled {{ background: #312e81; color: #8b8fc7; }}
#choice {{ background: {DARK}; border-radius: 19px; }}
#choice QPushButton {{ background: transparent; border-radius: 15px; min-height: 30px; padding: 0 13px; }}
#choice QPushButton:hover:enabled {{ background: {PANEL}; }}
#choice QPushButton:checked {{ background: {RAISED}; color: white; }}
#choice QPushButton:disabled {{ color: #526079; }}
QSlider {{ min-height: 22px; }}
QSlider::groove:horizontal {{ height: 8px; border-radius: 4px; background: {RAISED}; }}
QSlider::sub-page:horizontal {{ border-radius: 4px; background: #64748b; }}
QSlider::handle:horizontal {{ width: 18px; margin: -5px 0; border-radius: 9px; background: {TEXT}; }}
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
    """Two pictures of the same scan, one on each side of a line. The line goes where you click."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(560, 360)
        self.images: dict[str, QImage] = {}
        self.split = 0.5
        self.zoom = 0.0  # 0 fits the window
        self.centre = QPointF(0.5, 0.5)
        self._drag = None
        self._scaled: dict = {}
        self.sides = Choice(NAMES, self), Choice(NAMES, self)
        for side in self.sides:
            side.chosen.connect(self.update)
            side.setToolTip("What to show on this side of the line")
            side.hide()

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
            painter.drawText(self.rect(), Qt.AlignCenter, "Drop scans or folders here")
            return
        scale = self._scale()
        origin = self._origin(scale)
        image = self.images["original"]
        target = QRectF(origin.x(), origin.y(), image.width() * scale, image.height() * scale)
        line, height = self.split * self.width(), self.height()
        left, right = (side.value() for side in self.sides)
        for name, clip in ((left, QRectF(0, 0, line, height)), (right, QRectF(line, 0, self.width() - line, height))):
            painter.setClipRect(clip)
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
    finished_batch = Signal(int, int, list, list)
    failed = Signal(str)

    def __init__(self, parent: QObject, settings: engine.Settings | None = None, methods=(), force: bool = False,
                 scan=None, pattern=None, path: Path | None = None, batch: list[tuple[Path, Path]] | None = None):
        super().__init__(parent)
        self.settings, self.methods, self.force = settings, methods, force
        self.scan, self.pattern, self.path = scan, pattern, path
        self.batch = batch              # scans, each with the folder for its results

    def _clean(self, scan, pattern, label, start=0.0, share=1.0):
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
            tell(0.0)
            result = engine.process(scan.pixels, pattern, replace(self.settings, method=method), self.force, tell)
            yield method, result, time.perf_counter() - began

    def run(self):
        try:
            if self.batch is not None:
                self._run_batch()
            elif self.scan is None:
                self._open()
            else:
                for method, result, seconds in self._clean(self.scan, self.pattern, ""):
                    self.cleaned.emit(method, result, seconds)
                self.finished_scan.emit()
        except engine.Cancelled:
            pass
        except Exception as error:  # shown to the person instead of closing the window
            self.failed.emit(str(error) or type(error).__name__)

    def _open(self):
        self.progress.emit(0.0, "Reading the scan…")
        card.wake()
        scan = files.load(self.path)
        self.progress.emit(0.5, "Looking for a moiré pattern…")
        self.opened.emit(self.path, scan, patterns.detect(scan.pixels, scan.dpi))

    def _run_batch(self):
        problems, unknown, saved, skipped, count = [], [], 0, 0, len(self.batch)
        for i, (path, folder) in enumerate(self.batch):
            try:
                scan = files.load(path)
                pattern = patterns.detect(scan.pixels, scan.dpi)
                changed = False
                for method, result, _ in self._clean(scan, pattern, f"{i + 1} of {count}: {path.name}, ",
                                                     i / count, 1 / count):
                    if result is not scan.pixels:
                        files.save(files.default_output(path, folder, method), replace(scan, pixels=result), path)
                        changed = True
                saved, skipped = saved + changed, skipped + (not changed)
                if pattern.kind == patterns.UNKNOWN:
                    report.save(report.default_output(path, folder), path, scan, pattern)
                    unknown.append(path.name)
            except engine.Cancelled:
                raise
            except Exception as error:
                problems.append(f"{path.name}: {error}")
        self.finished_batch.emit(saved, skipped, problems, unknown)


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
        self.at_once = False                     # the scan that is being opened is to be cleaned and saved
        self.job: Job | None = None
        self.view = CompareView()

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
        self.instant.setToolTip("Drop scans or folders on the window: they are cleaned and saved without another click")
        self.found = label()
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
        self.output_label = label()
        self.output_button = QPushButton("Change folder")
        self.output_button.clicked.connect(self.choose_output)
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
        self.status = label()

        self.save_title = label("Step 4", "step")
        self.save_buttons = {}
        for method in ("filter", "reverse"):
            button = QPushButton(f"Save {NAMES[method]}")
            button.clicked.connect(lambda _=False, method=method: self.save([method]))
            self.save_buttons[method] = button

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
                     left(self.output_button), left(self.run_button),
                     self.bar, self.status,
                     12, self.save_title, left(*self.save_buttons.values())):
            if isinstance(item, int):
                side.addSpacing(item)
            elif isinstance(item, QWidget):
                side.addWidget(item)
            else:
                side.addLayout(item)
        side.addStretch()
        side.addWidget(label("Click or drag on the picture to move the line. Drag with the right button to move the "
                             "picture. The wheel zooms, a double-click switches to 100%.", "small"))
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
        row.addWidget(self.view, 1)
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
            self.found.setText(f"{count(len(self.batch))} in "
                               + (str(folders[0]) if len(folders) == 1 else f"{len(folders)} folders"))
        else:
            self.found.setText(f"{self.path.name}\n{self.pattern.describe()}" if self.scan
                               else "Or drop scans and folders on the window. Only scans with a moiré pattern "
                                    "are processed.")
        self.force.setVisible(faint)
        self.report_button.setVisible(unknown)
        self.output_label.setText(self.target_text())
        self.output_button.setVisible(self.place.value() == "picked")
        for part in (self.open_button, self.folder_button, self.instant, self.place, self.output_button, self.method,
                     *self.sliders.values(), self.force):
            part.setEnabled(not busy)
        self.run_button.setText("Stop" if busy else "Remove moiré")
        self.run_button.setEnabled(busy or whole or self.scan is not None)
        self.bar.setVisible(busy)
        self.status.setVisible(bool(self.status.text()))
        self.save_title.setVisible(not whole)
        for method, button in self.save_buttons.items():
            button.setVisible(not whole)
            button.setEnabled(method in self.results and not busy)

    def say(self, text: str):
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def target_text(self) -> str:
        return {"subfolder": f"A “{files.SUBFOLDER}” folder beside each scan", "same": "The folder of each scan",
                "picked": str(self.picked) if self.picked else "No folder picked yet"}[self.place.value()]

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
        """Saves results of the open scan in the chosen place."""
        if not self.ready_to_save():
            return
        folder, = files.target_folders([self.path], self.place.value(), self.picked)
        try:
            for method in methods:
                target = files.default_output(self.path, folder, method)
                files.save(target, replace(self.scan, pixels=self.results[method]), self.path)
            self.say(f"Saved in {folder}")
        except (OSError, ValueError) as error:
            self.show_error(str(error))

    def choose_report(self):
        name, _ = QFileDialog.getSaveFileName(
            self, "Save the pattern report", str(report.default_output(self.path)), "Report (*.zip)")
        if name:
            try:
                report.save(name, self.path, self.scan, self.pattern)
                self.say(f"Saved {Path(name).name}")
            except (OSError, ValueError) as error:
                self.show_error(str(error))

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
        at_once = dropped and self.instant.isChecked() and self.ready_to_save()
        if len(scans) == 1 and not Path(items[0]).is_dir():
            self.batch, self.at_once = [], at_once
            self.start(Job(self, path=scans[0]))
            return
        self.batch = scans
        self.say(f"{count(len(scans))} ready. Press “Remove moiré” to clean and save."
                 + (f" {other} other files are left out." if other else ""))
        self.show_state()
        if at_once:
            self.run_or_stop()

    # ---- work

    def run_or_stop(self):
        if self.job is not None:
            self.stop()
            self.at_once = False
            self.say("Stopped")
            self.show_state()
        elif self.batch:
            if self.ready_to_save():
                folders = files.target_folders(self.batch, self.place.value(), self.picked)
                self.start(Job(self, self.settings(), METHODS[self.method.value()], batch=list(zip(self.batch, folders))))
        else:
            self.times = []
            self.start(Job(self, self.settings(), METHODS[self.method.value()], self.force.isChecked(),
                           self.scan, self.pattern, self.path))

    def stop(self):
        if self.job is not None:
            self.job.blockSignals(True)
            self.job.requestInterruption()
            self.job.wait()
            self.job.deleteLater()
            self.job = None

    def start(self, job: Job):
        self.stop()
        self.job = job
        job.progress.connect(self.on_progress)
        job.opened.connect(self.on_opened)
        job.cleaned.connect(self.on_cleaned)
        job.finished_scan.connect(self.on_finished)
        job.finished_batch.connect(self.on_batch)
        job.failed.connect(self.on_failed)
        self.bar.setValue(0)
        self.show_state()
        job.start()

    def finish(self, text: str):
        self.job.wait()
        self.job.deleteLater()
        self.job = None
        self.say(text)
        self.show_state()

    def on_progress(self, done: float, text: str):
        self.bar.setValue(round(done * 1000))
        self.say(text)

    def on_opened(self, path, scan, pattern):
        self.path, self.scan, self.pattern, self.results = path, scan, pattern, {}
        self.view.show_scan(to_qimage(scan))
        self.force.setChecked(False)
        self.setWindowTitle(f"{path.name} – Scan Moiré Removal")
        self.finish("")
        if pattern.kind == patterns.UNKNOWN:
            self.show_notice("This scan has a repeating pattern that the program does not know yet, so it will be "
                             "left as it is.\n\nPress “Save pattern report…” and send that file to Claude "
                             "to have the pattern added.")
        elif self.at_once:
            self.run_or_stop()

    def on_cleaned(self, method: str, result, seconds: float):
        if result is self.scan.pixels:
            return
        self.results[method] = result
        self.view.set_result(method, to_qimage(replace(self.scan, pixels=result)))
        self.save_buttons[method].setEnabled(True)
        self.times.append(f"{NAMES[method]}: {seconds:.1f} s"
                          + (f" on the {reverse.device_name()}" if method == "reverse" or card.used else ""))

    def on_finished(self):
        text = "\n".join(self.times) or "Not processed: there is no pattern to remove"
        if "reverse" in self.job.methods and not reverse.handles(self.pattern, self.job.force) and self.times:
            text += "\nThere are no dots to reverse, so only the filter was used"
        self.finish(text)
        if self.at_once and self.results:
            self.save(list(self.results))
            self.say(f"{text}\n{self.status.text()}")
        self.at_once = False

    def on_batch(self, saved: int, skipped: int, problems: list, unknown: list):
        where = self.target_text()
        self.finish(f"{count(saved)} cleaned" + (f" and saved. {where}" if saved else "")
                    + (f". {skipped} without a pattern to remove were skipped" if skipped else ""))
        if unknown:
            self.show_notice("These scans have a pattern that the program does not know yet, so they were "
                             "skipped:\n" + "\n".join(unknown) + "\n\nTheir pattern reports (_moire-report.zip) "
                             "are with the results. Send them to Claude to have the pattern added.")
        if problems:
            self.show_error("Some scans could not be cleaned:\n" + "\n".join(problems))

    def on_failed(self, message: str):
        self.at_once = False
        self.finish("")
        self.show_error(message)

    def show_error(self, message: str):
        QMessageBox.warning(self, "Scan Moiré Removal", message)

    def show_notice(self, message: str):
        QMessageBox.information(self, "Unknown pattern found", message)

    def closeEvent(self, event):
        self.stop()
        if self.store:
            self.store.setValue("at_once", self.instant.isChecked())
            self.store.setValue("place", self.place.value())
            self.store.setValue("picked", str(self.picked or ""))
        event.accept()


def run(dropped=()) -> int:
    app = QApplication(sys.argv)
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    window = Window(QSettings(QSettings.IniFormat, QSettings.UserScope, "Scan Moire Removal", "window"))
    window.show()
    if dropped:
        QTimer.singleShot(0, lambda: window.take(dropped, dropped=True))
    return app.exec()

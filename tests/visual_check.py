"""Screenshots of every state of the window, with checks that nothing overlaps or is cut off.

python tests/visual_check.py FOLDER [--scale 1.25]        It uses made-up scans only.
Without a screen, set QT_QPA_PLATFORM=offscreen. The pictures still have to be looked at.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

if "--scale" in sys.argv:
    os.environ["QT_SCALE_FACTOR"] = sys.argv[sys.argv.index("--scale") + 1]
os.environ["SCAN_MOIRE_REMOVAL_DATA"] = tempfile.mkdtemp()
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
if not (HERE.parent / "descreen").exists():         # beside the one file instead of the source
    from importlib.machinery import SourceFileLoader
    from importlib.util import module_from_spec, spec_from_loader
    loader = SourceFileLoader("one_file", str(max(HERE.parent.glob("*.pyw"))))
    loader.exec_module(module_from_spec(spec_from_loader("one_file", loader)))

from PIL import Image
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QMenu, QScrollArea, QSlider

from descreen import app as gui
from made_up import picture, printed

SIZES = {"minimum": (900, 420), "standard": (1280, 860), "large": (1900, 1040)}


def check(window, name):
    """Every pair of visible controls stays apart, and no control or text is cut off sideways."""
    area = window.findChild(QScrollArea)
    parts = [w for kind in (QAbstractButton, QSlider) for w in window.findChildren(kind) if w.isVisible()]
    places = [(w, QRect(w.mapTo(window, QPoint()), w.size())) for w in parts]
    for n, (a, first) in enumerate(places):
        for b, second in places[n + 1:]:
            assert not first.intersects(second), f"{name}: {a} overlaps {b}"
        if isinstance(a, QAbstractButton) and a.text():
            needed = a.sizeHint().width()       # with the border that shows the keyboard focus
            assert a.width() >= needed, f"{name}: {a.text()} is cut off"
        assert a.accessibleName() or getattr(a, "text", str)(), f"{name}: {a} has no name"
    for w in parts + [t for t in area.findChildren(QLabel) if t.isVisible()]:
        if area.isAncestorOf(w):
            assert w.mapTo(area, QPoint(w.width(), 0)).x() <= area.width(), f"{name}: {w} leaves the panel"


def check_focus(window):
    """The border that shows the keyboard focus takes no room from the text."""
    for button in window.findChildren(QAbstractButton):
        if button.isVisible() and button.isEnabled():
            before = button.sizeHint()
            button.setFocus()
            assert button.sizeHint() == before, f"{button.text()} changes with the focus"


def main(folder: Path):
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    folder.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp()) / "Scans with a rather long folder name, 2024-05-12 (second box)"
    work.mkdir()
    scan = Image.fromarray(printed(picture(900, 1100)))
    first = work / "A scan with a very long name that would never fit on one line of the panel 0001.png"
    scan.save(first)
    for n in range(2, 7):
        scan.crop((0, 0, 450, 550)).save(work / f"scan {n}.png")     # small, so that the list is soon done
    Image.new("RGB", (500, 500), "white").save(work / "blank.png")
    (work / "damaged.jpg").write_bytes(b"no picture")
    window = gui.Window()
    window.show_notice = window.show_error = lambda text: print("message:", text)
    window.show()

    def shoot(state):
        for size, (w, h) in SIZES.items():
            window.resize(w, h)
            for _ in range(3):
                app.processEvents()
            check(window, f"{state}, {size}")
            window.grab().save(str(folder / f"{state}-{size}.png"))

    def wait(done=lambda: window.job is None):
        end = time.time() + 60
        while not done():
            assert time.time() < end
            app.processEvents()
            time.sleep(.002)

    shoot("1-empty")
    check_focus(window)
    window.take([first])
    app.processEvents()
    window.grab().save(str(folder / "2-reading.png"))
    wait()
    shoot("3-opened")
    window.run_button.click()
    wait(lambda: window.bar.value() > 0 or window.job is None)
    window.grab().save(str(folder / "4-cleaning.png"))
    wait()
    window.save_buttons["filter"].click()
    shoot("5-cleaned-and-saved")
    window.take([work])
    window.run_button.click()
    wait(lambda: window.table.topLevelItem(2).text(1).endswith("…"))
    window.grab().save(str(folder / "6-list-running.png"))
    assert window.status.height() <= 60, "empty space around the progress text"
    QTest.keyClick(window, Qt.Key_Escape)
    if window.job:                              # without a screen the window is never active for shortcuts
        window.findChild(QShortcut).activated.emit()
    assert window.job is None
    window.grab().save(str(folder / "7-list-stopped.png"))
    window.run_button.click()
    wait()
    shoot("8-list-done")
    window.save_all_button.click()
    shoot("8b-list-saved")
    window.show_menu(window.table.visualItemRect(window.table.topLevelItem(3)).center())
    app.processEvents()
    menu = window.findChildren(QMenu)[-1]
    menu.grab().save(str(folder / "8c-list-menu.png"))
    menu.close()
    window.picked = work
    window.place.choose("picked")
    window.show_state()
    shoot("9-picked-folder")
    # keyboard only: Tab reaches every control that can be used
    window.take([first])
    wait()
    seen, start = [], window.open_button
    start.setFocus()
    widget = start
    while True:
        widget = widget.nextInFocusChain()
        if widget is start:
            break
        if widget.isVisible() and widget.isEnabled() and widget.focusPolicy() & Qt.TabFocus:
            seen.append(widget)
    usable = [w for kind in (QAbstractButton, QSlider) for w in window.findChildren(kind) if w.isVisible() and w.isEnabled()]
    for w in [w for w in seen if isinstance(w, QAbstractButton) and w.group()]:
        seen += w.group().buttons()             # Tab enters a row of choices, the arrow keys go on
    assert set(usable) - {start} <= set(seen), "some controls cannot be reached with Tab"
    window.run_button.click()
    wait()
    split = window.view.split
    QTest.keyClick(window.view, Qt.Key_Right)
    assert window.view.split > split
    QTest.keyClick(window.view, Qt.Key_1)
    assert window.view.zoom == 1
    window.view.setFocus()
    window.grab().save(str(folder / "10-keyboard-100-percent.png"))
    window.close()
    print("all checks passed, pictures in", folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

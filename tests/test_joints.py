"""Rows of pixels that the scanner lost at the joints of its sensors."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from descreen import engine, joints, patterns
from made_up import printed

SPACING = 300


def page(h=1500, w=1100):
    y, x = np.mgrid[:h, :w] / 1000
    tone = np.stack([.4 + .2 * x, .55 - .15 * y, .5 + .1 * np.sin(4 * x + 3 * y)], -1).astype(np.float32)
    tone[400:480, 300:310] = tone[400:480, 360:370] = tone[435:445, 300:370] = .05
    noise = np.random.default_rng(1).normal(0, 3, (h, w, 3))
    return np.clip(printed(tone, 3.6) + noise, 0, 255).astype(np.uint8)


def damaged(whole, tilt):
    """One row is lost every SPACING rows, along lines with this tilt."""
    h, w = whole.shape[:2]
    line = np.arange(100, h, SPACING)[:, None] - tilt * (np.arange(w) - w / 2)
    kept = np.arange(h - len(line))[:, None]
    source = kept + sum((kept >= np.rint(at) - k) for k, at in enumerate(line))
    return whole[np.clip(source, 0, h - 1), np.arange(w)], line


@pytest.fixture(scope="module")
def whole():
    return page()


@pytest.mark.parametrize("tilt, sideways", [(0, False), (.012, False), (-.008, True)])
def test_lost_rows_are_found_and_put_back(whole, tilt, sideways):
    scan, line = damaged(whole, tilt)
    turn = (lambda a: a.transpose(1, 0, 2)) if sideways else (lambda a: a)
    scan = turn(scan).copy()
    found = joints.find(scan, patterns.detect(scan))
    assert found and found.sideways == sideways and len(found.rows) == len(line)
    mended = turn(joints.mend(scan, found))
    assert mended.shape == whole.shape
    wrong = np.abs(mended.astype(int) - whole).max(2) > 0
    assert wrong.mean() < 2.5 * len(line) / len(whole)          # every other pixel is back in its place, unchanged
    before = np.abs(turn(scan)[1100:1400].astype(int) - whole[1100:1400]).mean()
    assert np.abs(mended.astype(int) - whole)[1100:1400].mean() < .1 * before


def test_a_scan_without_lost_rows_keeps_every_pixel(whole):
    pattern = patterns.detect(whole)
    assert joints.find(whole, pattern) is None
    assert engine.process(whole, pattern).shape == whole.shape


def test_faint_dots_are_enough(whole):
    """The dots hardly show above the noise, but the joints are still found, and none where there are none."""
    scan, line = damaged(whole, 0)
    noise = np.random.default_rng(2)
    scan, same = (np.clip(64 + a * .5 + noise.normal(0, 160, a.shape), 0, 255).astype(np.uint8) for a in (scan, whole))
    found = joints.find(scan, patterns.detect(scan))
    assert found and not found.sideways
    assert np.abs(np.array(found.rows) - (line[:, 0] - np.arange(len(line)))).max() < 3     # each lost row moves the next joint up
    assert joints.find(same, patterns.detect(same)) is None


def test_the_graphics_card_puts_back_the_same_rows(whole, monkeypatch):
    torch = pytest.importorskip("torch")
    from descreen import card
    scan, _ = damaged(whole, .012)
    found = joints.find(scan, patterns.detect(scan))
    monkeypatch.setattr(card, "device", lambda: None)
    wanted = joints.mend(scan, found)
    monkeypatch.setattr(card, "device", lambda: torch.device("cpu"))
    got = joints.mend(scan, found)
    assert card.used and np.abs(got.astype(int) - wanted).max() <= 1


def test_the_whole_way(whole):
    scan, line = damaged(whole, .012)
    steps = []
    result = engine.process(scan, patterns.detect(scan), progress=steps.append)
    assert result.shape == whole.shape and steps[-1] == pytest.approx(1) and steps == sorted(steps)


def test_a_larger_result_is_shown_at_its_own_size(whole):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from descreen import app, files
    QApplication.instance() or QApplication([])
    scan, _ = damaged(whole, 0)
    view = app.CompareView()
    view.resize(700, 500)
    view.show_scan(app.to_qimage(files.Scan(scan, "RGB")))
    view.set_result("filter", app.to_qimage(files.Scan(whole, "RGB")))
    view.zoom, view.split = 1.0, 0.0
    shown = view.grab().toImage().convertToFormat(app.QImage.Format_RGB888)
    seen = np.frombuffer(shown.constBits(), np.uint8).reshape(shown.height(), -1)[:, :3 * shown.width()].reshape(shown.height(), -1, 3)
    # Every pixel on screen is one pixel of the result.
    part = seen[80:200, 300:500]
    assert any((whole[y:y + 120, x:x + 200] == part).all()
               for y in range(500, 700) for x in range(400, 600) if (whole[y, x] == part[0, 0]).all())
    assert app.restored(scan, whole) == f", {len(whole) - len(scan)} lost rows put back"

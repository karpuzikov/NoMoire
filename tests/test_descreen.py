import json
import os
import re
import time
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from descreen import cli, engine, files, patterns
from made_up import picture, printed


@pytest.fixture(scope="module")
def scan():
    return printed(picture())


@pytest.fixture(scope="module")
def cleaned(scan):
    return engine.process(scan, patterns.detect(scan))


def ripple(image, area=np.s_[380:560, 60:640]):
    a = image.astype(np.float32)
    return (a - gaussian_filter(a, (6, 6, 0)))[area].std()


def waves(*parts, size=(900, 1100), noise=2.0):
    """A plain page with waves given as (fx, fy, amplitude)."""
    y, x = np.mgrid[:size[0], :size[1]]
    page = 150 + sum(a * np.cos(2 * np.pi * (fx * x + fy * y)) for fx, fy, a in parts)
    page = page + np.random.default_rng(5).normal(0, noise, size)
    return np.clip(page, 0, 255).astype(np.uint8)[..., None].repeat(3, 2)


def grid(frequency, angle, amplitude):
    a = np.radians(angle)
    c, s = frequency * np.cos(a), frequency * np.sin(a)
    return (c, s, amplitude), (-s, c, amplitude)


def random_dots():
    noise = np.random.default_rng(2).normal(0, 1, (900, 1100))
    blue = gaussian_filter(noise, 0.7) - gaussian_filter(noise, 1.5)
    return np.where(blue > 0, 220, 60).astype(np.uint8)[..., None].repeat(3, 2)


EXAMPLES = {
    patterns.SINGLE: lambda: waves(*grid(0.25, 45, 20)),
    patterns.ROSETTE: lambda: printed(picture(), period=3.6),
    patterns.UNDERSAMPLED: lambda: printed(picture(), period=2.4, blur=0.3),
    patterns.SOFTENED: lambda: waves(*grid(0.41, 45, 5), *grid(0.41, 75, 3)),
    patterns.LINES: lambda: waves((0, 0.139, 5)),
    patterns.COARSE: lambda: waves(*grid(0.055, 20, 8)),
    patterns.STOCHASTIC: random_dots,
}
MESH = [(0.2, 0.03, 9), (0.05, 0.27, 7), (-0.12, 0.21, 8)]   # three directions, no quarter turn


@pytest.mark.parametrize("kind", EXAMPLES)
def test_each_type_is_recognised_and_removed(kind):
    image = EXAMPLES[kind]()
    pattern = patterns.detect(image)
    assert pattern.kind == kind, pattern.describe()
    out = engine.process(image, pattern)
    area = np.s_[180:420, 180:480]
    slow = 14 if kind == patterns.COARSE else 6

    def left(a):
        a = a.astype(np.float32)
        return (a - gaussian_filter(a, (slow, slow, 0)))[area].std()

    assert left(out) < 0.5 * left(image)


def test_every_algorithm_is_covered_by_an_example():
    assert set(engine.ALGORITHMS) == set(EXAMPLES)
    assert not set(engine.ALGORITHMS) & set(patterns.UNTOUCHED)


def test_overlapping_inks_are_not_taken_for_the_dots():
    """Frequencies, angles, strengths and shares as measured on real scans."""
    def first(*rows):
        return patterns._dots_first([(patterns.Grid(*row), None) for row in rows])[0][0].frequency
    assert first((.1303, 6.9, 3.5, .40), (.2587, 59.7, 1.8, .19), (.2583, 29.7, 1.8, .18)) == .2587
    assert first((.0933, 17.7, 1.7, .27), (.1859, 12.5, .5, .33), (.1862, 72.5, .5, .30)) == .1859
    # real dots with their overtones stay first, with several inks and with one
    assert first(*[(.125, a, 5, .8) for a in (15, 45, 75)], *[(.25, a, 1.5, .6) for a in (15, 45, 75)]) == .125
    assert first((.125, 45, 5, .8), (.25, 45, 1.5, .6), (.177, 0, 2, .6)) == .125


def test_very_high_resolution_dots_are_found():
    image = waves(*grid(0.039, 45, 20), *grid(0.039, 75, 12), size=(2600, 2600))
    pattern = patterns.detect(image, 4800)
    assert pattern.kind == patterns.ROSETTE and pattern.scale > 1
    assert abs(pattern.main.frequency - 0.039) < 0.001
    out = engine.process(image, pattern)
    assert out.astype(np.float32).std() < 0.15 * image.astype(np.float32).std()


def test_scanner_seam_leaves_no_line():
    """Dots that jump sideways at a joint between strips of the scan."""
    y, x = np.mgrid[:1100, :2400]
    x = x + 2.0 * (x // 300)
    page = 128 + sum(a * np.cos(2 * np.pi * (fx * x + fy * y)) for fx, fy, a in (*grid(0.24, 15, 22), *grid(0.24, 45, 15)))
    image = np.clip(page, 0, 255).astype(np.uint8)[..., None].repeat(3, 2)
    chosen = engine.plan(image, patterns.detect(image))
    assert chosen.seams
    even = waves(*grid(0.24, 15, 22), *grid(0.24, 45, 15), size=(1100, 2400))
    assert not engine.plan(even, patterns.detect(even)).seams

    def line(filter_):
        out = engine.apply_filter(image, filter_).astype(np.float32)
        return out[200:700, 1185:1216, 0].std()

    with_band = line(chosen)
    chosen.seams = []
    assert with_band < 0.7 * line(chosen)


def test_repeating_artwork_is_not_taken_for_dots():
    """Rows of round marks below a halftone: no ripples on the paper beside them."""
    image = waves(*grid(0.2, 15, 22), *grid(0.2, 45, 15), size=(2000, 2000))
    y, x = np.mgrid[:2000, :2000]
    image[1300:] = 225
    beside = np.hypot(x % 48 - 24, (y - 1400) % 143 - 71)
    rows = (y >= 1400) & (y < 1400 + 3 * 143)
    image[rows & (beside < 16)] = (20, 150, 215)
    out = engine.apply_filter(image, engine.plan(image, patterns.detect(image))).astype(int)
    paper = (y > 1400) & (y < 1950) & ~(rows & (beside < 32))
    assert np.abs(out[paper] - 225).max() <= 2


def test_blocks_leave_no_seams():
    rng = np.random.default_rng(4)
    image = rng.integers(60, 200, (2000, 2000, 1)).astype(np.uint16) * 257
    chosen = engine.Filter(0.27, [engine.Notch(0.15, 0.02), engine.Notch(0.03, -0.14)])
    out = engine.apply_filter(image, chosen).astype(float)
    f = np.fft.fftfreq(2000)
    whole = np.fft.irfft2(np.fft.rfft2(image[..., 0].astype(float)) * chosen.response(
        f[:, None], np.fft.rfftfreq(2000)[None, :]), s=(2000, 2000))
    assert np.abs(out[..., 0] - whole)[300:-300, 300:-300].max() / 257 < 0.1


def test_keeps_detail_coarser_than_the_dots():
    chosen = engine.plan(EXAMPLES[patterns.UNDERSAMPLED](), patterns.detect(EXAMPLES[patterns.UNDERSAMPLED]()))
    f = np.linspace(0.02, 0.24, 40)
    kept = [chosen.response(np.array([[q * np.sin(t)]]), np.array([[q * np.cos(t)]]))[0, 0] for q in f for t in (0.4, 1.1, 2.0)]
    assert np.median(kept) > 0.9


def test_unknown_pattern_is_left_alone_and_reported(tmp_path, capsys):
    source = tmp_path / "mesh.png"
    image = waves(*MESH)
    Image.fromarray(image).save(source)
    assert patterns.detect(image).kind == patterns.UNKNOWN
    assert cli.main([str(source)]) == 0
    assert "UNKNOWN PATTERN" in capsys.readouterr().out
    assert not files.default_output(source).exists()
    with zipfile.ZipFile(tmp_path / "mesh_moire-report.zip") as pack:
        facts = json.loads(pack.read("report.json"))
        assert facts["type"] == "unknown" and len(facts["grids"]) == 3
        assert Image.open(pack.open("crop1.png")).size == (512, 512)


def test_no_ripples_around_lettering():
    """A black bar on a dotted page must not send echoes into the plain margin beside it."""
    for kind in (patterns.ROSETTE, patterns.UNDERSAMPLED, patterns.SOFTENED):
        chosen = engine.plan(EXAMPLES[kind](), patterns.detect(EXAMPLES[kind]()))
        page = np.full((300, 300, 1), 200 * 257, np.uint16)
        page[100:200, 140:160] = 10 * 257
        out = engine.apply_filter(page, chosen)
        away = np.abs(out / 257 - page / 257)
        away[92:208, 132:168] = 0
        assert away.max() < 0.02 * 190, kind


def test_removes_dots(scan, cleaned):
    assert ripple(cleaned) < 0.15 * ripple(scan)


def test_cleans_whole_picture_including_edges(scan, cleaned):
    for area in (np.s_[:20], np.s_[-20:], np.s_[:, :20], np.s_[:, -20:]):
        assert ripple(cleaned, area) < 0.4 * ripple(scan, area)


def test_keeps_line_art_and_colour(scan, cleaned):
    bar, gap = cleaned[255:280, 203:207].mean(), cleaned[255:280, 225:245].mean()
    was = scan[255:280, 225:245].mean() - scan[255:280, 203:207].mean()
    assert gap - bar > 0.85 * was
    assert np.abs(cleaned.mean((0, 1)) - scan.mean((0, 1))).max() < 1


def test_scan_without_moire_is_skipped(tmp_path):
    rng = np.random.default_rng(1)
    clean = np.clip(picture() * 255 + rng.normal(0, 3, (600, 700, 3)), 0, 255).astype(np.uint8)
    pattern = patterns.detect(clean)
    assert pattern.kind == patterns.NONE
    assert engine.process(clean, pattern, engine.Settings(2, 2)) is clean
    source = tmp_path / "photo.jpg"
    Image.fromarray(clean).save(source, quality=80)
    assert cli.main([str(source)]) == 0
    assert not files.default_output(source).exists()


def test_descreen_is_the_same_for_every_pixel_and_content(scan):
    """A mark gets exactly the same treatment on dots, on a letter and on plain paper."""
    page = (scan * 0.6 + 40).astype(np.uint16) * 257
    page[380:560, 100:300] = 30 * 257
    page[380:560, 400:600] = 210 * 257
    response = engine.plan(scan, patterns.detect(scan))
    check_same_effect(page, response, 0.1)      # calculated ink mixtures move by a trace beside a mark
    response.mixtures = None
    check_same_effect(page, response, 0.02)


def check_same_effect(page, response, most):
    plain = engine.apply_filter(page, response)
    effects = []
    for y, x in ((100, 150), (290, 205), (470, 200), (470, 500), (200, 550)):
        marked = page.copy()
        marked[y:y + 3, x:x + 3] += 20 * 257
        effect = (engine.apply_filter(marked, response).astype(float) - plain) / 257
        effects.append(effect[y - 25:y + 28, x - 25:x + 28])
    assert np.abs(effects[0]).max() > 5
    for effect in effects[1:]:
        assert np.abs(effect - effects[0]).max() < most


def test_solid_letters_stay_nearly_free_of_dots(scan):
    inked = scan.copy()
    for x in range(100, 600, 25):
        inked[380:560, x:x + 5] = 10
    out = engine.process(inked, patterns.detect(inked)).astype(np.float32)
    along = [np.abs(np.diff(out[385:555, x + 1:x + 4], axis=0)).mean() for x in range(100, 600, 25)]
    assert np.mean(along) < 2


def test_clears_dots_in_small_spaces_inside_letters(scan):
    inked = scan.copy()
    for x in range(100, 600, 13):
        inked[380:560, x:x + 4] = 10
    pattern = patterns.detect(inked)

    def dots(image):
        """Change from pixel to pixel along the strokes, where only dots vary."""
        gaps = [image[385:555, x + 6:x + 11].astype(np.float32) for x in range(100, 587, 13)]
        return np.mean([np.abs(np.diff(g, axis=0)).mean() for g in gaps])

    after = dots(engine.process(inked, pattern))
    assert after < 0.05 * dots(inked)


def test_barcode_makes_no_streaks():
    page = np.full((900, 1100, 3), 235, np.uint8)
    rng = np.random.default_rng(3)
    page[300:600, 300:700] = np.where(np.repeat(rng.random(100) < 0.5, 4), 25, 235)[None, :, None]
    out = engine.process(page, patterns.detect(page))
    assert np.abs(out.astype(int) - page).max() < 12


def test_finds_a_small_photo_on_a_large_page(scan):
    page = np.full((3000, 3000, 3), 235, np.uint8)
    page[1200:1800, 1100:1800] = scan
    out = engine.process(page, patterns.detect(page))[1200:1800, 1100:1800]
    assert ripple(out) < 0.35 * ripple(scan)


def test_every_part_gets_identical_processing(scan):
    """Moving the picture content moves the result with it, and nothing else changes."""
    pattern = patterns.detect(scan)
    large = np.tile(scan, (2, 2, 1))
    chosen = engine.plan(large, pattern)
    whole = engine.apply_filter(large, chosen).astype(int)
    moved = engine.apply_filter(np.roll(large, (37, 91), (0, 1)), chosen).astype(int)
    back = np.roll(moved, (-37, -91), (0, 1))
    middle = np.s_[400:700, 400:800]
    assert np.abs(whole[middle] - back[middle]).max() <= 1


@pytest.mark.parametrize("shape", [(1, 1, 3), (40, 900, 1), (130, 131, 3)])
def test_small_and_odd_sizes(shape):
    image = np.random.default_rng(0).integers(0, 255, shape, np.uint8)
    settings = engine.Settings(2, 0.5)
    assert engine.process(image, patterns.detect(image), settings, force=True).shape == shape


def test_16_bit_grey(scan):
    grey = scan[..., :1].astype(np.uint16) * 257
    out = engine.process(grey, patterns.detect(grey))
    assert out.dtype == np.uint16 and ripple(out) < 0.2 * ripple(grey)


@pytest.mark.parametrize("name", ["скан.jpg", "scan.png", "scan.tif"])
def test_command_line_keeps_dpi_profile_and_original(tmp_path, scan, name):
    source = tmp_path / name
    Image.fromarray(scan).save(source, dpi=(400, 400), icc_profile=b"profile")
    original = source.read_bytes()
    assert cli.main([str(tmp_path)]) == 0
    assert source.read_bytes() == original
    out = files.load(files.default_output(source))
    assert out.pixels.shape == scan.shape
    assert out.dpi == pytest.approx(400, abs=0.1)
    assert out.info["icc_profile"] == b"profile"
    with pytest.raises(ValueError):
        files.save(source, out, source=source)


def test_one_file_program_runs_on_its_own(tmp_path, scan, monkeypatch):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).parent.parent
    program = tmp_path / "Program.pyw"
    subprocess.run([sys.executable, root / "build.py", program], check=True)
    monkeypatch.setenv("SCAN_MOIRE_REMOVAL_DATA", str(tmp_path / "data"))
    home = tmp_path / "data" / "dependencies"
    home.parent.mkdir()
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", home], check=True)
    (home / "installed.txt").write_text((root / "requirements.txt").read_text())
    (home / "torch.txt").write_text("cpu")
    folder = tmp_path / "scans"
    folder.mkdir()
    Image.fromarray(scan).save(folder / "scan.png")
    done = subprocess.run([sys.executable, program, folder], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (folder / "scan_clean_filter.png").exists() and "scan_clean_filter.png" in done.stdout
    assert len(list((tmp_path / "data" / "logs").glob("run-*.log"))) == 1
    assert not (tmp_path / ".venv").exists()


def test_the_published_file_is_the_current_version():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    import build
    published = list(build.HERE.glob("*.pyw"))
    assert [path.name for path in published] == [build.file_name()]
    assert published[0].read_text(encoding="utf-8") == build.build()


def test_each_run_has_its_own_log(tmp_path, monkeypatch):
    from descreen import places
    monkeypatch.setenv("SCAN_MOIRE_REMOVAL_DATA", str(tmp_path / "data"))
    logs = [places.Log("run") for _ in range(20)]
    for n, log in enumerate(logs):
        log.write(f"number {n}")
        log.close()
    assert len({log.path for log in logs}) == 20
    assert "number 3" in logs[3].path.read_text(encoding="utf-8") and "number 4" not in logs[3].path.read_text(encoding="utf-8")
    monkeypatch.setenv("SCAN_MOIRE_REMOVAL_DATA", str(logs[0].path))      # a file where the folder should be
    broken = places.Log("run")
    broken.write("still works")
    assert broken.problem and broken.path is None
    assert "F:" not in places.reason(PermissionError(13, "Permission denied", "F:\\scans\\a.jpg"))


def test_window_opens_cleans_and_batches(tmp_path, scan, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from descreen import app as gui
    app = QApplication.instance() or QApplication([])
    errors = []
    notices = []
    monkeypatch.setattr(gui.Window, "show_error", lambda self, m: errors.append(m))
    monkeypatch.setattr(gui.Window, "show_notice", lambda self, m: notices.append(m))
    source = tmp_path / "scan.png"
    Image.fromarray(scan).save(source)
    window = gui.Window()
    window.show()

    def wait(done):
        for _ in range(600):
            app.processEvents()
            time.sleep(0.05)
            if done():
                return
        raise AssertionError("timed out")

    idle = lambda: window.job is None
    assert window.method.value() == "filter"
    window.take([source])
    wait(idle)
    assert window.scan is not None and not window.results       # nothing runs before the button is pressed
    window.run_button.click()
    wait(idle)
    first = window.results["filter"]
    window.sliders["strength"].setValue(50)
    window.run_button.click()
    assert window.run_button.text() == "Stop"
    wait(idle)
    assert not np.array_equal(first, scan) and not np.array_equal(window.results["filter"], first)
    assert window.save_buttons["filter"].isEnabled() and not window.save_buttons["reverse"].isEnabled()
    Image.fromarray(np.full((400, 400, 3), 200, np.uint8)).save(tmp_path / "plain.png")

    monkeypatch.setattr(gui.QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path))
    window.folder_button.click()
    window.run_button.click()
    wait(idle)
    window.save_all_button.click()
    assert (tmp_path / "clean" / "scan_clean_filter.png").exists()
    assert not (tmp_path / "clean" / "plain_clean_filter.png").exists()
    Image.fromarray(waves(*MESH)).save(tmp_path / "mesh.png")
    window.take([tmp_path / "mesh.png"])
    wait(idle)
    assert notices and window.report_button.isVisibleTo(window)
    window.run_button.click()
    wait(idle)
    assert not window.results and not window.save_buttons["filter"].isEnabled()
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "r.zip"), ""))
    window.report_button.click()
    assert zipfile.is_zipfile(tmp_path / "r.zip")
    window.take([tmp_path / "missing.png"])
    wait(lambda: bool(errors))
    window.close()


def test_no_stripes_beside_lettering():
    """A straight repeat that no inks can make comes from letters and must not be cut."""
    sums = (np.array([[0.15, 0.0], [-0.15, 0.0], [0.0, 0.15]]), np.zeros((0, 2)))
    assert engine._not_lettering((0.1497, 0.0001), 1, sums)       # two inks mix here
    assert engine._not_lettering((0.107, 0.066), 1, sums)         # slanted, as dots are
    assert not engine._not_lettering((0.1014, 0.0), 1, sums)


def test_the_graphics_card_gives_the_same_picture(scan, monkeypatch):
    torch = pytest.importorskip("torch")
    from descreen import card
    monkeypatch.setattr(card, "device", lambda: None)
    pattern = patterns.detect(scan)
    wanted = engine.process(scan, pattern)
    assert not card.used
    monkeypatch.setattr(card, "device", lambda: torch.device("cpu"))      # the same steps, on what is there
    engine._kept.clear()
    steps = []
    got = engine.process(scan, pattern, progress=steps.append)
    assert card.used and steps[-1] == 1.0
    assert np.abs(got.astype(int) - wanted).max() <= 1
    assert (got != wanted).mean() < .001


def test_a_full_graphics_card_leaves_the_work_to_the_processor(scan, monkeypatch):
    torch = pytest.importorskip("torch")
    from descreen import card
    def full(*_):
        raise torch.cuda.OutOfMemoryError
    monkeypatch.setattr(card, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(card, "apply_filter", full)
    monkeypatch.setattr(card, "measure", full)
    assert engine.process(scan, patterns.detect(scan)).shape == scan.shape
    assert not card.used


def test_dropped_scans_and_folders_and_where_results_go(tmp_path, scan, monkeypatch):
    from PySide6.QtCore import QMimeData, QPointF, QSettings, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QApplication
    from descreen import app as gui
    app = QApplication.instance() or QApplication([])
    errors = []
    monkeypatch.setattr(gui.Window, "show_error", lambda self, m: errors.append(m))
    monkeypatch.setattr(gui.engine, "process", lambda pixels, *a, **k: 255 - pixels)
    small = scan[:260, :260]
    one, two = tmp_path / "one", tmp_path / "two"
    for folder in (one, two):
        folder.mkdir()
        Image.fromarray(small).save(folder / "a.png")
        Image.fromarray(small).save(folder / f"{folder.name}.png")
    (one / "notes.txt").write_text("no scan")
    picked = tmp_path / "picked"
    store = QSettings(str(tmp_path / "window.ini"), QSettings.IniFormat)
    window = gui.Window(store)
    window.show()

    def drop(*items):
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(str(item)) for item in items])
        window.dropEvent(QDropEvent(QPointF(9, 9), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier))
        for n in range(400):
            app.processEvents()
            time.sleep(.01)
            if n > 5 and window.job is None:
                return
        raise AssertionError("timed out")

    results = lambda: sorted(str(p.relative_to(tmp_path)).replace("\\", "/") for p in tmp_path.rglob("*_clean_filter.png"))
    assert not window.save_now.isChecked()
    drop(one, two)                              # without the check mark nothing runs yet
    assert len(window.batch) == 4 and not results()
    window.instant.setChecked(True)
    drop(one / "one.png")                       # one scan is cleaned, saving is a choice of its own
    assert not results() and "filter" in window.results
    asked = []
    monkeypatch.setattr(gui.Window, "ask_unsaved", lambda self, m: asked.append(m) or gui.QMessageBox.Discard)
    drop(one, two)                              # so are several, and they can still be saved
    assert not results() and len(window.unsaved) == 4 and window.save_all_button.isEnabled()
    session = window.session
    window.save_all_button.click()
    assert len(results()) == 4 and not window.unsaved and not session.exists() and not asked
    for path in tmp_path.rglob("*_clean_filter.png"):
        path.unlink()
    drop(one, two)
    drop(one / "one.png")                       # they are not lost without a question
    assert len(asked) == 1 and not results()
    window.save_now.setChecked(True)
    drop(one / "one.png")
    assert results() == ["one/clean/one_clean_filter.png"] and "filter" in window.results
    window.instant.setChecked(False)
    for save, there in ((False, False), (True, True)):       # the button saves only if told to
        window.save_now.setChecked(save)
        drop(two / "two.png")
        window.run_button.click()
        while window.job:
            app.processEvents()
        assert (two / "clean" / "two_clean_filter.png").exists() == there
        assert window.save_buttons["filter"].isEnabled()
    (two / "clean" / "two_clean_filter.png").unlink()
    window.instant.setChecked(True)
    window.place.buttons["same"].click()
    drop(one / "a.png", two / "two.png", one / "notes.txt", one / "a.png")
    assert results() == ["one/a_clean_filter.png", "one/clean/one_clean_filter.png", "two/two_clean_filter.png"]
    monkeypatch.setattr(gui.QFileDialog, "getExistingDirectory", lambda *a: str(picked))
    window.place.buttons["picked"].click()
    drop(one, two)                              # equal names do not replace each other
    assert [r for r in results() if r.startswith("picked")] == [
        "picked/one/a_clean_filter.png", "picked/one_clean_filter.png",
        "picked/two/a_clean_filter.png", "picked/two_clean_filter.png"]
    assert not errors
    drop(one / "notes.txt")
    assert len(errors) == 1
    window.picked = tmp_path / ("a_long_name_" * 8 + "x" * 90)       # long paths do not widen the panel
    window.say(f"Saved in {window.picked}", window.picked)
    window.show_state()
    app.processEvents()
    panel = window.findChild(gui.QScrollArea)
    assert panel.widget().minimumSizeHint().width() <= panel.width()
    shown = []                                  # a path is only ever shown behind the button that opens it
    monkeypatch.setattr(gui.places, "reveal", shown.append)
    for text in window.findChildren(gui.QLabel):
        if text.isVisible() and re.search(r"[\\/]", text.text()):
            assert isinstance(text.parent(), gui.PathText) and text.parent().button.isVisible(), text.text()
            text.parent().button.click()
    assert window.picked in shown
    window.picked = picked
    window.close()
    again = gui.Window(store)                   # the choices are remembered, Filter stays the default
    assert again.instant.isChecked() and again.place.value() == "picked" and again.picked == picked
    assert again.method.value() == "filter" and again.save_now.isChecked()
    again.close()


def test_the_list_opens_files_and_their_folder(tmp_path, scan, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMenu
    from descreen import app as gui
    app = QApplication.instance() or QApplication([])
    opened, shown, errors = [], [], []
    monkeypatch.setattr(gui.places, "open_file", opened.append)
    monkeypatch.setattr(gui.places, "reveal", shown.append)
    monkeypatch.setattr(gui.Window, "show_error", lambda self, m: errors.append(m))
    monkeypatch.setattr(gui.engine, "process", lambda pixels, *a, **k: 255 - pixels)
    monkeypatch.setattr(gui.engine, "method_used", lambda pattern, settings, force=False: settings.method)
    monkeypatch.setattr(gui.reverse, "device_name", lambda: "processor")
    for name in "ab":
        Image.fromarray(scan[:260, :260]).save(tmp_path / f"{name}.png")
    window = gui.Window()
    window.show()
    window.place.choose("same")
    window.method.choose("both")
    results = [tmp_path / "b_clean_filter.png", tmp_path / "b_clean_reverse.png"]

    def run():
        window.run_button.click()
        while window.job:
            app.processEvents()

    def double_click():
        opened.clear()
        at = window.table.visualItemRect(window.table.topLevelItem(1)).center()
        QTest.mouseClick(window.table.viewport(), Qt.LeftButton, pos=at)
        QTest.mouseDClick(window.table.viewport(), Qt.LeftButton, pos=at)
        return list(opened)

    def folder():
        window.table.customContextMenuRequested.emit(
            window.table.visualItemRect(window.table.topLevelItem(1)).center())
        menu = window.findChildren(QMenu)[-1]
        action, = menu.actions()
        assert action.text() == "Open Containing Folder"
        action.trigger()
        menu.close()
        return shown[-1]

    window.take([tmp_path])
    assert window.table.columnCount() == 3      # no column for opening
    app.processEvents()
    assert double_click() == [tmp_path / "b.png"] and folder() == tmp_path / "b.png"     # nothing made yet
    run()
    kept = double_click()                       # not saved yet: the results open, the folder is that of the scan
    assert [p.name for p in kept] == [p.name for p in results] and all(p.exists() for p in kept)
    assert folder() == tmp_path / "b.png"
    window.save_all_button.click()
    assert double_click() == results and folder() == results[0]
    opened.clear()
    QTest.keyClick(window.table, Qt.Key_Return)
    assert opened == results
    results[0].unlink()
    assert double_click() == results[1:] and len(errors) == 1
    window.save_now.setChecked(True)
    run()
    assert double_click() == results and folder() == results[0]
    window.close()


def test_folders_with_equal_names_stay_apart(tmp_path):
    paths = [tmp_path / a / "Scans" / "img001.jpg" for a in "xyx"]
    x, y, again = files.target_folders(paths, "picked", tmp_path)
    assert x == again == tmp_path / "Scans" and y == tmp_path / "Scans (2)"


def test_cuts_draw_no_lines_beside_slanted_letters():
    """A letter edge with the slant of a cut must not get lines beside it; a real pattern still goes."""
    y, x = np.mgrid[:900, :1200]
    u, v = 0.0732, 0.0273
    across = (u * x + v * y) / np.hypot(u, v)
    letters = np.where((np.abs(across - 600) < 9) & (abs(y - 450) < 250), 235.0, 22.0)
    noise = np.random.default_rng(1).normal(0, 1.5, letters.shape)
    wave = 4 * np.cos(2 * np.pi * (u * x + v * y))

    def page(a):
        return np.clip(a + noise + .5, 0, 255).astype(np.uint8)[..., None].repeat(3, 2)
    cut = [engine.Notch(u, v, 0.95)]
    kept, _ = engine._worth(page(letters), cut, 0.003, None)
    assert not kept or kept[0].depth <= 0.2
    kept, _ = engine._worth(page(letters + wave), cut, 0.003, None)
    assert kept and kept[0].depth >= 0.7
    half = page(letters + wave * (x > 700))        # a pattern in one half may not cost the other half lines
    free, _ = engine._worth(half, cut, 0.003, None)
    held, _ = engine._worth(half, cut, 0.003, 0.28)
    assert (held[0].depth if held else 0) < free[0].depth


def test_both_modes_share_the_first_steps(scan, monkeypatch):
    pattern = patterns.detect(scan)
    page, plans = scan.copy(), []
    plan = engine.plan
    monkeypatch.setattr(engine, "plan", lambda *a, **k: plans.append(1) or plan(*a, **k))
    usual = engine.process(page, pattern)
    chosen, same = engine.filtered(page, pattern, 1.0)
    assert same is usual and len(plans) == 1
    assert engine.filtered(page, pattern, 1.5)[1] is not usual and len(plans) == 2
    number = id(page)
    del page, usual, same
    assert number not in engine._kept          # nothing is kept longer than the scan


def test_faint_straight_lines_of_the_print_go_and_lettering_stays():
    """Plate raster: a faint upright wave that only the dots carry. Lettering gets no lines beside it."""
    from descreen import steady
    from descreen.patterns import Grid, Pattern
    h, w = 900, 1100
    y, x = np.mgrid[:h, :w]
    page = np.full((h, w), 190.0)
    dots = sum(a * np.cos(2 * np.pi * (fx * x + fy * y)) for fx, fy, a in grid(.28, 45, 20))
    line = 2.5 * np.cos(2 * np.pi * .1 * x + 1)
    letters = np.zeros((h, w), bool)
    letters[300:600, 300:700:40] = letters[300:600, 301:700:40] = letters[300:600, 302:700:40] = True
    page[letters] = 30
    result = np.clip(np.where(letters, page, page + line), 0, 255).astype(np.uint8)[..., None].repeat(3, 2)
    clean = np.where(letters, page, page).astype(np.uint8)[..., None].repeat(3, 2)
    scan = np.clip(page + dots * ~letters, 0, 255).astype(np.uint8)[..., None].repeat(3, 2)
    pattern = Pattern(patterns.SINGLE, [Grid(.28, 45, 20, 1), Grid(.1, 0, 2.5, .1)])
    out = steady.remove(result, scan, pattern, .28).astype(float)
    plain = np.s_[60:240, 60:1040]
    assert (out - clean)[plain].std() < 0.3 * (result.astype(float) - clean)[plain].std()
    beside = np.s_[300:600, 260:740]
    same = steady.remove(clean, scan, pattern, .28).astype(float)
    assert np.abs(same - clean)[beside].max() <= 1         # nothing to remove, so nothing is drawn


def test_line_removal_works_in_16_bit_and_at_the_edges():
    from descreen import steady
    from descreen.patterns import Grid, Pattern
    pattern = Pattern(patterns.SINGLE, [Grid(.28, 45, 20, 1), Grid(.1, 0, 2.5, .1)])
    page = waves(*grid(.28, 45, 20), size=(503, 611), noise=0)
    result = waves((.1, 0, 2.5), size=(503, 611), noise=0)
    small = steady.remove(result, page, pattern, .28)
    large = steady.remove(result.astype(np.uint16) * 257, page.astype(np.uint16) * 257, pattern, .28)
    assert small.shape == result.shape and large.dtype == np.uint16
    assert np.abs(large / 257 - small).max() <= 1

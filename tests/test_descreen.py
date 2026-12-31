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
    kept = [chosen.response(q * np.sin(t), q * np.cos(t)) for q in f for t in (0.4, 1.1, 2.0)]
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
    steps = []
    got = engine.process(scan, pattern, progress=steps.append)
    assert card.used and steps[-1] == 1.0
    assert np.abs(got.astype(int) - wanted).max() <= 1
    assert (got != wanted).mean() < .001


@pytest.fixture
def untrained(tmp_path, monkeypatch):
    """The AI modes with made-up small models, so that no test downloads anything."""
    torch = pytest.importorskip("torch")
    from descreen import ai

    class Net(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale, self.none = scale, torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            x = torch.nn.functional.avg_pool2d(x, 5, 1, 2, count_include_pad=False) * 0.8        # changes the colours
            return x.repeat_interleave(self.scale, 2).repeat_interleave(self.scale, 3)
    monkeypatch.setattr(ai, "load", lambda name, progress=None: Net(ai.MODELS[name].scale))
    monkeypatch.setattr(ai, "ready", lambda name: True)
    return ai


@pytest.mark.parametrize("name", ["bendel", "colords"])
def test_ai_modes_cover_the_whole_picture_without_seams(scan, untrained, monkeypatch, name):
    pattern, steps = patterns.detect(scan), []
    got = engine.process(scan, pattern, engine.Settings(method=name), progress=steps.append)
    assert got.shape == scan.shape and got.dtype == scan.dtype and steps[-1] == 1.0
    assert ripple(got) < ripple(scan) / 2
    assert np.abs(got.mean((0, 1)) - scan.mean((0, 1))).max() < 1            # the colours of the scan
    monkeypatch.setattr(untrained, "TILES", (128,))
    small = engine.process(scan, pattern, engine.Settings(method=name))
    assert np.abs(got.astype(int) - small).max() <= 1
    wide = scan.astype(np.uint16) * 257
    assert np.abs(untrained.process(wide, pattern, name) / 257 - small).max() < 2      # 8 bits are rounded twice
    assert untrained.process(scan[..., :1], pattern, name).shape == (*scan.shape[:2], 1)
    with pytest.raises(ValueError, match="CMYK"):
        untrained.process(np.zeros((300, 300, 4), np.uint8), pattern, name)


def test_coloured_letters_as_bright_as_their_background_stay(untrained, monkeypatch):
    """ColorDS makes them vanish, so the colour has to come from the filter."""
    tone = np.full((500, 600, 3), (0.9, 0.42, 0.5), np.float32)
    tone[200:300, 250:290] = (0.45, 0.67, 0.3)          # green on pink
    page = printed(tone)
    pattern, tiles = patterns.detect(page), untrained._tiles

    def blind(*arguments):
        made = tiles(*arguments)
        made[:] = made.mean((0, 1))
        return made
    monkeypatch.setattr(untrained, "_tiles", blind)
    got = engine.process(page, pattern, engine.Settings(method="colords")).astype(int)
    change = got[250, 230] - got[250, 270]
    assert change[0] > 60 and change[1] < -30


def test_ai_networks_have_the_shapes_of_the_models():
    torch = pytest.importorskip("torch")
    from descreen import ai
    with torch.inference_mode():
        for name, model in ai.MODELS.items():
            net = ai.NETWORKS[name](torch).eval()
            assert net(torch.rand(1, 3, 20, 27)).shape == (1, 3, 20 * model.scale, 27 * model.scale)


def test_only_the_expected_ai_model_is_kept(tmp_path, monkeypatch):
    import hashlib
    from dataclasses import replace
    from descreen import ai
    monkeypatch.setenv("SCAN_MOIRE_REMOVAL_DATA", str(tmp_path / "data"))
    source = tmp_path / "model"
    source.write_bytes(b"a model")
    model = replace(ai.MODELS["bendel"], url=source.as_uri())
    monkeypatch.setitem(ai.MODELS, "bendel", model)
    with pytest.raises(RuntimeError, match="not the expected"):
        ai.fetch("bendel")
    assert not ai.ready("bendel") and not list(ai.path_of("bendel").parent.iterdir())
    monkeypatch.setitem(ai.MODELS, "bendel", replace(model, sha256=hashlib.sha256(b"a model").hexdigest()))
    assert ai.fetch("bendel").read_bytes() == b"a model" and ai.ready("bendel")
    source.unlink()
    assert ai.fetch("bendel")               # not downloaded again
    monkeypatch.setitem(ai.MODELS, "colords", replace(ai.MODELS["colords"], url=source.as_uri()))
    with pytest.raises(RuntimeError, match="could not be downloaded"):
        ai.fetch("colords")


def test_ai_modes_are_optional_in_the_window(tmp_path, scan, untrained, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from descreen import app as gui
    app = QApplication.instance() or QApplication([])
    asked = []
    process = untrained.process
    monkeypatch.setattr(untrained, "process", lambda *a: asked.append(a[2]) or process(*a))
    source = tmp_path / "scan.png"
    Image.fromarray(scan).save(source)
    window = gui.Window()
    window.show()

    def run(press):
        press()
        end = time.time() + 60
        while window.job is not None:
            assert time.time() < end
            app.processEvents()
            time.sleep(.01)

    assert window.method.value() == "filter"
    run(lambda: window.take([source]))
    run(window.run_button.click)
    assert not asked and list(window.results) == ["filter"]
    assert not window.save_buttons["bendel"].isVisible() and not window.view.sides[0].buttons["bendel"].isVisible()
    for name in untrained.MODELS:
        window.models.buttons[name].click()
        assert window.method.value() == name and not window.reset_button.isEnabled()
        run(window.run_button.click)
        assert asked[-1] == name and window.save_buttons[name].isVisible()
        assert [side.value() for side in window.view.sides] == ["filter", name]
        window.save_buttons[name].click()
        assert (tmp_path / "clean" / f"scan_clean_ai_{name}.png").exists()
    window.method.buttons["filter"].click()
    assert window.method.value() == "filter" and window.reset_button.isEnabled()
    assert files.scans_in(tmp_path / "clean") == []
    window.close()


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

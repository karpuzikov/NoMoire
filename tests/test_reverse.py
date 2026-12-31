"""Reverse print. The test print is drawn here on its own, not with the formulas of the tool."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

pytest.importorskip("torch")
from descreen import cli, engine, files, grain, mixtures, patterns, reverse

SOLID = reverse.to_light(np.array([[.1, .6, .85], [.85, .15, .45], [.95, .85, .15], [.15, .15, .15]]))


def original(size=330):
    y, x = np.mgrid[:size, :size] / size
    amounts = np.stack([.2 + .5 * x, .6 - .4 * y, .3 + .3 * x * y, .1 + .15 * y], -1)
    amounts[120:180, 150:158] = (.1, .1, .1, .95)            # a thin stroke
    amounts[200:, 200:] = (.1, .15, .6, 0)
    return amounts


def light_of(amounts):
    light = np.ones(amounts.shape[:2] + (3,))
    for i in range(4):
        light *= 1 - amounts[..., i:i + 1] * (1 - SOLID[i])
    return light


def as_pixels(light):
    v = np.where(light < .0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - .055)
    return (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)


def print_and_scan(amounts, frequency=.25, angles=(15, 75, 0, 45)):
    n = 5
    h, w = amounts.shape[:2]
    y, x = (np.mgrid[:h * n, :w * n] + .5) / n
    big = np.empty((h * n, w * n, 4))
    for i, angle in enumerate(angles):
        a, f = np.radians(angle), frequency * (1.06 if i == 2 else 1)
        wave = np.cos(2 * np.pi * f * (x * np.cos(a) + y * np.sin(a))) + np.cos(2 * np.pi * f * (y * np.cos(a) - x * np.sin(a)))
        rank = np.searchsorted(np.sort(wave.ravel()[::97]), wave) / (wave.size / 97)
        big[..., i] = amounts[..., i].repeat(n, 0).repeat(n, 1) > 1 - rank
    light = light_of(big).reshape(h, n, w, n, 3).mean((1, 3))
    return as_pixels(gaussian_filter(light, (.6, .6, 0)))


@pytest.fixture(scope="module")
def scan():
    return print_and_scan(original())


@pytest.fixture(scope="module")
def pattern(scan):
    return patterns.detect(scan)


@pytest.fixture(scope="module")
def restored(scan, pattern):
    return engine.process(scan, pattern, engine.Settings(method="reverse"))


def fine(image, area):
    a = image[area].astype(float)
    return (a - gaussian_filter(a, (6, 6, 0))).std()


def test_is_closer_to_the_original_than_the_filter(scan, pattern, restored):
    truth, usual = as_pixels(light_of(original())).astype(float), engine.process(scan, pattern)

    def error(a):       # overall colour is held to the filter's, so only detail and leftovers count
        gap = a - truth
        return (gap - gaussian_filter(gap, (12, 12, 0)))[16:-16, 16:-16].std()
    assert error(restored) < .9 * error(usual)


def test_dots_are_gone_and_the_colours_stay(scan, pattern, restored):
    calm = np.s_[215:315, 215:315]
    assert fine(restored, calm) < .08 * fine(scan, calm)
    usual = engine.process(scan, pattern)
    assert np.abs(restored.mean((0, 1)) - usual.mean((0, 1))).max() < 1


def test_finds_the_inks(scan, pattern):
    _, found, _ = reverse.prepare(scan.astype(np.float32) / 255, pattern, 150)
    angles = {s.ink: round(np.degrees(np.arctan2(s.peaks[0][1], s.peaks[0][0]))) % 90 for s in found}
    assert angles == {reverse.C: 15, reverse.M: 75, reverse.Y: 0, reverse.K: 45}


def test_adds_no_pattern_of_its_own(scan):
    """In real scans ink on black is no darker than black, and some places hardly show their dots."""
    amounts = np.empty((330, 330, 4))
    amounts[:] = (.35, .3, .2, .3)
    amounts[:, :150] = (.6, .55, .3, .85)
    page = print_and_scan(amounts).astype(float)
    page = np.maximum(page, np.quantile(page[:, :140], .75, axis=(0, 1)))
    page[190:, 170:] = gaussian_filter(page, (4, 4, 0))[190:, 170:]
    page = (page + .5).astype(np.uint8)
    found = patterns.detect(page)
    usual, mine = engine.process(page, found), engine.process(page, found, engine.Settings(method="reverse"))
    for calm in (np.s_[20:310, 20:130], np.s_[210:310, 190:310]):
        assert fine(mine, calm) < max(.5, 1.1 * fine(usual, calm))


def test_mixed_ink_pattern_goes_in_narrow_dark_places():
    """Hair beside a face: too narrow for a frequency cut, so the pattern must be calculated."""
    amounts = np.empty((560, 560, 4))
    amounts[:] = (.1, .2, .2, .02)
    amounts[:, 200:260] = amounts[:, 400:460] = (.6, .65, .6, .7)
    page = print_and_scan(amounts, frequency=.28)
    chosen = engine.plan(page, patterns.detect(page))
    chosen.colour = None         # the cut for colour hides a part of the pattern
    after = engine.apply_filter(page, chosen)
    chosen.mixtures = None
    before = engine.apply_filter(page, chosen)
    middle = np.s_[30:530, 215:245]
    assert before[middle].std(0).mean() > 1.4 * after[middle].std(0).mean()


def test_three_inks_are_not_fitted_to_chance():
    """A small page tells little about mixtures of three inks; guessing them must not add a pattern."""
    x = np.abs((np.arange(560) % 140) - 70) / 70
    amounts = np.empty((560, 560, 4))
    amounts[:] = np.stack([.1 + .5 * x, .2 + .45 * x, .2 + .4 * x, .02 + .65 * x], -1)
    page = print_and_scan(amounts, frequency=.28)
    pattern = patterns.detect(page)
    chosen = engine.plan(page, pattern)
    after = engine.apply_filter(page, chosen)
    found = mixtures.find(pattern, engine._dot_frequency(pattern))
    for group in found.groups:
        group.mixtures = [mix for mix in group.mixtures if len(mix) == 2]
    found.groups = [group for group in found.groups if group.mixtures]
    chosen.mixtures = mixtures.measure(found, page)
    pairs = engine.apply_filter(page, chosen)
    inner = np.s_[40:520, 40:520]
    assert after[inner].std(0).mean() < 1.1 * pairs[inner].std(0).mean()


def test_grain_goes_but_letters_stay():
    rng = np.random.default_rng(5)
    clean = np.full((600, 600), .25, np.float32)
    clean[:, 300:] = .7
    for x in range(60, 260, 12):
        clean[250:290, x:x + 4] = .9
    noise = gaussian_filter(rng.normal(0, 1, clean.shape), 1)       # as large as the dots, like real grain
    noisy = clean + (noise - gaussian_filter(noise, 3)).astype(np.float32) * .08
    after = grain.remove(noisy, .28)
    calm = np.s_[60:200, 40:260]
    assert after[calm].std() < .5 * noisy[calm].std()
    strokes = np.s_[255:285, 60:252]
    assert abs(after[strokes] - clean[strokes]).mean() < 1.1 * abs(noisy[strokes] - clean[strokes]).mean()
    assert abs(after.mean() - noisy.mean()) < .001


def test_pieces_leave_no_seams(scan, pattern, restored):
    """The size of the pieces the work is cut into must not show, nor change how clean the picture gets."""
    other = reverse._process(scan, pattern, engine.Settings(), False, None, 240, 256).astype(int)
    gap = np.abs(other - restored)
    assert np.quantile(gap, .99) <= 4 and gap.mean() < 1


def test_grey_16_bit_and_very_fine_scans():
    y, x = np.mgrid[:300, :300]
    a = np.radians(45)
    for frequency in (.24, .085):
        wave = np.cos(2 * np.pi * frequency * (x * np.cos(a) + y * np.sin(a))) \
            + np.cos(2 * np.pi * frequency * (y * np.cos(a) - x * np.sin(a)))
        image = (np.clip(130 + 45 * wave, 0, 255) * 257).astype(np.uint16)[..., None]
        out = engine.process(image, patterns.detect(image), engine.Settings(method="reverse"))
        assert out.dtype == np.uint16 and out.shape == image.shape
        assert out.astype(float).std() < .15 * image.astype(float).std()


def test_scan_without_dots_is_untouched_and_lines_get_the_filter():
    plain = np.random.default_rng(1).normal(180, 2, (300, 300, 3)).astype(np.uint8)
    wanted = engine.Settings(method="reverse")
    assert engine.process(plain, patterns.detect(plain), wanted) is plain
    y = np.arange(600)[:, None, None]
    lines = np.clip(150 + 6 * np.cos(2 * np.pi * .139 * y) + np.random.default_rng(2).normal(0, 2, (600, 600, 3)), 0, 255).astype(np.uint8)
    found = patterns.detect(lines)
    assert found.kind == patterns.LINES
    assert np.array_equal(engine.process(lines, found, wanted), engine.process(lines, found))


def test_can_be_cancelled(scan, pattern):
    def stop(done):
        if done > .2:
            raise engine.Cancelled
    with pytest.raises(engine.Cancelled):
        engine.process(scan, pattern, engine.Settings(method="reverse"), progress=stop)


def test_command_line_and_window(tmp_path, scan, monkeypatch):
    import time
    from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from descreen import app as gui
    small = scan[:260, :260]
    source = tmp_path / "scan.png"
    Image.fromarray(small).save(source)
    quick = lambda *a, **k: 255 - a[0]
    monkeypatch.setattr(reverse, "process", quick)
    assert cli.main([str(source), "--reverse"]) == 0
    assert np.array_equal(files.load(files.default_output(source, method="reverse")).pixels, 255 - small)
    app = QApplication.instance() or QApplication([])
    window = gui.Window()
    window.show()

    def finish():
        for _ in range(400):
            app.processEvents()
            time.sleep(.02)
            if window.job is None:
                return
        raise AssertionError("timed out")

    window.take([source])
    finish()
    window.method.choose("both")        # to compare them
    window.run_button.click()
    finish()
    assert np.array_equal(window.results["reverse"], 255 - small)
    assert not np.array_equal(window.results["filter"], small)
    assert [side.value() for side in window.view.sides] == ["filter", "reverse"]
    window.view.sides[0].buttons["original"].click()
    for x in (300, 90):                 # the line goes where you click
        QTest.mouseClick(window.view, Qt.LeftButton, pos=QPoint(x, 200))
        assert round(window.view.split * window.view.width()) == x
    old = window.view.centre
    window.view.zoom = 8.0
    QTest.mousePress(window.view, Qt.RightButton, pos=QPoint(300, 200))
    QTest.mouseMove(window.view, QPoint(250, 180))
    QTest.mouseRelease(window.view, Qt.RightButton, pos=QPoint(250, 180))
    assert window.view.centre.x() > old.x() and round(window.view.split * window.view.width()) == 90

    dropped = QMimeData()               # a dropped folder is selected, then cleaned with the chosen methods
    dropped.setUrls([QUrl.fromLocalFile(str(tmp_path))])
    window.dropEvent(QDropEvent(QPointF(9, 9), Qt.CopyAction, dropped, Qt.LeftButton, Qt.NoModifier))
    app.processEvents()
    window.save_now.setChecked(True)
    window.run_button.click()
    finish()
    assert (tmp_path / "clean" / "scan_clean_filter.png").exists()
    assert files.scans_in(tmp_path) == [source]         # results are not taken for new scans
    assert np.array_equal(files.load(tmp_path / "clean" / "scan_clean_reverse.png").pixels, 255 - small)
    window.close()


def test_short_formulas_have_the_right_slopes():
    """Against the plain formulas, whose slopes PyTorch finds itself."""
    import torch
    torch.manual_seed(0)
    fast, F = reverse._formulas(torch), torch.nn.functional
    double = lambda *shape: torch.rand(*shape, dtype=torch.float64).mul_(.9).add_(.05).requires_grad_()
    x, grid, absorb, paper = double(2, 3, 12, 14), double(2, 1, 12, 14), double(4, 3), double(1, 3, 1, 1)
    inks = [double(2, 1, 12, 14) for _ in range(4)]

    def rough(x):
        return (((x[..., 2:, :] - 2 * x[..., 1:-1, :] + x[..., :-2, :]) ** 2).mean()
                + ((x[..., :, 2:] - 2 * x[..., :, 1:-1] + x[..., :, :-2]) ** 2).mean()
                + 2 * ((x[..., 1:, 1:] - x[..., 1:, :-1] - x[..., :-1, 1:] + x[..., :-1, :-1]) ** 2).mean())

    def light(*inks):
        out = paper
        for a, share in zip(inks, absorb):
            out = out * (1 - a * share.view(1, 3, 1, 1))
        return F.avg_pool2d(out, 2)
    pairs = [(fast.dots(inks[0], grid, .1), torch.sigmoid(torch.log(torch.expm1(inks[0] / .1))
                                                          - torch.log(-torch.expm1((inks[0] - 1) / .1)) - grid / .1), inks[:1]),
             (fast.light(paper, absorb, 2, *inks), light(*inks), inks),
             (fast.finer(x), F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), [x]),
             (fast.encode(x / 40), torch.where(x / 40 < .0031308, x / 40 * 12.92, 1.055 * (x / 40) ** (1 / 2.4) - .055), [x]),
             (fast.decode(x / 4), torch.where(x / 4 < .04045, x / 4 / 12.92, ((x / 4 + .055) / 1.055) ** 2.4), [x]),
             (fast.roughness(x), rough(x), [x])]
    for mine, plain, of in pairs:
        weight = torch.rand_like(plain)
        assert torch.allclose(mine, plain, atol=1e-7)
        for a, b in zip(torch.autograd.grad((mine * weight).sum(), of), torch.autograd.grad((plain * weight).sum(), of)):
            assert torch.allclose(a, b, atol=1e-6)


def test_a_piece_solved_in_halves_looks_the_same(scan, pattern, restored, monkeypatch):
    """That is what happens while other programs fill the graphics card."""
    monkeypatch.setattr(reverse, "_roomy", lambda torch, part: part.shape[2] * part.shape[3] < 300 ** 2)
    halves = engine.process(scan.copy(), pattern, engine.Settings(method="reverse"))
    assert np.abs(halves.astype(int) - restored).max() <= 4


def test_the_cards_own_program_is_the_same_formula(tmp_path, monkeypatch):
    """PROGRAM is compiled for the processor here, and compared with the long way."""
    import ctypes
    import shutil
    import subprocess

    import torch
    if not shutil.which("g++"):
        pytest.skip("needs g++")
    loops = "\n".join(f"""extern "C" void run_{name}(int w, int h, {kinds}) {{
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {{ blockIdx = {{x, y}}; {name}({names}); }} }}"""
                      for name, kinds, names in (
        ("draw", "float* a, float* b, float* c, int* d, float* e, float* f, int g, int i, int j, double s", "a, b, c, d, e, f, g, i, j, s"),
        ("leave", "float* a, float* b, float* c, int* d, float* e, float* f, float* k, float* l, int g, int i, int j, double s",
         "a, b, c, d, e, f, k, l, g, i, j, s")))
    (tmp_path / "program.cpp").write_text("""#include <cmath>
        #define __device__
        #define __forceinline__ inline
        #define __global__
        struct Place { int x, y; };
        static Place blockIdx, threadIdx = {0, 0}, blockDim = {1, 1};
        """ + reverse.PROGRAM + loops)
    subprocess.run(["g++", "-O1", "-shared", "-fPIC", tmp_path / "program.cpp", "-o", tmp_path / "program.so"], check=True)
    library = ctypes.CDLL(str(tmp_path / "program.so"))

    def run(kernel, w, h, *arguments):
        kernel(w, h, *(ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor)
                       else ctypes.c_double(a) if isinstance(a, float) else a for a in arguments))
    printed = reverse._printed(torch, run, library.run_draw, library.run_leave)
    torch.manual_seed(1)
    printer = reverse.Printer(torch, torch.device("cpu"), .28, paper=torch.tensor([2., 1.8, 1.5]), black=torch.full((3,), -4.))
    printer.fixed_lens = .7, .3
    start, clear, wanted = torch.rand(1, 4, 50, 62), torch.randn(1, 3, 5, 6), torch.rand(1, 3, 50, 62)
    start[..., :9], start[..., -9:] = 0, 1
    grids, results = [(ink, torch.rand(1, 1, 100, 124)) for ink in (1, 3, 0)], []
    for program in (None, printed):
        monkeypatch.setattr(reverse, "_program", lambda torch, program=program: program)
        c, shown = start.clone().requires_grad_(), clear.clone().requires_grad_()
        seen = printer.scan(c, grids, .1, shown)
        results.append((seen.detach(), *torch.autograd.grad(((seen - wanted) ** 2).mean(), (c, shown))))
    for plain, mine in zip(*results):
        assert (plain - mine).abs().max() < 1e-5 * plain.abs().max()

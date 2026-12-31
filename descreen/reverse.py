"""Reverse print: run the printing process backwards.

A digital picture becomes a print by comparing the amount of each ink with a repeating
grid of thresholds; ink lands where the amount is higher. The scanner then blurs and
samples those dots. Here that chain is a formula, and the picture is found whose
simulated print and scan matches the real scan.

Rule: one model with the same settings for every pixel, from first to last. There are no
masks, no edge detection and no special areas.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import permutations

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter, zoom

from . import engine, grain, patterns
from .patterns import Pattern

KINDS = (patterns.SINGLE, patterns.ROSETTE, patterns.UNDERSAMPLED, patterns.SOFTENED)
C, M, Y, K = range(4)
# How the solid inks look in a scan, 0..1 (sRGB); fitted to each scan afterwards.
INKS = np.array([[.05, .62, .86], [.84, .10, .45], [.97, .88, .10], [.14, .13, .13]])
LUMA = np.array([.299, .587, .114])
SMOOTH = 0.3       # weight of the smoothness of the picture
BLOCK, EDGE = 448, 32
LARGE, LARGE_NEEDS = 1088, 2.5e9   # a graphics card is fastest with large pieces, if it has this much free memory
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


def thresholds(part: np.ndarray, screens: list[Screen], frequency: float) -> list[tuple[int, np.ndarray]]:
    """The grid of thresholds of each ink, read from where its dots really are."""
    h, w = part.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    fine = ((np.arange(max(h, w) * SPLIT) + .5) / SPLIT - .5).astype(np.float32)
    near, far = 4.0 / frequency, 16.0 / frequency
    out = []
    for screen in screens:
        dark = 1 - part @ screen.weights.astype(np.float32)
        dark = dark - gaussian_filter(dark, 2 / frequency)
        wave = 0
        for u, v in screen.peaks:
            turn = dark * np.exp(-2j * np.pi * (u * x + v * y)).astype(np.complex64)
            def smooth(size):
                return gaussian_filter(turn.real, size) + 1j * gaussian_filter(turn.imag, size)
            seen = smooth(near) + .15 * smooth(far)      # where an ink is absent, its surroundings count
            seen = zoom(seen.real, SPLIT, order=1, grid_mode=True, mode="nearest") \
                + 1j * zoom(seen.imag, SPLIT, order=1, grid_mode=True, mode="nearest")
            carrier = np.exp(2j * np.pi * v * fine[:h * SPLIT])[:, None] * np.exp(2j * np.pi * u * fine[:w * SPLIT])[None]
            wave = wave + (seen / np.maximum(np.abs(seen), 1e-9) * carrier).real
        at = np.clip(wave / 4 + .5, 0, 1) * 4095.99
        low = at.astype(int)
        out.append((screen.ink, (1 - (SPREAD[low] + (at - low) * (SPREAD[low + 1] - SPREAD[low]))).astype(np.float32)))
    return out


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
        self.fixed_lens = None       # plain numbers once learned: no waiting for the graphics card
        self.luma = torch.tensor(LUMA, dtype=torch.float32, device=device).view(1, 3, 1, 1)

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
        return self.torch.where(light < .0031308, light * 12.92, 1.055 * light.clamp_min(1e-6) ** (1 / 2.4) - .055)

    def decode(self, v):
        return self.torch.where(v < .04045, v / 12.92, ((v.clamp_min(0) + .055) / 1.055) ** 2.4)

    def colour(self, amounts, points=False):
        """Light from paper under layers of ink. Ink on black is hardly darker than black alone."""
        absorb = self.torch.sigmoid(self.inks)
        light = self.torch.sigmoid(self.paper).view(1, 3, 1, 1)
        for i in range(4):
            light = light * (1 - amounts[i] * absorb[i].view(1, 3, 1, 1))
        black = self.torch.sigmoid(self.black).view(1, 3, 1, 1)
        return black + (1 - black) * light

    def scan(self, c, grids, soft, shown=None):
        """Dots with slightly soft edges that cover exactly the share c, then the scanner.

        `shown` says how clearly the dots of each grid stand out: 1 for sharp dots, 0 for an even tint.
        """
        torch = self.torch
        up = self.F.interpolate(c, scale_factor=SPLIT, mode="bilinear", align_corners=False).clamp(1e-4, 1 - 1e-4)
        amounts = [up[:, i:i + 1] for i in range(4)]
        if shown is not None:
            shown = self.F.interpolate(torch.sigmoid(shown), up.shape[2:], mode="bilinear", align_corners=False)
        for n, (ink, grid) in enumerate(grids):
            u = amounts[ink] / soft
            level = torch.log(torch.expm1(u)) - torch.log(-torch.expm1(u - 1 / soft))
            dots = torch.sigmoid(level - grid / soft)
            amounts[ink] = dots if shown is None else amounts[ink] + shown[:, n:n + 1] * (dots - amounts[ink])
        spread, sharp = self.fixed_lens or (self.lens[0].clamp(.3, 2), self.lens[1].clamp(0, 3))
        seen = self.encode(self.blur(self.F.avg_pool2d(self.colour(amounts), SPLIT), spread))
        return seen + sharp * (seen - self.blur(seen, 1.0))


def _roughness(x):
    return (((x[..., 2:, :] - 2 * x[..., 1:-1, :] + x[..., :-2, :]) ** 2).mean()
            + ((x[..., :, 2:] - 2 * x[..., :, 1:-1] + x[..., :, :-2]) ** 2).mean()
            + 2 * ((x[..., 1:, 1:] - x[..., 1:, :-1] - x[..., :-1, 1:] + x[..., :-1, :-1]) ** 2).mean())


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
        flat = printer.colour([c[:, i:i + 1] for i in range(4)])
        loss = smooth * scale * _roughness(c) + SMOOTH_COLOUR * scale * smooth / SMOOTH * _roughness(printer.encode(flat))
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
        return printer.encode(printer.colour([c[:, i:i + 1] for i in range(4)]))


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
    grids = _stack(torch, device, [thresholds(p, candidates[0], frequency) for p in parts])
    batch = torch.tensor(np.stack(parts), dtype=torch.float32, device=device).permute(0, 3, 1, 2)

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


def _stack(torch, device, many):
    return [(many[0][i][0], torch.tensor(np.stack([m[i][1] for m in many])[:, None], device=device))
            for i in range(len(many[0]))]


def handles(pattern: Pattern, force: bool = False) -> bool:
    """Whether the scan has print dots to reverse."""
    return bool(pattern.main) and (pattern.kind in KINDS or (force and pattern.kind in engine.FORCED))


def prepare(small: np.ndarray, pattern: Pattern, steps: int, check=None, on_grids=None):
    """Everything that is decided once for the page: the dot grids, inks, paper and scanner.

    `on_grids` is told the grids and the picture as soon as they are known, before the inks are.
    """
    torch = _torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidates = find_screens(small, pattern)
    whole = small.repeat(3, 2) if small.shape[2] == 1 else small
    if small.shape[2] == 1:
        candidates = [[replace(s, weights=np.ones(3) / 3) for s in c] for c in candidates]
    no_dot_colour = max(np.abs(s.weights - s.weights.mean()).max() for s in candidates[0]) < .06
    if on_grids:
        on_grids(candidates[0], whole)
    printer, screens = _calibrate(torch, device, pattern.main.frequency, whole, candidates, no_dot_colour, steps,
                                  check or (lambda done: None))
    return printer, screens, whole


def process(image: np.ndarray, pattern: Pattern, settings: engine.Settings = engine.Settings(),
            force: bool = False, progress=None, steps: int = 240) -> np.ndarray:
    """Reverse the print of a complete scan. A scan without a dot grid is returned as the same object."""
    torch = _torch()
    roomy = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > LARGE_NEEDS
    for size in (LARGE, BLOCK, 256) if roomy else (BLOCK, 256):     # smaller pieces if the graphics card is busy
        try:
            return _process(image, pattern, settings, force, progress, steps, size)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    raise RuntimeError("The graphics card has too little free memory. Close other programs that use it and try again.")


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
    chosen = engine.plan(image, pattern, engine.Settings(settings.strength), force)
    usual = engine.apply_filter(image, chosen)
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

    pool, ready = ThreadPoolExecutor(patterns.workers()), {}

    def start(n):
        y, x = places[n]
        ready[n] = pool.submit(thresholds, full[y:y + tall, x:x + wide], *found)

    def on_grids(screens, whole):            # the processor draws the grids while the inks are being found
        nonlocal full, found
        full = np.pad(whole, ((EDGE, EDGE + rows), (EDGE, EDGE + columns), (0, 0)), mode="symmetric")
        found = screens, grids.main.frequency
        for n in range(min(patterns.workers(), len(places))):
            start(n)

    full = found = None
    try:
        printer, screens, _ = prepare(small, grids, steps, lambda d: tell(.05 + .1 * d), on_grids)
        out = np.zeros_like(full)
        weight = np.zeros(full.shape[:2] + (1,), np.float32)
        for n, (y, x) in enumerate(places):
            waves = [(s.ink, grid) for s, (_, grid) in zip(screens, ready.pop(n).result())]
            if n + patterns.workers() < len(places):
                start(n + patterns.workers())
            part = torch.tensor(full[y:y + tall, x:x + wide], device=printer.device).permute(2, 0, 1)[None]
            got = solve(printer, part, _stack(torch, printer.device, [waves]), steps, smooth,
                        check=lambda d: tell(.15 + .82 * (n + d) / len(places)))
            out[y:y + tall, x:x + wide] += got[0].permute(1, 2, 0).cpu().numpy() * share
            weight[y:y + tall, x:x + wide] += share
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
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

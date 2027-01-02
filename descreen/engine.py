"""Step 2: one descreen algorithm per pattern type.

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

"""Step 1: find out whether a scan has moiré, and which type.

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

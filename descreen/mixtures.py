"""Patterns that arise where the dots of two inks overlap (rosettes).

Overlapping inks multiply, so two dot waves also make a wave at the sum or difference of
their frequencies. That wave is coarser than the dots and fades in and out with them, so
where a dark area is small or shades into a light one, no narrow frequency cut can hold it.
It can be calculated instead: read each ink's dot wave from the scan, multiply the two, and
subtract the result. How strong the mixture is for each tone is measured once per page.

Rule: one formula with the same numbers for every pixel. No masks, no edge detection.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement

import numpy as np
from scipy import fft

from . import patterns

TONES = np.array([0, .08, .2, .4, .7, 1.0], np.float32)   # the strength is measured at these and runs straight between
SMOOTH = 2.2       # the dot waves are followed over this many dot periods
LOWEST = 0.25      # mixtures coarser than this share of the dot frequency are left alone
HIGHEST = 0.98
EXPLAINS = 0.03    # share of the wave that the formula must explain, else it is left out
FLOOR = 0.05
SAME = 2.5         # mixtures closer than this many widths of a wave cannot be told apart
USUAL = 3.0        # strength
TOGETHER = 4       # at most so many mixtures are fitted at one place
MOST_BLOCKS = 160


@dataclass
class Group:
    """Mixtures that fall on the same frequency (u, v). A mixture is a tuple of (wave, sign)."""
    u: float
    v: float
    mixtures: list[tuple]


@dataclass
class Mixtures:
    dots: float
    waves: np.ndarray                     # one row per dot wave: cycles per pixel
    groups: list[Group]
    strengths: list | None = None         # per group: channel x (mixture * tone)

    @property
    def step(self) -> int:
        """The waves are smooth, so it is enough to follow them at every 2nd, 4th, .. pixel."""
        return 2 ** max(0, int(np.floor(np.log2(1.13 / self.dots))))


def find(pattern, dots: float, single: bool = False) -> Mixtures | None:
    """All mixtures of two or three dot waves that are coarser than the dots; `single` adds the dots themselves."""
    main = pattern.main
    # Yellow is so light that few places show its dots, but the wave that it makes with the others is seen.
    grids = [g for g in pattern.grids if g.square and 0.9 < g.frequency / dots < 1.15
             and g.coverage > 0.03 * main.coverage and g.amplitude > 0.1 * main.amplitude]
    own = []             # the same grid can be listed twice with slightly different numbers
    for g in sorted(grids, key=lambda g: -g.amplitude * g.coverage):
        if all(abs((g.angle - o.angle + 45) % 90 - 45) > 5 for o in own):
            own.append(g)
    waves = [(n, np.array(p)) for n, g in enumerate(own[:4]) for p in g.points]
    ends = [(n, sign) for n in range(len(waves)) for sign in (1, -1)]
    choices = list(combinations(ends, 2)) + list(combinations_with_replacement(ends, 3))
    width = SAME / (2 * np.pi * SMOOTH / dots)
    groups = [Group(*p, [((i, 1),)]) for i, (_, p) in enumerate(waves)] if single else []
    for mix in choices:
        if any((n, -sign) in mix for n, sign in mix) or len({waves[n][0] for n, _ in mix}) < 2:
            continue     # a wave with its own mirror image is no pattern; one ink alone makes no rosette
        at = sum(sign * waves[n][1] for n, sign in mix)
        at = at - np.round(at)
        if not LOWEST < np.hypot(*at) / dots < HIGHEST or at[0] < -1e-9 or (abs(at[0]) <= 1e-9 and at[1] < 0):
            continue
        for g in groups:
            for flip in (1, -1):
                if np.hypot(flip * at[0] - g.u, flip * at[1] - g.v) < width:
                    if len(g.mixtures) < TOGETHER:
                        g.mixtures.append(tuple((n, flip * sign) for n, sign in mix))
                    break
            else:
                continue
            break
        else:
            groups.append(Group(*at, [mix]))
    return Mixtures(dots, np.array([p for _, p in waves]), groups) if groups else None


class Reader:
    """Reads and writes waves in the spectrum of a square block."""

    def __init__(self, found: Mixtures, size: int):
        self.found, self.size, self.step = found, size, found.step
        self.small = size // self.step
        self.offsets = np.rint(np.fft.fftfreq(self.small) * self.small).astype(int)
        self.bins = np.rint(found.waves * size).astype(int)
        self.follow = 1 / (2 * np.pi * SMOOTH / found.dots)
        self.level = 2 * self.follow
        self.at = {}

    def _where(self, kx, ky):
        if (kx, ky) not in self.at:
            n = self.size
            rows, cols = (ky + self.offsets) % n, (kx + self.offsets) % n
            other = cols > n // 2
            r = np.where(other[None], (-rows[:, None]) % n, rows[:, None])
            c = np.broadcast_to(np.where(other, n - cols, cols)[None], r.shape)
            self.at[kx, ky] = r, c, other
        return self.at[kx, ky]

    def _window(self, kx, ky, u, v, width):
        fx = (kx + self.offsets) / self.size - u
        fy = (ky + self.offsets) / self.size - v
        return (np.exp(-fy ** 2 / (2 * width ** 2))[:, None] * np.exp(-fx ** 2 / (2 * width ** 2))[None]).astype(np.float32)

    def read(self, spectrum, kx, ky, u, v, width):
        rows, cols, other = self._where(kx, ky)
        part = spectrum[rows, cols]
        part = np.where(other[None], part.conj(), part) * self._window(kx, ky, u, v, width)
        return fft.ifft2(part, overwrite_x=True) / self.step ** 2

    def seen_from(self, group, wave):
        """A computed wave as `read` would show it, which looks only near the group's frequency."""
        window = self._window(*self.place(group), group.u, group.v, self.follow)
        return fft.ifft2(fft.fft2(wave) * window)

    def write(self, spectrum, wave, kx, ky):
        """Subtracts the real wave whose half with positive frequency is `wave`."""
        part = fft.fft2(wave) * self.step ** 2
        n = self.size
        rows, cols = (ky + self.offsets) % n, (kx + self.offsets) % n
        keep = cols <= n // 2
        spectrum[rows[:, None], cols[keep][None]] -= part[:, keep]
        rows, cols = -rows % n, -cols % n
        keep = cols <= n // 2
        spectrum[rows[:, None], cols[keep][None]] -= part[:, keep].conj()

    def place(self, group):
        """Which bin of the spectrum the group is read from and written to."""
        return round(group.u * self.size), round(group.v * self.size)

    def expected(self, spectrum):
        """The tone, and for each group its waves, computed from the dot waves."""
        tone = self.read(spectrum, 0, 0, 0, 0, self.level).real.clip(0, 1)
        less = 1 / (tone + FLOOR)
        waves = {}
        for n, at in enumerate(self.found.waves):
            waves[n, 1] = self.read(spectrum, *self.bins[n], *at, self.follow)
            waves[n, -1] = waves[n, 1].conj()
        products = {}
        groups = []
        for group in self.found.groups:
            found = []
            for mix in group.mixtures:
                if mix[:2] not in products:
                    products[mix[:2]] = waves[mix[0]] * waves[mix[1]] * less if len(mix) > 1 else waves[mix[0]]
                wave = products[mix[:2]]
                for end in mix[2:]:
                    wave = wave * waves[end] * less
                off = sum(sign * self.bins[n] for n, sign in mix) - self.place(group)
                off = (off + self.size // 2) % self.size - self.size // 2
                if off.any():
                    wave = wave * self.shift(off)
                found.append(wave)
            groups.append(found)
        return tone, groups

    def shift(self, off):
        """Moves a wave by whole bins of the spectrum."""
        line = np.arange(self.small) * self.step / self.size
        down, across = (np.exp(2j * np.pi * o * line).astype(np.complex64) for o in (off[1], off[0]))
        return down[:, None] * across

    def hats(self, tone):
        """Share of each entry of TONES in a tone: a straight line between neighbours."""
        at = np.interp(tone, TONES, np.arange(len(TONES)))
        return np.clip(1 - np.abs(at[None] - np.arange(len(TONES)).reshape(-1, *[1] * tone.ndim)), 0, 1).astype(np.float32)


def beside(hats):
    """What `sums` needs of the shares of the tones (.. x tone x pixel). A tone lies between two entries
    of TONES, so only neighbouring entries ever meet at a pixel."""
    return hats, hats * hats, hats[..., :-1, :] * hats[..., 1:, :]


def sums(shares, waves, real, join=np.concatenate):
    """The sums for the fit of real (.. x pixel) by waves (.. x mixture x pixel), each with a strength for
    every tone. The arrays can be NumPy's or PyTorch's; `join` is its concatenate. `equations` puts the
    sums together."""
    def over(share, wave):
        both, half = share @ join([wave.real, wave.imag], -2).swapaxes(-1, -2), wave.shape[-2]
        return both[..., :half] + 1j * both[..., half:]
    hats, same, neighbours = shares
    one, other = np.triu_indices(waves.shape[-2])            # the other pairs are the same, mirrored
    pairs = waves[..., one, :].conj() * waves[..., other, :]
    return (over(same, pairs), over(neighbours, pairs), over(hats, waves.conj() * real[..., None, :]),
            (abs(real) ** 2).sum(-1))


def equations(same, neighbours, right, power):
    """The left and the right side of the fit for one channel, and the power of the wave."""
    tones, count = right.shape
    left = np.zeros((count, tones, count, tones), np.complex64)
    t = np.arange(tones)
    for pair, (one, other) in enumerate(zip(*np.triu_indices(count))):
        for a, b, turn in ((one, other, np.asarray), (other, one, np.conj)):
            left[a, t, b, t] = turn(same[:, pair])
            left[a, t[:-1], b, t[1:]] = left[a, t[1:], b, t[:-1]] = turn(neighbours[:, pair])
    return left.reshape(count * tones, -1), right.T.reshape(-1), power


def measure(found: Mixtures, image: np.ndarray, result: np.ndarray | None = None) -> Mixtures | None:
    """Fits the strengths, for the scan itself or for a `result` made from it."""
    result = image if result is None else result
    h, w, channels = image.shape
    size = 512 if min(h, w) >= 512 else 256
    if min(h, w) < size:
        return None
    reader = Reader(found, size)
    top = np.float32(np.iinfo(image.dtype).max)
    skip = int(np.ceil(3 * SMOOTH / found.dots / found.step))
    inner = slice(skip, reader.small - skip)

    def look(place):
        y, x = place
        found_here = {}
        for c in range(channels):
            spectrum = fft.rfft2(image[y:y + size, x:x + size, c].astype(np.float32) / top)
            seen = spectrum if result is image else fft.rfft2(result[y:y + size, x:x + size, c].astype(np.float32) / top)
            tone, groups = reader.expected(spectrum)
            shares = beside(reader.hats(tone[inner, inner].ravel()))
            for n, (group, waves) in enumerate(zip(found.groups, groups)):
                real = reader.read(seen, *reader.place(group), group.u, group.v, reader.follow)[inner, inner].ravel()
                weight = 1 / (np.abs(real) + .004)        # letters and edges must not decide
                waves = np.stack([reader.seen_from(group, wave)[inner, inner].ravel() * weight for wave in waves])
                found_here[c, n] = sums(shares, waves, real * weight)
        return found_here

    ys, xs = (range(0, s - size + 1, size // 2) for s in (h, w))
    places = [(y, x) for y in ys for x in xs]
    places = places[::int(np.ceil(len(places) / MOST_BLOCKS))]
    from . import card
    total = card.attempt(card.measure, found, image, result, places, size, inner)
    if total is None:
        total = {}
        with ThreadPoolExecutor(patterns.workers()) as pool:
            for one in pool.map(look, places):
                for key, new in one.items():
                    total[key] = [a + b for a, b in zip(total[key], new)] if key in total else list(new)
    tones = len(TONES)
    count_of = len(places) * (reader.small - 2 * skip) ** 2
    change = np.diff(np.eye(tones), axis=0)
    groups, strengths = [], []
    for n, group in enumerate(found.groups):
        count = len(group.mixtures)
        fits = np.zeros((channels, count * tones), np.complex64)
        for c in range(channels):
            left, right, power = equations(*total[c, n])
            size_of = np.repeat([np.trace(left[k:k + tones, k:k + tones]).real / tones
                                 for k in range(0, count * tones, tones)], tones) + 1e-12
            # Overlapping layers of ink give strengths of about 1 to 3. Large ones would only fit chance.
            alike = np.pi * (2 * SMOOTH / found.dots / found.step) ** 2      # neighbours that say the same
            doubt = alike * power / max(count_of, 1) / USUAL ** 2
            steady = left + doubt * np.eye(count * tones) + np.diag(size_of) @ np.kron(np.eye(count), 1e-3 * change.T @ change + 1e-4 * np.eye(tones))
            fit = np.linalg.solve(steady, right)
            if (2 * (fit.conj() @ right) - fit.conj() @ left @ fit).real > EXPLAINS * power:
                fits[c] = fit
        if fits.any():
            groups.append(group)
            strengths.append(fits)
    return Mixtures(found.dots, found.waves, groups, strengths) if groups else None


def subtract(reader: Reader, spectrum, channel: int, target=None, share: float = 1.0):
    """Removes the calculated mixtures from the spectrum of a block (or from `target`, made from it)."""
    target = spectrum if target is None else target
    tone, groups = reader.expected(spectrum)
    hats = reader.hats(tone.ravel())
    for group, waves, strength in zip(reader.found.groups, groups, reader.found.strengths):
        curves = (share * strength[channel].reshape(len(waves), -1)).astype(np.complex64)
        total = sum((curve @ hats).reshape(wave.shape) * wave for curve, wave in zip(curves, waves) if curve.any())
        if not np.isscalar(total):
            reader.write(target, total, *reader.place(group))

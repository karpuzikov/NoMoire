"""After the descreen: takes out faint straight lines that the print itself left.

Dots of overlapping inks, and the raster of the printing plate, also make waves of 7 to 10 pixels that
run straight across or down. The descreen lowers them, but in even areas a trace can remain that looks like fine
stripes. Such a wave stays in step over a long way, unlike anything in the picture. So each is followed over that
way, only where the page is plain enough to read it, and the wave found is subtracted under everything there,
in proportion to the print dots at each place.

Rule: one formula with the same numbers for every pixel, and one brightness for all colours.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .patterns import Pattern, workers

LOWEST, HIGHEST = .25, .65   # shares of the dot frequency between which waves are looked for
NEAR, FAR = 2.2, 7.0         # dot periods over which a wave is read, and over which it has to stay in step
PLAIN = 3.0                  # tones of 0..255: more contrast than this is lettering or artwork and is not read
FAINT = 2.0                  # tones: weaker dots than this make no waves
STEADY = .2, .7              # share of a wave that is in step: nothing is done below the first, all above the second
ROOM = .1                    # share of the surroundings that has to be plain
MOST = 4.0                   # tones: a trace is never stronger


def _bands(rows: int, k: int) -> list[slice]:
    """Rows in portions for the cores, each a multiple of k."""
    size = max(1, rows // k // (4 * workers()) + 1) * k
    return [slice(y, min(y + size, rows)) for y in range(0, rows, size)]


def _all(work, rows: int, k: int):
    with ThreadPoolExecutor(workers()) as pool:
        list(pool.map(work, _bands(rows, k)))


def _read(grey: np.ndarray, at, size: float, step: int, wide: int) -> np.ndarray:
    """The wave `at` over `size` pixels, at every `wide`-th pixel. `grey` holds every `step`-th, averaged."""
    u, v = at
    k = wide // step
    h, w = (n // k for n in grey.shape)
    down, across = (np.exp(-2j * np.pi * f * (np.arange(n * k) * step + (step - 1) / 2)).astype(np.complex64).reshape(n, k)
                    for f, n in ((v, h), (u, w)))
    wave = np.empty((h, w), np.complex64)

    def band(rows):
        part = grey[rows, :w * k].reshape(-1, k, w, k)
        real, imag = (np.einsum("akwb,wb->akw", part, turn) for turn in (across.real, across.imag))
        wave[rows.start // k:rows.stop // k] = np.einsum("akw,ak->aw", real + 1j * imag, down[rows.start // k:rows.stop // k])

    _all(band, h * k, k)
    wave /= k * k * np.sinc(u * step) / np.sinc(u) * np.sinc(v * step) / np.sinc(v)      # what averaging took from it
    return _soft(wave, size / wide)


def _soft(plane: np.ndarray, size: float) -> np.ndarray:
    if np.iscomplexobj(plane):
        return _soft(plane.real, size) + 1j * _soft(plane.imag, size)
    first, out = np.empty(plane.shape, np.float32), np.empty(plane.shape, np.float32)

    def across(rows):
        gaussian_filter1d(plane[rows], size, axis=1, truncate=3, output=first[rows])

    def down(columns):
        gaussian_filter1d(first[:, columns], size, axis=0, truncate=3, output=out[:, columns])

    _all(across, plane.shape[0], 1)
    _all(down, plane.shape[1], 1)
    return out


def _blocks(plane: np.ndarray, k: int) -> np.ndarray:
    h, w = (n // k for n in plane.shape)
    out = np.empty((h, w), np.float32)

    def band(rows):
        part = plane[rows, :w * k]
        out[rows.start // k:rows.stop // k] = sum(part[i::k, j::k] for i in range(k) for j in range(k)) / k ** 2

    _all(band, h * k, k)
    return out


def _draw(wave: np.ndarray, at, shape, wide: int, step: int) -> np.ndarray:
    """The wave at every `step`-th pixel, averaged, from its values at every `wide`-th pixel."""
    turned = []
    for n, small, f in zip(shape, wave.shape, at[::-1]):
        x = np.arange(n // step) * step + (step - 1) / 2
        place = np.clip((x - (wide - 1) / 2) / wide, 0, small - 1)
        first = np.minimum(place.astype(int), max(small - 2, 0))
        turned.append((first, np.minimum(first + 1, small - 1), (place - first).astype(np.float32),
                       (np.exp(2j * np.pi * f * x) * np.sinc(f * step) / np.sinc(f)).astype(np.complex64)))
    (a, b, part, down), (c, d, side, across) = turned
    out = np.empty((len(a), len(c)), np.float32)
    one, two = wave[:, c] * ((1 - side) * across), wave[:, d] * (side * across)
    both = one + two

    def band(rows):
        first, second = both[a[rows]], both[b[rows]]
        share, turn = part[rows][:, None], down[rows][:, None]
        out[rows] = ((first.real * (1 - share) + second.real * share) * turn.real
                     - (first.imag * (1 - share) + second.imag * share) * turn.imag)

    _all(band, len(a), 1)
    return out


def waves(pattern: Pattern, dots: float) -> tuple[list, list]:
    """The waves of the dots themselves, and the coarser ones that the page was seen to hold."""
    main, own, coarse = pattern.main, [], []
    for g in pattern.grids:
        if not g.square:
            continue
        if .9 < g.frequency / dots < 1.15 and g.coverage > .03 * main.coverage and g.amplitude > .1 * main.amplitude:
            found, near = own, .05 * dots
        elif LOWEST < g.frequency / dots < HIGHEST:
            found, near = coarse, .015 * dots
        else:
            continue
        found += [p for p in g.points if all(min(np.hypot(p[0] - s * o[0], p[1] - s * o[1]) for s in (1, -1)) > near
                                             for o in found)]
    return own, coarse


def remove(result: np.ndarray, scan: np.ndarray, pattern: Pattern, dots: float, strength: float = 1.0) -> np.ndarray:
    """`result`, made from the `scan`, without the traces."""
    own, coarse = waves(pattern, dots)
    if not own or not coarse or min(result.shape[:2]) < 8 * FAR / dots:
        return result
    top = np.iinfo(result.dtype).max
    tones = np.float32(255 / top)
    share = np.array([.299, .587, .114] if result.shape[2] == 3 else [1 / result.shape[2]] * result.shape[2], np.float32)
    step = max(1, int(.56 / dots))
    wide = 2 * step
    near, far = NEAR / dots, FAR / dots
    shape = result.shape[:2]

    dotted = _grey(scan, share * tones)
    inks = np.sqrt(sum(np.abs(_read(dotted, at, near, 1, wide)) ** 2 for at in own)).astype(np.float32)
    grey = _blocks(_grey(result, share * tones), step)
    grey -= _soft(grey, 1.7 / dots / step)
    contrast = _blocks(grey * grey, 2)
    h, w = (min(a, b) for a, b in zip(inks.shape, contrast.shape))
    inks = inks[:h, :w]
    plain = 1 / (1 + _soft(contrast, near / wide)[:h, :w] ** 2 / PLAIN ** 4)

    def along(part):                    # so smooth that every 4th value is enough
        if np.iscomplexobj(part):
            return along(part.real) + 1j * along(part.imag)
        return _soft(_blocks(part, 4), far / wide / 4)

    def everywhere(part):
        return _draw(part, (0, 0), (h, w), 4, 1)

    weight = plain * inks
    room = np.clip(along(plain) / ROOM, 0, 1)
    there = along(weight * inks)
    total = np.zeros(shape, np.float32)
    for at in coarse:
        wave = 2 * _read(grey, at, near, step, wide)[:h, :w]
        steady = along(weight * wave) / (there + .02 * FAINT)      # for each tone of the dots
        in_step = np.abs(steady) ** 2 * there / (along(plain * np.abs(wave) ** 2) + 1e-6)
        steady = steady * room * np.clip((in_step - STEADY[0]) / (STEADY[1] - STEADY[0]), 0, 1)
        found = (everywhere(steady) + 1j * everywhere(-1j * steady)) * inks
        found = (found / np.maximum(np.abs(found) / MOST, 1)).astype(np.complex64)
        grey -= _draw(found, at, tuple(n * step for n in grey.shape), wide, step)
        total += _draw(found, at, shape, wide, 1)
    total *= min(strength, 1.0) / tones
    out = np.empty_like(result)

    def band(rows):
        out[rows] = np.clip(result[rows] - total[rows][..., None] + .5, 0, top)

    _all(band, len(out), 1)
    return out


def _grey(image: np.ndarray, share: np.ndarray) -> np.ndarray:
    out = np.empty(image.shape[:2], np.float32)

    def band(rows):
        out[rows] = sum(image[rows, :, c] * s for c, s in enumerate(share))

    _all(band, len(image), 1)
    return out

"""Grain: what is left when the dots are gone, because printed dots are uneven in size and shape.

It is random, so it cannot be calculated from the dot grid. But its strength at every
frequency and tone can be measured in the calm places of the page. The picture is cut into
small overlapping squares, each is split into frequencies, and what is no stronger than the
grain is taken out, while lines and edges stand far above it and stay.

Rule: one table for the page and one formula for every square, from first to last.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter

from . import patterns

TONES = np.array([0, .1, .2, .35, .55, .8, 1.0], np.float32)
PLAIN = .02                      # squares with more change than this between their quarters hold a picture
CALM, CALM_SHARE = .3, .1485     # the quietest 30% of the plain squares; for pure grain, up to this share of its power
KEEP = .45                       # of the grain; with less, patches and streaks appear, as in a strongly compressed JPEG
TOGETHER = 1.4                   # neighbouring frequencies decide together; if each decides alone, streaks appear
MOST = 500.0                     # times the grain: a strong frequency speaks for its neighbours only up to this
ENOUGH = 200                     # squares, to measure a tone


def _share(tone):
    at = np.interp(tone, TONES, np.arange(len(TONES)))
    return np.clip(1 - np.abs(at[..., None] - np.arange(len(TONES))), 0, 1).astype(np.float32)


def _squares(plane, n, step):
    return np.lib.stride_tricks.sliding_window_view(plane, (n, n))[::step, ::step]


def _measure(plane, n):
    squares = _squares(plane, n, n // 2).reshape(-1, n, n)
    squares = squares[::max(1, len(squares) // 60000)]
    coarse = squares.reshape(-1, 4, n // 4, 4, n // 4).mean((2, 4))
    squares = squares[coarse.std((1, 2)) < PLAIN]        # letters, edges and texture would pass for strong grain
    if len(squares) < ENOUGH:
        return None
    tone = squares.mean((1, 2))
    power = fft.dctn(squares, axes=(1, 2), norm="ortho", workers=patterns.workers()) ** 2
    nearest = np.abs(tone[:, None] - TONES).argmin(1)
    known = [k for k in range(len(TONES)) if (nearest == k).sum() >= ENOUGH]
    if not known:
        return None
    table = {k: np.quantile(power[nearest == k], CALM, axis=0) / CALM_SHARE for k in known}
    return np.stack([table[min(known, key=lambda j: abs(j - k))] for k in range(len(TONES))]).astype(np.float32)


def remove(plane: np.ndarray, dots: float, strength: float = 1.0) -> np.ndarray:
    """Takes the grain out of one plane of brightness, 0..1. `dots` is the dot frequency."""
    n = 16
    while n * dots < 2.8:
        n *= 2
    step = n // 4
    h, w = plane.shape
    if min(h, w) < 2 * n:
        return plane
    table = _measure(plane, n)
    if table is None:
        return plane
    full = np.pad(plane.astype(np.float32), ((n, 2 * n), (n, 2 * n)), mode="symmetric")
    window = np.hanning(n + 2)[1:-1].astype(np.float32)
    window = np.outer(window, window)

    def row(y):
        squares = _squares(full[y:y + n], n, step)[0]
        parts = fft.dctn(squares, axes=(1, 2), norm="ortho")
        grain = np.tensordot(_share(squares.mean((1, 2))), table, 1)
        over = np.minimum(parts ** 2 / np.maximum(grain, 1e-12), MOST)
        over[:, 0, 0] = 1                                    # the tone itself
        over = gaussian_filter(over, (0, TOGETHER, TOGETHER), mode="nearest")
        stay = np.maximum(1 - strength / np.maximum(over, 1e-6), KEEP)
        stay[:, 0, 0] = 1
        parts = fft.idctn(parts * stay, axes=(1, 2), norm="ortho") * window
        out, weight = np.zeros((n, full.shape[1]), np.float32), np.zeros(full.shape[1], np.float32)
        for first in range(4):
            some = parts[first::4]
            left = first * step
            out[:, left:left + len(some) * n] += some.transpose(1, 0, 2).reshape(n, -1)
            weight[left:left + len(some) * n] += np.tile(window[n // 2], len(some))
        return y, out, weight

    total = np.zeros_like(full)
    weight = np.zeros_like(full)
    with ThreadPoolExecutor(patterns.workers()) as pool:
        for y, out, across in pool.map(row, range(0, full.shape[0] - n + 1, step)):
            total[y:y + n] += out
            weight[y:y + n] += np.outer(window[:, n // 2] / window[n // 2, n // 2], across)
    return (total / np.maximum(weight, 1e-6))[n:n + h, n:n + w]

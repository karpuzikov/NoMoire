"""Before the descreen: puts back rows of pixels that the scanner lost.

A contact scanner reads the page with a row of small sensors. Where two of them meet, a row of
pixels can be missing. The print dots are then out of step by one pixel, which stays visible as a
thin dotted line after any descreen. The joints are straight, evenly spaced lines across the whole
page, tilted if the scan was straightened later.

Each lost row is inserted again, so everything below it returns to its place. Only that row and the
one beside it, in which straightening has mixed both sides, are calculated from the rows around
them. The page is then one row longer for each joint, so after the descreen it is brought back to the size of the scan (fit), which
keeps every place within a pixel of where the scan has it.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from .patterns import Pattern, workers

PIECE = 32        # columns that are read together when the dots are followed
APART = 6         # rows above and below a line that are compared
TILTS = np.arange(-.03, .0301, .00125)
MOVES = np.arange(-1.6, 1.61, .1)
STANDS_OUT = 8    # how far the joints rise above the same lines moved elsewhere, in their usual variation
NEARLY = .35      # of a row: a joint that lost clearly more or less than one row is left alone
REACH = 6         # pixels around a lost one that it is calculated from
WIDE = 256        # columns that are calculated together


@dataclass(frozen=True)
class Joints:
    rows: tuple[float, ...]    # where the joints cross the middle column; the row there and those below are too high
    tilt: float                # rows down for each column to the left
    sideways: bool = False     # the joints run down the page, so rows and columns change places

    def across(self, width: int) -> np.ndarray:
        """First row below each joint, for every column: joints x columns."""
        slope = self.tilt * (np.arange(width) - width / 2)
        return np.rint(np.array(self.rows)[:, None] - slope).astype(int)


def fit(page: np.ndarray, shape: tuple) -> np.ndarray:
    """The page at this height and width again. Done after the descreen, when no fine dots are left to suffer from it."""
    if page.shape == shape:
        return page
    top = np.iinfo(page.dtype).max

    def one(c):
        plane = Image.fromarray(page[..., c].astype(np.float32)).resize((shape[1], shape[0]), Image.Resampling.LANCZOS)
        return np.clip(np.asarray(plane) + .5, 0, top).astype(page.dtype)

    with ThreadPoolExecutor(workers()) as pool:
        return np.stack(list(pool.map(one, range(page.shape[2]))), 2)


def _turns(grey: np.ndarray, dots: np.ndarray) -> np.ndarray:
    """How far each dot wave is out of step between the rows above and below: waves x rows x pieces."""
    h, w = grey.shape
    pieces = w // PIECE
    cut = grey[:, :pieces * PIECE].reshape(-1, PIECE)
    window = np.hanning(PIECE + 2)[1:-1]
    x, y = np.arange(PIECE), np.arange(h)
    waves = window[:, None] * np.exp(-2j * np.pi * x[:, None] * dots[None, :, 0])
    # Matrix products use all cores by themselves, so they never run inside the pool.
    parts = cut @ np.concatenate([waves.real, waves.imag], 1).astype(np.float32)

    def one(n):
        z = (parts[:, n] + 1j * parts[:, n + len(dots)]).reshape(h, pieces)
        z = z * np.exp(-2j * np.pi * dots[n, 1] * y)[:, None]
        z = gaussian_filter1d(z.real, 2.0, axis=0) + 1j * gaussian_filter1d(z.imag, 2.0, axis=0)
        turn = np.zeros(z.shape, np.complex64)
        turn[APART:-APART] = z[2 * APART:] * z[:-2 * APART].conj()
        size = np.abs(turn)
        return turn / (size + np.median(size) + 1e-6)

    with ThreadPoolExecutor(workers()) as pool:
        return np.array(list(pool.map(one, range(len(dots)))))


def _comb(gains: np.ndarray, least: int) -> tuple[float, float, float] | None:
    """The evenly spaced rows that gain most: (strength, spacing, first row)."""
    h = len(gains)
    gains = gains - np.median(gains)
    above = np.clip(gains, 0, None) / (1.48 * np.median(np.abs(gains)) + 1e-3)
    beyond = np.append(above, 0)
    best = None
    for spacing in np.arange(least, h / 2.5, .25):
        teeth = np.arange(int(np.ceil(h / spacing)))
        rows = np.rint(np.arange(int(spacing))[:, None] + teeth * spacing).astype(int)
        # No comb can be worth more than all it touches, so most of them need no closer look.
        most = beyond[np.minimum(rows, h)].sum(1) / np.sqrt((rows < h).sum(1))
        worth = np.flatnonzero(most * 1.000001 > (best[0] if best else -1))
        if not len(worth):
            continue
        rows = rows[worth]
        inside = rows < h
        heights = np.where(inside, above[np.minimum(rows, h - 1)], np.nan)
        shown = np.nanmedian(heights, axis=1, keepdims=True)
        # One strong line is not a comb: most of the joints have to show, and none counts for much more.
        value = np.nansum(np.minimum(heights, 2 * shown), axis=1) / np.sqrt(inside.sum(1))
        n = int(value.argmax())
        if best is None or value[n] > best[0]:
            best = float(value[n]), float(spacing), float(worth[n])
    return best


def _search(grey: np.ndarray, dots: np.ndarray):
    """(how clearly they stand out, tilt, spacing, first row, how far the page below a joint has moved) of the likeliest joints."""
    turns = _turns(grey, dots)
    h, pieces = turns.shape[1:]
    middle = (np.arange(pieces) + .5) * PIECE - grey.shape[1] / 2
    back = np.exp(2j * np.pi * MOVES[:, None] * dots[None, :, 1])            # moves x waves

    def at(tilt):
        total = np.zeros(turns.shape[:2], complex)
        for n, x in enumerate(middle):
            total += np.roll(turns[:, :, n], int(np.rint(tilt * x)), axis=1)
        return total / pieces

    def gained(total):
        gains = (back @ total).real / len(dots) - total.real.mean(0)         # moves x rows
        gains[:, :2 * APART] = gains[:, -2 * APART:] = 0
        return gaussian_filter1d(gains, 1.5, axis=1)

    with ThreadPoolExecutor(workers()) as pool:
        every = list(pool.map(at, TILTS))
    every = [gained(total) for total in every]
    lost = int(np.argmin(np.abs(MOVES + 1)))
    # A lost row is looked for; whether the move really is one row is checked afterwards.
    strengths = [np.sort(g[lost])[-h // 100:].sum() for g in every]
    best = None
    for n in np.argsort(strengths)[::-1][:3]:
        comb = _comb(every[n][lost], 200)
        if comb and (best is None or comb[0] > best[0]):
            best = (*comb[:1], float(TILTS[n]), *comb[1:], every[n])
    if best is None:
        return None
    _, tilt, spacing, first, gains = best
    rows = np.rint(np.arange(first, h, spacing)).astype(int)
    move = float(MOVES[gains[:, rows].mean(1).argmax()])

    # The same again in finer steps, all joints together: a joint is followed over the whole width.
    gain = (turns * back[lost][:, None, None]).real.mean(0) - turns.real.mean(0)
    gain = gaussian_filter1d(gain, 2.0, axis=0)
    numbers, column = np.arange(len(rows))[:, None], np.arange(pieces)

    def along(option):
        t, s, f = option
        at = np.rint(f + s * numbers - t * middle).astype(int)
        return float(np.where((at > APART) & (at < h - APART), gain[np.clip(at, 0, h - 1), column], 0).mean())

    fine = [(tilt + t, spacing + s, first + f) for t in np.arange(-4, 5) * .0003
            for s in np.arange(-.5, .51, .125) for f in np.arange(-4, 4.1, .5)]
    with ThreadPoolExecutor(workers()) as pool:
        tilt, spacing, first = fine[int(np.argmax(list(pool.map(along, fine))))]
    if abs(move + 1) >= NEARLY:
        return 0., float(tilt), float(spacing), float(first), move

    # The same lines are tried at other places on the page. Real joints show at one place only, even when each one is faint.
    def shown(start):
        teeth = np.arange(start % spacing, h, spacing)[:, None]
        best = -np.inf
        for t in np.arange(-3, 4) * .0004:
            for f in range(-3, 4):
                at = np.rint(teeth + f - (tilt + t) * middle).astype(int)
                sure = (at > APART) & (at < h - APART)
                best = max(best, float(gain[np.clip(at, 0, h - 1), column][sure].mean()))
        return best

    with ThreadPoolExecutor(workers()) as pool:
        here, *others = pool.map(shown, [first, *(first + spacing * np.arange(2, 13) / 14)])
    clear = (here - np.median(others)) / (np.std(others) + .004) if here > 0 else 0.
    return float(clear), float(tilt), float(spacing), float(first), move


def _known(image: np.ndarray, rows: np.ndarray, columns: np.ndarray, down: np.ndarray, reach: int = REACH) -> np.ndarray:
    """The pixels at these distances around each place: places x pixels x channels."""
    h, w = image.shape[:2]
    at = np.clip(rows[:, None, None] + down[None, :, None], 0, h - 1)
    across = np.clip(columns[:, None, None] + np.arange(-reach, reach + 1), 0, w - 1)
    return image[at, across].reshape(len(rows), -1, image.shape[2])


def _surprise(grey: np.ndarray, rows: np.ndarray, columns: np.ndarray, down: np.ndarray, weights) -> np.ndarray:
    known = _known(grey[..., None], rows, columns, down)[..., 0]
    usual = known.mean(1)
    return np.abs(grey[np.clip(rows, 0, len(grey) - 1), columns] - usual - (known - usual[:, None]) @ weights)


def _place(grey: np.ndarray, tilt: float, spacing: float, first: float) -> tuple[Joints, float]:
    """The exact rows, and how clearly they show there. A row is easy to foresee from those above it until a joint lies between, and
    from those below it in the same way."""
    h, w = grey.shape
    generator = np.random.default_rng(0)
    rows, columns = generator.integers(20, h - 20, 20000), generator.integers(REACH, w - REACH, 20000)
    above, below = np.arange(-REACH, 0), np.arange(1, REACH + 1)
    weights = {}
    for name, down in (("above", above), ("below", below)):
        known = _known(grey[..., None], rows, columns, down)[..., 0]
        usual = known.mean(1, keepdims=True)
        known, wanted = known - usual, grey[rows, columns] - usual[:, 0]
        same = 1 / np.sqrt((known ** 2).mean(1) + 20)           # lettering does not decide
        known, wanted = known * same[:, None], wanted * same
        weights[name] = np.linalg.solve(known.T @ known + np.eye(known.shape[1]) * 20, known.T @ wanted)
    teeth = np.arange(first, h - 3, spacing)
    columns = np.arange(REACH, w - REACH, 7)
    off = columns - w / 2
    span = np.arange(-9, 10)                                   # rows around the rough place
    base = np.rint(teeth[:, None] - tilt * off).astype(int)      # joints x columns
    maps = {}
    for name, down in (("above", above), ("below", below)):
        at = (base[..., None] + span).reshape(-1)
        error = _surprise(grey, at, np.broadcast_to(columns[None, :, None], (*base.shape, len(span))).reshape(-1), down,
                          weights[name]).reshape(*base.shape, len(span))
        maps[name] = np.minimum(error / (np.median(error, axis=-1, keepdims=True) + 1), 6)
    numbers = np.arange(len(teeth)) - (len(teeth) - 1) / 2
    joint, column = np.ogrid[:len(teeth), :len(columns)]

    def value(more_tilt, more_space, shift):
        line = teeth[:, None] + shift + more_space * numbers[:, None] - (tilt + more_tilt) * off
        at = np.rint(line).astype(int) - base + 9
        sure = (at > 2) & (at < len(span) - 3)
        at = np.clip(at, 3, len(span) - 4)
        a, b = (lambda o: maps["above"][joint, column, at + o]), (lambda o: maps["below"][joint, column, at + o])
        return float(((a(0) + a(1) - 2 * a(-1) + b(0) + b(-1) - 2 * b(1)) * sure).mean())

    options = [(t / w, s, d) for t in np.arange(-2, 2.1, .5) for s in (-.25, -.125, 0, .125, .25)
               for d in np.arange(-2, 2.1, .25)]
    with ThreadPoolExecutor(workers()) as pool:
        best = options[int(np.argmax(list(pool.map(lambda o: value(*o), options))))]
    return Joints(tuple(float(r) for r in teeth + best[2] + best[1] * numbers), tilt + best[0]), value(*best)


def find(image: np.ndarray, pattern: Pattern) -> Joints | None:
    """The joints where a row is missing, or None. They show only where the scan holds print dots."""
    if pattern.scale > 1 or not pattern.grids or min(image.shape[:2]) < 900:
        return None
    from .engine import _dot_frequency
    dots = _dot_frequency(pattern)
    points = []             # one wave for each direction: a fainter one close to it would be read as the strong one
    for g in sorted(pattern.grids, key=lambda g: -g.amplitude * g.coverage):
        if g.square and abs(g.frequency / dots - 1) < .1 and g.coverage > .3 * pattern.main.coverage:
            points += [p for p in g.points if all(min(np.hypot(p[0] - s * q[0], p[1] - s * q[1]) for s in (1, -1)) > .05
                                                  for q in points)]
    if not points:
        return None
    points = np.array(points)
    grey = image.mean(2, dtype=np.float32) * np.float32(255 / np.iinfo(image.dtype).max)
    for sideways in (False, True):
        page, waves = (np.ascontiguousarray(grey.T), points[:, ::-1]) if sideways else (grey, points)
        found = _search(page, waves)
        if found and found[0] > STANDS_OUT:
            place, _ = _place(page, *found[1:4])
            return Joints(place.rows, place.tilt, sideways)
    return None


def _learn(known: np.ndarray, wanted: np.ndarray, start=None, firm: float = .1) -> np.ndarray:
    """Weights that give the wanted pixels from the known ones, for each channel."""
    same = 1 / np.sqrt((known ** 2).mean((1, 2)) + 20)[:, None]
    out = []
    for c in range(known.shape[2]):
        x, y = known[..., c] * same, wanted[..., c] * same
        if start is not None:
            y = y - x @ start[c]
        square = x.T @ x
        square[np.diag_indices_from(square)] += firm * len(x)
        out.append(np.linalg.solve(square, x.T @ y) + (0 if start is None else start[c]))
    return np.array(out, np.float32)


AROUND = np.array([o for o in range(-REACH, REACH + 2) if o not in (0, 1)])       # rows beside the two calculated ones


def _examples(image, rows, columns):
    known = _known(image, rows, columns, AROUND)
    usual = known.mean(1, keepdims=True)
    wanted = np.stack([image[np.clip(rows + o, 0, len(image) - 1), columns] for o in (0, 1)], 1)
    return known - usual, wanted - usual, usual


def mend(image: np.ndarray, joints: Joints, tell=None) -> np.ndarray:
    """The page with the lost rows put back."""
    if joints.sideways:
        turned = mend(np.ascontiguousarray(image.transpose(1, 0, 2)), Joints(joints.rows, joints.tilt), tell)
        return np.ascontiguousarray(turned.transpose(1, 0, 2))
    h, w, channels = image.shape
    top = np.iinfo(image.dtype).max
    lines = joints.across(w)                                        # first row below each joint
    count = len(lines)
    rows = np.arange(h + count)[:, None]
    source = rows - sum((rows > line + k) for k, line in enumerate(lines))
    columns = np.arange(w)
    out = image[np.clip(source, 0, h - 1), columns]
    del source, rows

    generator = np.random.default_rng(0)
    some = generator.integers(REACH + 2, h - REACH - 4, 30000), generator.integers(REACH, w - REACH, 30000)
    tones = np.float32(255 / top)
    everywhere = _learn(*_examples(image.astype(np.float32) * tones, *some)[:2], firm=.001)
    wide = min(WIDE, w)
    starts = np.unique(np.r_[np.arange(0, w - wide, wide // 2), w - wide])
    share = (np.hanning(wide + 2)[1:-1] + 1e-3)[:, None, None]
    beside = np.r_[np.arange(-36, -REACH - 2, 2), np.arange(REACH + 3, 37, 2)]        # rows to learn from

    def piece(job):
        k, x = job
        line = lines[k, x:x + wide] + k
        first = max(int(line.min()) - 50, 0)
        x0, x1 = max(x - REACH, 0), min(x + wide + REACH, w)
        part = out[first:int(line.max()) + 52, x0:x1].astype(np.float32) * tones
        if len(part) < 100:                                          # at the edge of the page
            part = np.pad(part, ((0, 100 - len(part)), (0, 0), (0, 0)), mode="edge")
        whole = lines[k, x0:x1] + k - first                          # the lost rows are not known yet
        at = np.arange(x1 - x0)
        ends = [part[np.clip(whole + o, 0, len(part) - 1), at] for o in (-1, 2)]
        for o in (0, 1):
            part[np.clip(whole + o, 0, len(part) - 1), at] = (ends[0] * (2 - o) + ends[1] * (o + 1)) / 3
        line, across = line - first, np.arange(x - x0, x - x0 + wide)
        there = (line + beside[:, None]).ravel()
        inside = (there > REACH) & (there < len(part) - REACH - 2)
        examples = _examples(part, there[inside], np.tile(across, len(beside))[inside])[:2]
        known, _, usual = _examples(part, line, across)
        return examples, known, usual

    weight = np.zeros((w, 1, 1), np.float32)
    for x in starts:
        weight[x:x + wide] += share
    work = [(k, x) for k in range(count) for x in starts]
    from . import card
    total = card.attempt(card.lost_rows, out, lines, work, wide, beside, everywhere, share[:, 0, 0], tones, tell)
    if total is None:
        total = np.zeros((count, w, 2, channels), np.float32)
        ahead = 2 * workers()
        with ThreadPoolExecutor(workers()) as pool:
            for n in range(0, len(work), ahead):
                for (k, x), (examples, known, usual) in zip(work[n:n + ahead], pool.map(piece, work[n:n + ahead])):
                    weights = _learn(*examples, everywhere)          # matrix products: outside the pool
                    made = np.stack([known[..., c] @ weights[c] for c in range(channels)], 2) + usual
                    total[k, x:x + wide] += made * share
                if tell:
                    tell(min(1.0, (n + ahead) / len(work)))
    made = np.clip(total / weight / tones + .5, 0, top).astype(image.dtype)
    for k, line in enumerate(lines):
        for o in (0, 1):
            inside = (line + k + o >= 0) & (line + k + o < h + count)
            out[(line + k + o)[inside], columns[inside]] = made[k, inside, o]
    return out

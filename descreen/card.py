"""The heavy steps of the filter on the graphics card.

The same formulas as in engine.apply_filter and mixtures.measure, only for many blocks at a
time. Without a usable card, or when its memory runs out, the processor does the work.
"""
from __future__ import annotations

import sys
from importlib.util import find_spec
from threading import Thread

import numpy as np

from . import joints, mixtures

NEEDS = 1.5e9        # bytes of free memory on the card
SAMPLES = 8          # places on the page, measured together
ROWS = 24            # pieces of lost rows, calculated together
used = False         # whether the last step ran on the card


def device():
    """The graphics card, or None."""
    if "torch" not in sys.modules and find_spec("torch") is None:
        return None
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > NEEDS:
            return torch.device("cuda")
    except (ImportError, OSError, RuntimeError):         # a damaged installation or a missing driver
        pass
    return None


def wake():
    """Gets the card ready in the background; PyTorch takes a few seconds to start."""
    def start():
        card = device()
        if card is not None:
            import torch
            torch.fft.irfft2(torch.fft.rfft2(torch.zeros(64, 64, device=card)))
    Thread(target=start, daemon=True).start()


def attempt(work, *arguments):
    """The result of work(device, ...), or None if there is no card or it has too little memory."""
    global used
    used = False
    card = device()
    if card is None:
        return None
    import torch
    try:
        with torch.inference_mode():
            done = work(card, *arguments)
        used = True
        return done
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        if card.type == "cuda":
            torch.cuda.empty_cache()         # Reverse print and other programs may need the room


class Reader(mixtures.Reader):
    """The reader for a stack of blocks: every spectrum is (block, channel, frequency, frequency)."""

    def __init__(self, found, size, device):
        import torch
        super().__init__(found, size)
        self.torch, self.device, self.kept = torch, device, {}
        self.tones = self.put(mixtures.TONES)

    def put(self, array):
        return self.torch.as_tensor(np.ascontiguousarray(array), device=self.device)

    def once(self, key, make):
        if key not in self.kept:
            made = make()
            self.kept[key] = tuple(map(self.put, made)) if isinstance(made, tuple) else self.put(made)
        return self.kept[key]

    def window(self, kx, ky, u, v, width):
        return self.once(("window", kx, ky, u, v, width), lambda: self._window(kx, ky, u, v, width))

    def read(self, spectrum, kx, ky, u, v, width):
        rows, cols, other = self.once(("where", kx, ky), lambda: self._where(kx, ky))
        part = spectrum[..., rows, cols]
        part = self.torch.where(other, part.conj(), part) * self.window(kx, ky, u, v, width)
        return self.torch.fft.ifft2(part) / self.step ** 2

    def seen_from(self, group, wave):
        fft = self.torch.fft
        return fft.ifft2(fft.fft2(wave) * self.window(*self.place(group), group.u, group.v, self.follow))

    def write(self, spectrum, wave, kx, ky):
        def where():
            n = self.size
            rows, cols = (ky + self.offsets) % n, (kx + self.offsets) % n
            keep, back = np.flatnonzero(cols <= n // 2), np.flatnonzero(-cols % n <= n // 2)
            return rows[:, None], cols[keep][None], keep, (-rows % n)[:, None], (-cols % n)[back][None], back
        rows, cols, keep, rows_back, cols_back, back = self.once(("write", kx, ky), where)
        part = self.torch.fft.fft2(wave) * self.step ** 2
        spectrum[..., rows, cols] -= part[..., keep]
        spectrum[..., rows_back, cols_back] -= part[..., back].conj()

    def shift(self, off):
        def make():
            line = np.arange(self.small) * self.step / self.size
            down, across = (np.exp(2j * np.pi * o * line).astype(np.complex64) for o in (off[1], off[0]))
            return down[:, None] * across
        return self.once(("shift", *off), make)

    def between(self, tone):
        """Which entry of TONES lies below a tone, and how far the tone is on the way to the next one."""
        low = (self.torch.searchsorted(self.tones, tone.contiguous(), right=True) - 1).clamp(0, len(self.tones) - 2)
        return low, (tone - self.tones[low]) / (self.tones[low + 1] - self.tones[low])

    def hats(self, tone):
        """Share of each entry of TONES in a tone, along a new dimension before the last."""
        low, part = self.between(tone)
        steps = self.torch.arange(len(self.tones), device=self.device)[:, None]
        return (1 - ((low + part)[..., None, :] - steps).abs()).clamp(0, 1)


def _picture(torch, image, device):
    """Channel, row, column."""
    if image.dtype != np.uint8:
        image = image.astype(np.int32)           # PyTorch can hardly work with 16-bit whole numbers
    image = np.require(image, requirements="CW")           # PyTorch complains about read-only pictures
    return torch.as_tensor(image, device=device).permute(2, 0, 1)


def measure(device, found, image, result, places, size, inner) -> dict:
    """The sums that mixtures.measure needs for its fits, for each channel and group."""
    import torch
    reader = Reader(found, size, device)
    top = float(np.iinfo(image.dtype).max)
    channels = image.shape[2]
    scan = _picture(torch, image, device)
    made = scan if result is image else _picture(torch, result, device)
    total = {}

    def spectra(picture, some):
        return torch.fft.rfft2(torch.stack([picture[:, y:y + size, x:x + size] for y, x in some]).float() / top)

    for start in range(0, len(places), SAMPLES):
        some = places[start:start + SAMPLES]
        spectrum = spectra(scan, some)
        seen = spectrum if made is scan else spectra(made, some)
        tone, groups = reader.expected(spectrum)

        def lined_up(wave):          # channel, place, pixel
            return wave[..., inner, inner].transpose(0, 1).flatten(2)
        shares = mixtures.beside(reader.hats(lined_up(tone)))
        for n, (group, waves) in enumerate(zip(found.groups, groups)):
            real = lined_up(reader.read(seen, *reader.place(group), group.u, group.v, reader.follow))
            weight = 1 / (real.abs() + .004)
            waves = torch.stack([lined_up(reader.seen_from(group, wave)) * weight for wave in waves], 2)
            # Place by place: the card multiplies many small tables far faster than one long one.
            new = [part.sum(1) for part in mixtures.sums(shares, waves, real * weight, torch.cat)]
            total[n] = [a + b for a, b in zip(total[n], new)] if n in total else list(new)
    total = {n: [a.cpu().numpy() for a in sums] for n, sums in total.items()}
    return {(c, n): [a[c] for a in sums] for n, sums in total.items() for c in range(channels)}


def subtract(reader, spectrum, target, strengths):
    """strengths: for each group and mixture its strength and the step to the next tone, one channel after
    the other, or None if it is zero everywhere."""
    tone, groups = reader.expected(spectrum)
    low, part = reader.between(tone)
    low = low + len(reader.tones) * reader.torch.arange(tone.shape[1], device=reader.device)[:, None, None]
    for group, waves, curves in zip(reader.found.groups, groups, strengths):
        total = 0
        for curve, wave in zip(curves, waves):
            if curve is not None:
                total = total + (curve[0][low] + part * curve[1][low]) * wave
        if curves.count(None) < len(curves):
            reader.write(target, total, *reader.place(group))


def apply_filter(device, image, chosen, scan, size, pad, response, softer, grey, rows_of, progress):
    """engine.apply_filter for all channels of a block at a time."""
    import torch
    h, w, channels = image.shape
    step = size - 2 * pad
    top = float(np.iinfo(image.dtype).max)
    share = min(chosen.strength, 1.0)
    picture = _picture(torch, image, device)
    dotted = None if scan is None else _picture(torch, scan, device)
    put = lambda array: torch.as_tensor(np.ascontiguousarray(array), device=device)
    response = put(response)
    if softer is not None:
        softer, grey = put(softer), put(grey).view(1, 3, 1, 1)
    if chosen.mixtures:
        reader = Reader(chosen.mixtures, size, device)

        def curve(strength):         # channel x tone
            steps = np.diff(strength, axis=1, append=strength[:, -1:])
            return tuple(put((share * a).astype(np.complex64).ravel()) for a in (strength, steps)) if strength.any() else None
        strengths = [[curve(mixture) for mixture in s.reshape(channels, len(g.mixtures), -1).transpose(1, 0, 2)]
                     for g, s in zip(chosen.mixtures.groups, chosen.mixtures.strengths)]
    down = {y: put(rows_of(y, h))[:, None] for y in range(0, h, step)}
    across = {x: put(rows_of(x, w))[None] for x in range(0, w, step)}
    places = [(y, x) for y in down for x in across]
    out = torch.empty_like(picture)

    def spectra(picture, some):
        return torch.fft.rfft2(torch.stack([picture[:, down[y], across[x]] for y, x in some]).float() / top)

    # One block at a time is as fast as several, and several do not fit beside other programs: Windows
    # then moves them to the main memory without a word, which takes ten times as long.
    for number, place in enumerate(places, 1):
        some = [place]
        parts = spectra(picture, some)
        if chosen.mixtures:
            subtract(reader, parts if dotted is None else spectra(dotted, some), parts, strengths)
        if softer is not None:
            middle = (parts * grey).sum(1, keepdim=True)
            parts = middle + (parts - middle) * softer
        parts = torch.fft.irfft2(parts * response, s=(size, size)) * top
        parts = (parts[..., pad:pad + step, pad:pad + step] + 0.5).clamp(0, top).to(out.dtype)
        for (y, x), part in zip(some, parts):
            target = out[:, y:y + step, x:x + step]
            target[...] = part[:, :target.shape[1], :target.shape[2]]
        if progress:
            progress(number / len(places))
    return out.permute(1, 2, 0).cpu().numpy().astype(image.dtype)


def lost_rows(device, page, lines, work, wide, beside, everywhere, share, tones, tell):
    """The heavy part of joints.mend: joint x column x (lost row, the one below) x channel, each piece
    times its `share`. `page` already has room for the lost rows."""
    import torch
    put = lambda array, kind=None: torch.as_tensor(np.ascontiguousarray(array), dtype=kind, device=device)
    h, w, channels = page.shape
    reach = joints.REACH
    page = _picture(torch, page, device).float() * float(tones)
    columns = torch.arange(w, device=device)
    where = put(lines + np.arange(len(lines))[:, None], torch.long)         # of the lost rows
    row = lambda at: at.clamp(0, h - 1)
    ends = [page[:, row(where + o), columns] for o in (-1, 2)]
    for o in (0, 1):                                                        # they are not known yet
        inside = (where + o >= 0) & (where + o < h)
        page[:, (where + o)[inside], columns.expand_as(where)[inside]] = ((ends[0] * (2 - o) + ends[1] * (o + 1)) / 3)[:, inside]
    around, across = put(joints.AROUND), torch.arange(-reach, reach + 1, device=device)
    start, share = put(everywhere), put(share, torch.float32)[:, None, None]      # channel, known pixel, wanted pixel
    beside = put(beside)
    total = torch.zeros(len(lines), w, 2, channels, device=device)

    def known(rows, cols):           # channel, piece, place, known pixel
        found = page[:, row(rows[..., None, None] + around[:, None]), (cols[..., None, None] + across).clamp(0, w - 1)].flatten(-2)
        usual = found.mean(-1, keepdim=True)
        return found - usual, usual

    for first in range(0, len(work), ROWS):
        some = work[first:first + ROWS]
        joint, left = (put(np.array(part)) for part in zip(*some))
        cols = left[:, None] + torch.arange(wide, device=device)            # piece, column
        line = where[joint[:, None], cols]
        rows = (line[:, None] + beside[:, None]).flatten(1)                 # piece, place
        there = cols[:, None].expand(-1, len(beside), -1).flatten(1)
        x, usual = known(rows, there)
        y = torch.stack([page[:, row(rows + o), there] for o in (0, 1)], -1) - usual
        inside = ((rows > reach) & (rows < h - reach - 2)).float()
        same = inside / ((x ** 2).mean((0, 3)) + 20).sqrt()                 # lettering does not decide
        x, y = x * same[..., None], y * same[..., None]
        square = x.mT @ x
        square.diagonal(dim1=-2, dim2=-1).add_(.1 * inside.sum(1)[:, None])
        start_here = start[:, None]
        weights = torch.linalg.solve(square, x.mT @ (y - x @ start_here)) + start_here
        near, usual = known(line, cols)
        made = ((near @ weights + usual).permute(1, 2, 3, 0) * share)       # piece, column, row, channel
        total.index_put_((joint[:, None].expand_as(cols), cols), made, accumulate=True)
        if tell:
            tell(min(1.0, (first + ROWS) / len(work)))
    return total.cpu().numpy()

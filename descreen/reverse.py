"""Reverse print: run the printing process backwards.

A digital picture becomes a print by comparing the amount of each ink with a repeating
grid of thresholds; ink lands where the amount is higher. The scanner then blurs and
samples those dots. Here that chain is a formula, and the picture is found whose
simulated print and scan matches the real scan.

Rule: one model with the same settings for every pixel, from first to last. There are no
masks, no edge detection and no special areas.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter

from . import engine, grain, patterns
from .patterns import Pattern

KINDS = (patterns.SINGLE, patterns.ROSETTE, patterns.UNDERSAMPLED, patterns.SOFTENED)
C, M, Y, K = range(4)
# How the solid inks look in a scan, 0..1 (sRGB); fitted to each scan afterwards.
INKS = np.array([[.05, .62, .86], [.84, .10, .45], [.97, .88, .10], [.14, .13, .13]])
LUMA = np.array([.299, .587, .114])
SMOOTH = 0.3       # weight of the smoothness of the picture
BLOCK, EDGE = 448, 32              # size of a piece on the processor, and how far neighbours reach into each other
LARGE, NEEDS = 1088, 2100          # a graphics card is fastest with large pieces; bytes of its memory for each pixel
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


def _smooth(torch, x, size: float):
    """The same as scipy's gaussian_filter for a stack of planes (N x H x W), on any device."""
    reach = int(4 * size + .5)
    at = torch.arange(-reach, reach + 1, device=x.device, dtype=torch.float64)
    k = torch.exp(-at * at / 2 / size ** 2)
    k = (k / k.sum()).float()
    x = x[:, None]
    for side, shape in ((2, (1, 1, -1, 1)), (3, (1, 1, 1, -1))):
        n = x.shape[side]
        mirrored = torch.arange(-reach, n + reach, device=x.device) % (2 * n)
        x = x.index_select(side, torch.minimum(mirrored, 2 * n - 1 - mirrored))
        x = torch.nn.functional.conv2d(x, k.view(shape))
    return x[:, 0]


def thresholds(torch, part, screens: list[Screen], frequency: float) -> list[tuple]:
    """The grid of thresholds of each ink for `part` (H x W x 3), read from where its dots really are."""
    h, w = part.shape[:2]
    y, x = (torch.arange(n, device=part.device, dtype=torch.float32) for n in (h, w))
    fine_y, fine_x = (((torch.arange(n * SPLIT, device=part.device) + .5) / SPLIT - .5) for n in (h, w))
    spread = torch.tensor(SPREAD, device=part.device)
    near, far = 4.0 / frequency, 16.0 / frequency

    def turning(across, down, sign):
        """A wave as its two halves, real and imaginary."""
        turn = sign * 2 * np.pi * (down[:, None] + across[None])
        return torch.cos(turn), torch.sin(turn)

    out = []
    for screen in screens:
        dark = 1 - part @ torch.tensor(screen.weights, dtype=torch.float32, device=part.device)
        dark = dark - _smooth(torch, dark[None], 2 / frequency)[0]
        wave = 0
        for u, v in screen.peaks:
            turn = dark * torch.stack(turning(u * x, v * y, -1))
            # Where an ink is absent, its surroundings count.
            seen = _smooth(torch, turn, near) + .15 * _smooth(torch, turn, far)
            seen = torch.nn.functional.interpolate(seen[None], scale_factor=SPLIT, mode="bilinear", align_corners=False)[0]
            size = torch.hypot(seen[0], seen[1]).clamp_min(1e-9)
            real, imaginary = turning(u * fine_x, v * fine_y, 1)
            wave = wave + (seen[0] * real - seen[1] * imaginary) / size
        at = (wave / 4 + .5).clamp(0, 1) * 4095.99
        low = at.long()
        grid = 1 - (spread[low] + (at - low) * (spread[low + 1] - spread[low]))
        out.append((screen.ink, grid[None, None]))
    return out


@cache
def _formulas(torch):
    """The formulas that every step needs, each with its slope written out. PyTorch finds the same slopes
    by itself, but passes over the memory several times as often."""
    F, Function = torch.nn.functional, torch.autograd.Function

    class Dots(Function):
        """sigmoid(log(expm1(c / soft)) - log(-expm1((c - 1) / soft)) - grid / soft)"""
        @staticmethod
        def forward(ctx, c, grid, soft):
            a, b = torch.expm1(c / soft), (c - 1).div_(soft).expm1_().neg_()
            dots = a / torch.addcmul(a, b, torch.exp(grid / soft))
            ctx.save_for_backward(a, b, dots)
            ctx.soft = soft
            return dots

        @staticmethod
        def backward(ctx, slope):
            a, b, dots = ctx.saved_tensors
            return (1 / a).add_(1 / b).mul_(dots).mul_(1 - dots).mul_(slope).div_(ctx.soft), None, None

    class Light(Function):
        """What the inks leave of the light of the paper, averaged over squares of `split` points."""
        @staticmethod
        def forward(ctx, paper, absorb, split, *amounts):
            light, one = paper, paper.new_ones(())
            for a, share in zip(amounts, absorb):
                light = light * torch.addcmul(one, a, share.view(1, 3, 1, 1), value=-1)
            ctx.save_for_backward(light, absorb, *amounts)
            ctx.split = split
            return F.avg_pool2d(light, split) if split > 1 else light

        @staticmethod
        def backward(ctx, slope):
            light, absorb, *amounts = ctx.saved_tensors
            if ctx.split > 1:
                slope = F.interpolate(slope / ctx.split ** 2, scale_factor=ctx.split, mode="nearest")
            slope = slope * light
            return None, None, None, *((slope / (a - 1 / share.view(1, 3, 1, 1))).sum(1, keepdim=True)
                                       for a, share in zip(amounts, absorb))

    def gather(slope):
        """Slopes at the points between the pixels, brought back to the pixels."""
        n, share = slope.shape[1], slope.new_tensor([.25, .75, .75, .25])
        slope = F.pad(slope, (1, 1, 1, 1), mode="replicate")
        slope = F.conv2d(slope, share.view(1, 1, 1, 4).expand(n, 1, 1, 4), stride=(1, 2), groups=n)
        return F.conv2d(slope, share.view(1, 1, 4, 1).expand(n, 1, 4, 1), stride=(2, 1), groups=n)

    class Finer(Function):
        """Twice as many points each way, with even steps between the pixels."""
        @staticmethod
        def forward(ctx, x):
            return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        @staticmethod
        def backward(ctx, slope):
            return gather(slope)

    class Encode(Function):
        @staticmethod
        def forward(ctx, light):
            straight, power = light < .0031308, light.clamp_min(1e-6).pow_(1 / 2.4).mul_(1.055)
            ctx.save_for_backward(light, power, straight)
            return torch.where(straight, light * 12.92, power - .055)

        @staticmethod
        def backward(ctx, slope):
            light, power, straight = ctx.saved_tensors
            return torch.where(straight, 12.92, power / light / 2.4).mul_(slope)

    class Decode(Function):
        @staticmethod
        def forward(ctx, v):
            straight, base = v < .04045, v.clamp_min(0).add_(.055).div_(1.055)
            power = base ** 1.4
            ctx.save_for_backward(power, straight)
            return torch.where(straight, v / 12.92, power * base)

        @staticmethod
        def backward(ctx, slope):
            power, straight = ctx.saved_tensors
            return torch.where(straight, 1 / 12.92, power * (2.4 / 1.055)).mul_(slope)

    class Roughness(Function):
        """How much the picture bends: down, across and diagonally."""
        @staticmethod
        def forward(ctx, x):
            slope, total = torch.zeros_like(x), 0
            for side in (-2, -1):
                n = x.shape[side]
                first, middle, last = (slice(0, n - 2), slice(1, n - 1), slice(2, n))
                part = (lambda t, at: t[..., at, :]) if side == -2 else (lambda t, at: t[..., at])
                bend = (part(x, last) + part(x, first)).sub_(part(x, middle), alpha=2)
                total = total + (bend * bend).mean()
                bend.mul_(2 / bend.numel())
                part(slope, first).add_(bend)
                part(slope, last).add_(bend)
                part(slope, middle).sub_(bend, alpha=2)
            bend = x[..., 1:, 1:] - x[..., 1:, :-1]
            bend.sub_(x[..., :-1, 1:]).add_(x[..., :-1, :-1])
            total = total + 2 * (bend * bend).mean()
            bend.mul_(4 / bend.numel())
            slope[..., 1:, 1:].add_(bend)
            slope[..., :-1, :-1].add_(bend)
            slope[..., 1:, :-1].sub_(bend)
            slope[..., :-1, 1:].sub_(bend)
            ctx.save_for_backward(slope)
            return total

        @staticmethod
        def backward(ctx, by):
            return ctx.saved_tensors[0] * by

    return SimpleNamespace(**{f.__name__.lower(): f.apply for f in (Dots, Light, Finer, Encode, Decode, Roughness)},
                           gather=gather)


# The part of the chain at the drawn points: ink amounts between the pixels, dots, light through the inks.
# It is what Printer.scan does without it, step by step, but a card does it here in one go for each point,
# instead of passing over its memory for every sign in the formula. `leave` also gives the slopes.
PROGRAM = """
#define HERE __device__ __forceinline__
HERE float between(const float* c, int x, int y, int w, int h) {
    int x0 = x / 2, y0 = y / 2, x1 = x & 1 ? x0 + 1 : x0 - 1, y1 = y & 1 ? y0 + 1 : y0 - 1;
    x1 = x1 < 0 ? 0 : x1 >= w ? w - 1 : x1;
    y1 = y1 < 0 ? 0 : y1 >= h ? h - 1 : y1;
    return .75f * (.75f * c[y0 * w + x0] + .25f * c[y0 * w + x1]) + .25f * (.75f * c[y1 * w + x0] + .25f * c[y1 * w + x1]);
}
// The share a[i] of the paper that each ink covers at a point. With slopes: by the amount, and by how clearly the dots show.
HERE void cover(const float* c, const float* grid, const float* shown, const int* inks, int grids, float soft,
                int x, int y, int w, int h, float* a, float* by_amount, float* by_shown) {
    long at = (long)y * 2 * w + x, points = 4L * w * h;
    const float least = 1e-4f, most = 1 - 1e-4f;
    for (int i = 0; i < 4; i++) {
        float v = between(c + (long)i * w * h, x, y, w, h);
        by_amount[i] = v >= least && v <= most;
        a[i] = v < least ? least : v > most ? most : v;
    }
    for (int n = 0; n < grids; n++) {
        int i = inks[n];
        float v = a[i], p = expm1f(v / soft), q = -expm1f((v - 1) / soft);
        float dots = p / (p + q * expf(grid[n * points + at] / soft)), clear = shown[n * points + at];
        by_shown[n] = dots - v;
        by_amount[i] *= 1 - clear + clear * (1 / p + 1 / q) * dots * (1 - dots) / soft;
        a[i] = v + clear * (dots - v);
    }
}
extern "C" __global__ void draw(const float* c, const float* grid, const float* shown, const int* inks, const float* colours,
                                float* out, int grids, int w, int h, double soft) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float sum[3] = {0, 0, 0}, a[4], d[4], s[4];
    for (int k = 0; k < 4; k++) {
        cover(c, grid, shown, inks, grids, (float)soft, 2 * x + (k & 1), 2 * y + (k >> 1), w, h, a, d, s);
        for (int j = 0; j < 3; j++) {
            float light = colours[j];
            for (int i = 0; i < 4; i++) light *= 1 - a[i] * colours[3 + 3 * i + j];
            sum[j] += light;
        }
    }
    for (int j = 0; j < 3; j++) out[((long)j * h + y) * w + x] = sum[j] / 4;
}
extern "C" __global__ void leave(const float* c, const float* grid, const float* shown, const int* inks, const float* colours,
                                 const float* slope, float* by_c, float* by_clear, int grids, int w, int h, double soft) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 2 * w || y >= 2 * h) return;
    float a[4], d[4], s[4], by_a[4] = {0, 0, 0, 0};
    cover(c, grid, shown, inks, grids, (float)soft, x, y, w, h, a, d, s);
    for (int j = 0; j < 3; j++) {
        float light = colours[j] * slope[((long)j * h + y / 2) * w + x / 2] / 4;
        for (int i = 0; i < 4; i++) light *= 1 - a[i] * colours[3 + 3 * i + j];
        for (int i = 0; i < 4; i++) by_a[i] -= light * colours[3 + 3 * i + j] / (1 - a[i] * colours[3 + 3 * i + j]);
    }
    long at = (long)y * 2 * w + x, points = 4L * w * h;
    for (int n = 0; n < grids; n++) by_clear[n * points + at] = by_a[inks[n]] * s[n];
    for (int i = 0; i < 4; i++) by_c[i * points + at] = by_a[i] * d[i];
}
"""


@cache
def _program(torch):
    """PROGRAM, ready for the graphics card, or None where this PyTorch or card cannot take it."""
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils import cpp_extension
        home = cpp_extension.CUDA_HOME
        cpp_extension.CUDA_HOME = home or str(Path(torch.__file__).parent)   # no installed CUDA is needed, but PyTorch asks
        try:
            draw, leave = (torch.cuda._compile_kernel(PROGRAM, name) for name in ("draw", "leave"))
        finally:
            cpp_extension.CUDA_HOME = home
    except Exception:            # an inner part of PyTorch, which may change; the long way gives the same picture
        return None

    def run(kernel, w, h, *arguments):
        kernel(grid=(-(-w // 16), -(-h // 16), 1), block=(16, 16, 1), args=list(arguments))
    return _printed(torch, run, draw, leave)


def _printed(torch, run, draw, leave):
    class Printed(torch.autograd.Function):
        """Light of the paper for each pixel from ink amounts and from how clearly the dots show."""
        @staticmethod
        def forward(ctx, c, shown, grid, inks, colours, soft):
            h, w = c.shape[2:]
            c, shown = c.contiguous(), shown.contiguous()
            ctx.save_for_backward(c, shown, grid, inks, colours)
            ctx.soft = float(soft)
            out = torch.empty(1, 3, h, w, device=c.device)
            run(draw, w, h, c, grid, shown, inks, colours, out, len(inks), w, h, ctx.soft)
            return out

        @staticmethod
        def backward(ctx, slope):
            c, shown, grid, inks, colours = ctx.saved_tensors
            h, w = c.shape[2:]
            by_c, by_shown = torch.empty(1, 4, 2 * h, 2 * w, device=c.device), torch.empty_like(shown)
            run(leave, 2 * w, 2 * h, c, grid, shown, inks, colours, slope.contiguous(), by_c, by_shown,
                len(inks), w, h, ctx.soft)
            return _formulas(torch).gather(by_c), by_shown, None, None, None, None
    return Printed.apply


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
        self.sheet = self.stack = None      # colours and grids as PROGRAM takes them
        self.fixed_lens = None       # plain numbers once learned: no waiting for the graphics card
        self.luma = torch.tensor(LUMA, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.fast = _formulas(torch)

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
        return self.fast.encode(light)

    def decode(self, v):
        return self.fast.decode(v)

    def enlarge(self, x, shape):
        """Even steps between a few cells: the same as F.interpolate, whose slope is slow on graphics cards."""
        sides = []
        for cells, points in zip(x.shape[2:], shape):
            if (cells, points) not in self.kernels:
                at = ((self.torch.arange(points, device=self.device) + .5) * cells / points - .5).clamp(0, cells - 1)
                away = (at[:, None] - self.torch.arange(cells, device=self.device)).abs()
                self.kernels[cells, points] = (1 - away).clamp_min(0)
            sides.append(self.kernels[cells, points])
        return sides[0] @ x @ sides[1].T

    def colour(self, amounts, split=1):
        """Light from paper under layers of ink, averaged over squares of `split` points.
        Ink on black is hardly darker than black alone."""
        black = self.torch.sigmoid(self.black).view(1, 3, 1, 1)
        if self.fixed_lens:          # nothing is learned about the inks any more
            paper = self.torch.sigmoid(self.paper).view(1, 3, 1, 1)
            return black + (1 - black) * self.fast.light(paper, self.torch.sigmoid(self.inks), split, *amounts)
        absorb = self.torch.sigmoid(self.inks)
        light = self.torch.sigmoid(self.paper).view(1, 3, 1, 1)
        for i in range(4):
            light = light * (1 - amounts[i] * absorb[i].view(1, 3, 1, 1))
        light = black + (1 - black) * light
        return self.F.avg_pool2d(light, split) if split > 1 else light

    def cover(self, c, grids, soft, shown):
        """The share of the paper that each ink covers at the drawn points."""
        amounts = list(self.fast.finer(c).clamp(1e-4, 1 - 1e-4).split(1, 1))
        for n, (ink, grid) in enumerate(grids):
            dots = self.fast.dots(amounts[ink], grid, soft)
            amounts[ink] = dots if shown is None else self.torch.lerp(amounts[ink], dots, shown[:, n:n + 1])
        return amounts

    def scan(self, c, grids, soft, shown=None):
        """Dots with slightly soft edges that cover exactly the share c, then the scanner.

        `shown` says how clearly the dots of each grid stand out: 1 for sharp dots, 0 for an even tint.
        """
        torch = self.torch
        points = [SPLIT * n for n in c.shape[2:]]
        if shown is not None:
            shown = self.enlarge(torch.sigmoid(shown), points)
        printed = _program(torch) if shown is not None and len(c) == 1 and self.fixed_lens else None
        if printed:
            if self.sheet is None:
                self.sheet = torch.cat([torch.sigmoid(self.paper)[None], torch.sigmoid(self.inks)]).contiguous()
            if self.stack is None or self.stack[0] is not grids:
                self.stack = (grids, torch.cat([grid for _, grid in grids], 1).contiguous(),
                              torch.tensor([ink for ink, _ in grids], dtype=torch.int32, device=self.device))
            black = torch.sigmoid(self.black).view(1, 3, 1, 1)
            light = black + (1 - black) * printed(c, shown, *self.stack[1:], self.sheet, soft)
        else:
            light = self.colour(self.cover(c, grids, soft, shown), SPLIT)
        spread, sharp = self.fixed_lens or (self.lens[0].clamp(.3, 2), self.lens[1].clamp(0, 3))
        seen = self.encode(self.blur(light, spread))
        return seen + sharp * (seen - self.blur(seen, 1.0))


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
        flat = printer.colour(c.split(1, 1))
        rough = printer.fast.roughness
        loss = smooth * scale * rough(c) + SMOOTH_COLOUR * scale * smooth / SMOOTH * rough(printer.encode(flat))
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
        return printer.encode(printer.colour(c.split(1, 1)))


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
    batch = torch.tensor(np.stack(parts), dtype=torch.float32, device=device)
    each = [thresholds(torch, part, candidates[0], frequency) for part in batch]
    grids = [(ink, torch.cat([one[n][1] for one in each])) for n, (ink, _) in enumerate(each[0])]
    batch = batch.permute(0, 3, 1, 2)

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


def handles(pattern: Pattern, force: bool = False) -> bool:
    """Whether the scan has print dots to reverse."""
    return bool(pattern.main) and (pattern.kind in KINDS or (force and pattern.kind in engine.FORCED))


def prepare(small: np.ndarray, pattern: Pattern, steps: int, check=None):
    """Everything that is decided once for the page: the dot grids, inks, paper and scanner."""
    torch = _torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidates = find_screens(small, pattern)
    whole = small.repeat(3, 2) if small.shape[2] == 1 else small
    if small.shape[2] == 1:
        candidates = [[replace(s, weights=np.ones(3) / 3) for s in c] for c in candidates]
    no_dot_colour = max(np.abs(s.weights - s.weights.mean()).max() for s in candidates[0]) < .06
    printer, screens = _calibrate(torch, device, pattern.main.frequency, whole, candidates, no_dot_colour, steps,
                                  check or (lambda done: None))
    return printer, screens, whole


def process(image: np.ndarray, pattern: Pattern, settings: engine.Settings = engine.Settings(),
            force: bool = False, progress=None, steps: int = 240) -> np.ndarray:
    """Reverse the print of a complete scan. A scan without a dot grid is returned as the same object."""
    torch = _torch()
    try:
        return _process(image, pattern, settings, force, progress, steps, LARGE if torch.cuda.is_available() else BLOCK)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError("The graphics card has too little free memory. Close other programs that use it "
                           "and try again.") from error


def _roomy(torch, part) -> bool:
    """Whether the card has room to solve this piece. Windows would otherwise use the far slower main memory."""
    if part.device.type != "cuda":
        return True
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return free > NEEDS * part.shape[2] * part.shape[3]


def _solve_piece(printer, part, grids, steps, smooth, check):
    """Solves one piece, in halves while other programs leave too little memory on the card."""
    torch = printer.torch
    side = 2 if part.shape[2] >= part.shape[3] else 3
    middle = part.shape[side] // 2
    small = middle < 128
    if small or _roomy(torch, part):
        try:
            return solve(printer, part, grids, steps, smooth, check=check)
        except torch.cuda.OutOfMemoryError:
            if small:
                raise
    torch.cuda.empty_cache()          # after the error is forgotten, for it holds on to the memory
    halves = []
    for n, (first, size) in enumerate(((0, middle + EDGE), (middle - EDGE, part.shape[side] - middle + EDGE))):
        halves.append(_solve_piece(printer, part.narrow(side, first, size),
                                   [(ink, grid.narrow(side, first * SPLIT, size * SPLIT)) for ink, grid in grids],
                                   steps, smooth, lambda done: check((n + done) / 2)))
    ramp = torch.tensor(_ramp(4 * EDGE)[:2 * EDGE], device=part.device)     # how much the second half counts where both are
    ramp = ramp.view(1, 1, -1, 1) if side == 2 else ramp.view(1, 1, 1, -1)
    one, two = halves
    both = torch.lerp(one.narrow(side, middle - EDGE, 2 * EDGE), two.narrow(side, 0, 2 * EDGE), ramp)
    return torch.cat([one.narrow(side, 0, middle - EDGE), both,
                      two.narrow(side, 2 * EDGE, two.shape[side] - 2 * EDGE)], side)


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
    chosen, usual = engine.filtered(image, pattern, settings.strength, force)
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

    printer, screens, whole = prepare(small, grids, steps, lambda d: tell(.05 + .1 * d))
    full = np.pad(whole, ((EDGE, EDGE + rows), (EDGE, EDGE + columns), (0, 0)), mode="symmetric")
    out = np.zeros_like(full)
    weight = np.zeros(full.shape[:2] + (1,), np.float32)
    for n, (y, x) in enumerate(places):
        part = torch.tensor(full[y:y + tall, x:x + wide], device=printer.device)
        waves = thresholds(torch, part, screens, grids.main.frequency)
        got = _solve_piece(printer, part.permute(2, 0, 1)[None], waves, steps, smooth,
                           lambda d: tell(.15 + .82 * (n + d) / len(places)))
        out[y:y + tall, x:x + wide] += got[0].permute(1, 2, 0).cpu().numpy() * share
        weight[y:y + tall, x:x + wide] += share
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
    out = engine._without_lines(out, image, pattern, settings.strength)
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

"""Optional AI modes: two free models that run on this computer and were trained to take print dots away.

Unlike the filter, a model reacts to what is pictured, so it may lose or invent fine detail. That is why
these are modes of their own. Nothing here runs or is downloaded before such a mode is started. The scan
never leaves the computer.
"""
from __future__ import annotations

import hashlib
import http.client
import os
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from . import engine, places, reverse
from .patterns import Pattern


@dataclass(frozen=True)
class Model:
    title: str
    url: str
    sha256: str
    megabytes: int
    scale: int          # how many times larger its result is than the scan
    dots: float         # the scan is reduced until its dots are this many pixels apart; finer ones stay
    colour: bool        # False: only brightness is taken from it, colour from the filter
    margin: int         # pixels around a tile that are worked out and thrown away, so that no seams show


# Both are licensed CC BY 4.0. Names and authors have to stay.
MODELS = {
    "bendel": Model("1x-Bendel-Halftone by Bendel",
                    "https://drive.google.com/uc?export=download&confirm=1&id=1vR_tvWNi8jXhXdmgW5xvWsQp0pXN3ge-",
                    "434375d4aa6cdaafd5bbe2255409543f6d93b95d6ae8e2fd7fe68ab09f8addd7", 24, 1, 3.5, True, 64),
    "colords": Model("4x-WTP-ColorDS by umzi.x.dead",
                     "https://objectstorage.us-phoenix-1.oraclecloud.com/n/ax6ygfvpvzka/b/open-modeldb-files/o/"
                     "4x-WTP-ColorDS.pth",
                     "5eb544a0826a923602cc8dc358dd00b3232288a35c76db9537622220a57bec9f", 67, 4, 0.95, False, 64),
    # ColorDS: dots that can still be seen become stripes, and letters as bright as what is around them vanish
}
TILES = (512, 256, 128)     # sizes to try, the next one when the graphics card's memory is full
WINDOW = 8                  # tiles start at multiples of it, because Bendel works in squares of this size
GREY = (0.299, 0.587, 0.114)
COLOURS = 3                 # width of the blur that holds the colours, in dots


# ------------------------------------------------------------ the model files

def path_of(name: str) -> Path:
    return places.data() / "models" / f"{name}.pth"


def ready(name: str) -> bool:
    return path_of(name).exists()


def fetch(name: str, progress: engine.Progress | None = None) -> Path:
    """Downloads a model once. It is only kept if it is exactly the file that was tested."""
    path, model = path_of(name), MODELS[name]
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{name}-{uuid.uuid4().hex[:6]}.part")
    seen, done = hashlib.sha256(), 0
    try:
        try:
            with urllib.request.urlopen(model.url, timeout=30) as source, open(part, "wb") as target:
                while block := source.read(1 << 18):
                    target.write(block)
                    seen.update(block)
                    done += len(block)
                    if progress:
                        progress(min(1.0, done / model.megabytes / 1e6))
        except (OSError, http.client.HTTPException) as error:
            raise RuntimeError("The AI model could not be downloaded. Check the internet connection and try again. "
                               f"({places.reason(error)})") from error
        if seen.hexdigest() != model.sha256:
            raise RuntimeError("The AI model that was downloaded is not the expected file, so it was not used.")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path


# ------------------------------------------------------------ the networks
# The names of the parts are those in the model files.

def _esrgan(torch):
    """RRDBNet of ESRGAN (Wang and others, 2018)."""
    nn, F = torch.nn, torch.nn.functional

    def conv(a, b):
        return nn.Conv2d(a, b, 3, 1, 1)

    def bend(x):
        return F.leaky_relu(x, 0.2, inplace=True)

    class Dense(nn.Module):
        def __init__(self):
            super().__init__()
            for n in range(5):
                setattr(self, f"conv{n + 1}", conv(64 + 32 * n, 64 if n == 4 else 32))

        def forward(self, x):
            seen = [x]
            for n in range(4):
                seen.append(bend(getattr(self, f"conv{n + 1}")(torch.cat(seen, 1))))
            return self.conv5(torch.cat(seen, 1)) * 0.2 + x

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first, self.body = conv(3, 64), nn.Sequential(*(Block() for _ in range(23)))
            self.conv_body, self.conv_up1, self.conv_up2 = conv(64, 64), conv(64, 64), conv(64, 64)
            self.conv_hr, self.conv_last = conv(64, 64), conv(64, 3)

        def forward(self, x):
            x = self.conv_first(x)
            x = x + self.conv_body(self.body(x))
            for up in (self.conv_up1, self.conv_up2):
                x = bend(up(F.interpolate(x, scale_factor=2, mode="nearest")))
            return self.conv_last(bend(self.conv_hr(x)))
    return Net()


def _swinir(torch):
    """The small SwinIR (Liang and others, 2021): 4 groups of 6 blocks, 60 channels, 6 heads."""
    nn, F = torch.nn, torch.nn.functional
    size, wide, heads = WINDOW, 60, 6

    def windows(x):
        b, h, w, c = x.shape
        return x.view(b, h // size, size, w // size, size, c).transpose(2, 3).reshape(-1, size * size, c)

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * size - 1) ** 2, heads))
            self.register_buffer("relative_position_index", torch.zeros(size * size, size * size, dtype=torch.long))
            self.qkv, self.proj = nn.Linear(wide, 3 * wide), nn.Linear(wide, wide)

        def forward(self, x, mask):
            n, length, _ = x.shape
            q, k, v = self.qkv(x).view(n, length, 3, heads, wide // heads).permute(2, 0, 3, 1, 4)
            bias = self.relative_position_bias_table[self.relative_position_index].permute(2, 0, 1)[None]
            if mask is not None:
                bias = bias + mask.repeat(n // len(mask), 1, 1, 1)
            return self.proj(F.scaled_dot_product_attention(q, k, v, bias).transpose(1, 2).reshape(n, length, wide))

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(wide, 2 * wide), nn.Linear(2 * wide, wide)

        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self, shift):
            super().__init__()
            self.shift, self.attn, self.mlp = shift, Attention(), Mlp()
            self.norm1, self.norm2 = nn.LayerNorm(wide), nn.LayerNorm(wide)

        def forward(self, x, mask):
            b, h, w, c = x.shape
            y = self.norm1(x)
            if self.shift:
                y = y.roll((-self.shift, -self.shift), (1, 2))
            y = self.attn(windows(y), mask if self.shift else None)
            y = y.view(b, h // size, w // size, size, size, c).transpose(2, 3).reshape(b, h, w, c)
            if self.shift:
                y = y.roll((self.shift, self.shift), (1, 2))
            x = x + y
            return x + self.mlp(self.norm2(x))

    class Group(nn.Module):
        def __init__(self):
            super().__init__()
            self.residual_group = nn.Module()
            self.residual_group.blocks = nn.ModuleList(Block(n % 2 * size // 2) for n in range(6))
            self.conv = nn.Conv2d(wide, wide, 3, 1, 1)

        def forward(self, x, mask):
            y = x
            for block in self.residual_group.blocks:
                y = block(y, mask)
            return x + self.conv(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first = nn.Conv2d(3, wide, 3, 1, 1)
            self.patch_embed = nn.Module()
            self.patch_embed.norm = nn.LayerNorm(wide)
            self.layers = nn.ModuleList(Group() for _ in range(4))
            self.norm, self.conv_after_body = nn.LayerNorm(wide), nn.Conv2d(wide, wide, 3, 1, 1)
            self.conv_before_upsample = nn.Sequential(nn.Conv2d(wide, 64, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

        def mask(self, h, w, like):
            """After the shift, a window at the border holds pixels from opposite sides, which must not mix."""
            def part(length):
                at = torch.arange(length, device=like.device)
                return (at >= length - size).int() + (at >= length - size // 2).int()
            area = windows((part(h)[:, None] * 3 + part(w)[None])[None, :, :, None])[..., 0]
            return ((area[:, None] != area[:, :, None]).to(like.dtype) * -100)[:, None]

        def forward(self, x):
            h, w = x.shape[2:]
            x = F.pad(x, (0, -w % size, 0, -h % size), "reflect")
            mean = torch.tensor([0.4488, 0.4371, 0.4040], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            x = self.conv_first(x - mean)
            y, mask = self.patch_embed.norm(x.permute(0, 2, 3, 1)), self.mask(*x.shape[2:], x)
            for layer in self.layers:
                y = layer(y, mask)
            x = x + self.conv_after_body(self.norm(y).permute(0, 3, 1, 2))
            return (self.conv_last(self.conv_before_upsample(x)) + mean)[..., :h, :w]
    return Net()


NETWORKS = {"bendel": _swinir, "colords": _esrgan}


def load(name: str, progress: engine.Progress | None = None):
    """The model on the graphics card, or on the processor if there is none."""
    torch = reverse._torch()
    path = fetch(name, progress)
    weights = torch.load(path, map_location="cpu", weights_only=True)       # only numbers, never code
    weights = weights.get("params_ema", weights.get("params"))
    net = NETWORKS[name](torch)
    net.load_state_dict({k: v for k, v in weights.items() if not k.endswith("attn_mask")})
    card = torch.cuda.is_available()
    net = net.eval().requires_grad_(False).to("cuda" if card else "cpu", torch.float16 if card else torch.float32)
    return net.to(memory_format=torch.channels_last) if name == "colords" else net


# ------------------------------------------------------------ applying them

def process(image: np.ndarray, pattern: Pattern, name: str, progress: engine.Progress | None = None,
            force: bool = False) -> np.ndarray:
    """The complete picture through the model, at the size and with the overall colours of the scan."""
    if image.shape[2] not in (1, 3):
        raise ValueError("the AI modes work on colour and grey scans, not on CMYK files")
    torch, model = reverse._torch(), MODELS[name]
    tell = progress or (lambda done: None)
    tell(0.0)
    net, (h, w) = load(name), image.shape[:2]
    scale = min(1.0, model.dots * pattern.main.frequency)       # one size for the whole page
    small = _resized(image, max(16, round(h * scale)), max(16, round(w * scale))) / np.iinfo(image.dtype).max
    try:
        for size in TILES:
            try:
                with torch.inference_mode():
                    made = _tiles(torch, net, small, model, size, lambda done: tell(0.02 + 0.93 * done))
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        else:
            raise RuntimeError("The graphics card has too little free memory. Close other programs that use it and "
                               "try again.")
    finally:
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()        # the filter and other programs may need the room
    out = _own_colours(made, image, COLOURS / pattern.main.frequency)
    if not model.colour and image.shape[2] == 3:
        usual = engine.apply_filter(image, engine.plan(image, pattern, force=force)).astype(np.float32)
        brighter = (out - usual) @ np.array(GREY, np.float32)
        out = np.clip(usual + brighter[..., None] + 0.5, 0, np.iinfo(image.dtype).max).astype(image.dtype)
    tell(1.0)
    return out


def _each_channel(work, channels: int) -> np.ndarray:
    with ThreadPoolExecutor(channels) as pool:
        return np.stack(list(pool.map(work, range(channels))), -1)


def _resized(image: np.ndarray, h: int, w: int) -> np.ndarray:
    """Averages properly when it gets smaller, so that no new moiré comes in."""
    def one(c):
        plane = image[..., c].astype(np.float32)
        return plane if plane.shape == (h, w) else np.asarray(Image.fromarray(plane).resize((w, h), Image.BICUBIC))
    return _each_channel(one, image.shape[2])


def _own_colours(made: np.ndarray, scan: np.ndarray, size: float) -> np.ndarray:
    """At the size of the scan, held to its overall colours with one wide blur; the models shift them."""
    top = np.iinfo(scan.dtype).max

    def one(c):
        plane = _resized(made[..., c:c + 1], *scan.shape[:2])[..., 0] / np.iinfo(made.dtype).max * top
        plane += gaussian_filter(scan[..., c] - plane, size)
        return np.clip(plane + 0.5, 0, top).astype(scan.dtype)
    return _each_channel(one, scan.shape[2])


def _tiles(torch, net, image, model: Model, size: int, tell) -> np.ndarray:
    like, margin, scale = next(net.parameters()), model.margin, model.scale
    h, w, channels = image.shape
    out = np.empty((h * scale, w * scale, channels), np.uint16)

    def around(start, length):
        """Indexes from a margin before the tile to one after it, mirrored at the edges of the picture."""
        at = np.arange(start - margin, min(start + size, -(-length // WINDOW) * WINDOW) + margin) % (2 * length)
        return np.where(at < length, at, 2 * length - 1 - at)

    corners = [(y, x) for y in range(0, h, size) for x in range(0, w, size)]
    for n, (y, x) in enumerate(corners):
        tell(n / len(corners))
        part = torch.from_numpy(image[np.ix_(around(y, h), around(x, w))].astype(np.float32))
        part = part.permute(2, 0, 1)[None].expand(1, 3, -1, -1).to(like.device, like.dtype)
        edge = margin * scale
        got = net(part)[0, :, edge:-edge, edge:-edge].float().permute(1, 2, 0)
        if channels == 1:
            got = got @ got.new_tensor(GREY)[:, None]
        if not torch.isfinite(got).all():
            raise RuntimeError("The AI model gave no usable picture on this graphics card")
        target = out[y * scale:(y + size) * scale, x * scale:(x + size) * scale]
        got = (got * 65535 + 0.5).clamp(0, 65535).cpu().numpy()
        target[...] = got[:target.shape[0], :target.shape[1]]
    return out

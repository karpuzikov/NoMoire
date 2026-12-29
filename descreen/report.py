"""A small file that shows a pattern well enough to write an algorithm for it."""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__
from .files import Scan
from .patterns import Pattern

CROP = 512


def default_output(source: str | Path, folder: str | Path | None = None) -> Path:
    source = Path(source)
    return Path(folder or source.parent) / f"{source.stem}_moire-report.zip"


def _png(pixels: np.ndarray, mode: str = "") -> bytes:
    if mode == "CMYK":
        image = Image.fromarray(pixels, "CMYK").convert("RGB")
    else:
        image = Image.fromarray(pixels[..., 0] if pixels.shape[2] == 1 else pixels)
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def _spectrum(crop: np.ndarray) -> np.ndarray:
    """Brightness is the strength of each frequency, zero in the middle."""
    grey = crop.mean(2)
    window = np.outer(np.hanning(grey.shape[0]), np.hanning(grey.shape[1]))
    size = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((grey - grey.mean()) * window))))
    low, high = np.percentile(size, (5, 99.98))
    return (np.clip((size - low) / max(high - low, 1e-9), 0, 1) * 255).astype(np.uint8)[..., None]


def save(path: str | Path, source: str | Path, scan: Scan, pattern: Pattern) -> None:
    h, w = scan.pixels.shape[:2]
    facts = {"program": __version__, "scan": Path(source).name, "size": [w, h], "dpi": scan.dpi,
             "colour": scan.mode, "type": pattern.kind, "found": pattern.describe(),
             "grids": [asdict(g) for g in pattern.grids[:40]], "crops": []}
    with Image.open(source) as image:
        facts["format"] = image.format
        # The compression tables tell how much quality the file has lost.
        facts["jpeg_tables"] = {k: list(v) for k, v in getattr(image, "quantization", {}).items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as pack:
        for i, (y, x) in enumerate(pattern.tiles, 1):
            side = CROP * pattern.scale
            y, x = (max(0, min(at - side // 4, size - side)) for at, size in ((y, h), (x, w)))
            crop = scan.pixels[y:y + side, x:x + side]
            facts["crops"].append({"x": x, "y": y})
            pack.writestr(f"crop{i}.png", _png(crop, scan.mode))
            pack.writestr(f"spectrum{i}.png", _png(_spectrum(crop)))
        step = max(1, max(h, w) // 1000)
        small = scan.pixels[:h // step * step, :w // step * step]
        small = small.reshape(h // step, step, w // step, step, -1).mean((1, 3)).astype(small.dtype)
        pack.writestr("overview.png", _png(small, scan.mode))
        pack.writestr("report.json", json.dumps(facts, indent=1, ensure_ascii=False))

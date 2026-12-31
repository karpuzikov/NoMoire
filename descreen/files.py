"""Reading and writing scans without losing resolution, colour profile or metadata."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None  # large scans are normal here

EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
SUFFIXES = {"filter": "_clean_filter", "reverse": "_clean_reverse", "bendel": "_clean_ai_bendel",
            "colords": "_clean_ai_colords"}


@dataclass
class Scan:
    pixels: np.ndarray            # H×W×C, uint8 or uint16
    mode: str
    info: dict = field(default_factory=dict)

    @property
    def dpi(self) -> float | None:
        dpi = self.info.get("dpi")
        return float(dpi[0]) if dpi and dpi[0] > 1 else None


def load(path: str | Path) -> Scan:
    with Image.open(path) as image:
        info = {k: image.info[k] for k in ("dpi", "icc_profile") if image.info.get(k)}
        image = ImageOps.exif_transpose(image)
        exif = image.getexif().tobytes()
        if exif:
            info["exif"] = exif
        if image.mode in ("1", "P", "PA", "RGBA", "LA", "YCbCr", "LAB", "HSV"):
            if image.mode == "1":
                image = image.convert("L")
            elif image.has_transparency_data:
                flat = Image.new("RGBA", image.size, "white")
                flat.alpha_composite(image.convert("RGBA"))
                image = flat.convert("RGB")
            else:
                image = image.convert("RGB")
        if image.mode.startswith("I;16"):
            pixels, mode = np.asarray(image).astype(np.uint16), "I;16"
        elif image.mode in ("L", "RGB", "CMYK"):
            pixels, mode = np.asarray(image), image.mode
        else:
            raise ValueError(f"unsupported pixel format {image.mode}")
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    return Scan(pixels, mode, info)


def save(path: str | Path, scan: Scan, source: str | Path | None = None) -> None:
    path = Path(path)
    if source and path.exists() and path.samefile(source):
        raise ValueError("this would overwrite the original scan; choose another name")
    kind = path.suffix.lower()
    if kind not in EXTENSIONS:
        raise ValueError(f"unsupported file type '{path.suffix}'")
    pixels = scan.pixels[..., 0] if scan.pixels.shape[2] == 1 else scan.pixels
    options = dict(scan.info)
    if kind in (".jpg", ".jpeg", ".webp", ".bmp") and pixels.dtype == np.uint16:
        pixels = (pixels // 257).astype(np.uint8)
    image = Image.fromarray(pixels, "CMYK") if scan.mode == "CMYK" else Image.fromarray(pixels)
    if scan.mode == "CMYK" and kind in (".png", ".bmp", ".webp"):
        raise ValueError("CMYK scans can be saved as JPEG or TIFF only")
    if kind in (".jpg", ".jpeg"):
        options.update(quality=97, subsampling=0)
    elif kind in (".tif", ".tiff"):
        options.update(compression="tiff_lzw")
        options.pop("exif", None)  # its TIFF tags would clash with the new file's own
    elif kind == ".webp":
        options.update(quality=97)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, **options)


def default_output(source: str | Path, folder: str | Path | None = None, method: str = "filter") -> Path:
    source = Path(source)
    return Path(folder or source.parent) / f"{source.stem}{SUFFIXES[method]}{source.suffix}"


def scans_in(folder: str | Path) -> list[Path]:
    made_here = ("_clean", *SUFFIXES.values())      # "_clean" was used up to 0.8.3
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.stem.endswith(made_here))


SUBFOLDER = "clean"


def chosen_scans(items) -> tuple[list[Path], int]:
    """The scans in a mix of files and folders, each once, and how many files are no scans."""
    found, other = {}, 0
    for item in map(Path, items):
        inside = scans_in(item) if item.is_dir() else [item] if item.suffix.lower() in EXTENSIONS else None
        if inside is None:
            other += 1
        for path in inside or ():
            found.setdefault(path.absolute(), path)
    return list(found.values()), other


def target_folders(paths: list[Path], place: str = "subfolder", picked: Path | None = None) -> list[Path]:
    """Where the result of each scan goes: into a "subfolder" beside it, the "same" folder, or the "picked" one.

    Scans from different folders often have the same name. In a picked folder those go into
    subfolders named after where they come from, so that none replaces another.
    """
    if place == "same":
        return [path.parent for path in paths]
    if place == "subfolder":
        return [path.parent / SUBFOLDER for path in paths]
    names = [path.name.lower() for path in paths]
    given: dict[str, Path] = {}         # subfolder -> the folder it stands for
    targets = []
    for path, name in zip(paths, names):
        if names.count(name) == 1:
            targets.append(picked)
            continue
        base = path.absolute().parent.name or "scans"
        label, n = base, 1
        while given.setdefault(label.lower(), path.absolute().parent) != path.absolute().parent:
            n += 1
            label = f"{base} ({n})"
        targets.append(picked / label)
    return targets

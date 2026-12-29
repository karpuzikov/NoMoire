"""Made-up prints and scans for the tests."""
import numpy as np
from scipy.ndimage import gaussian_filter


def picture(h=600, w=700):
    y, x = np.mgrid[:h, :w] / 600
    tone = np.stack([0.35 + 0.4 * x, 0.6 - 0.3 * y, 0.5 + 0.2 * np.sin(5 * x + 3 * y)], -1)
    tone[250:330, 200:210] = tone[250:330, 260:270] = 0.05
    tone[285:295, 200:270] = 0.05
    return tone.astype(np.float32)


def printed(tone, period=2.9, angles=(15, 75, 45), blur=0.6):
    """Halftone at 4× and average down, like a scanner does."""
    h, w = tone.shape[:2]
    y, x = np.mgrid[:4 * h, :4 * w] / 4
    big = tone.repeat(4, 0).repeat(4, 1)
    out = []
    for c, angle in enumerate(angles):
        a = np.radians(angle)
        u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
        screen = 0.5 + 0.25 * (np.cos(2 * np.pi * u / period) + np.cos(2 * np.pi * v / period))
        dots = (big[..., c] > screen).astype(np.float32)
        scan = dots.reshape(h, 4, w, 4).mean((1, 3))
        out.append(gaussian_filter(scan, blur))
    return (np.stack(out, -1) * 255 + 0.5).astype(np.uint8)

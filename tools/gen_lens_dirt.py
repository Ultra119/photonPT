#!/usr/bin/env python3
"""Generate a physically plausible 512x512 optical lens dirt / micro-dust bokeh texture.

Combines subtle front-element micro-dust bokeh discs, faint coating smudge
variation, dried droplet rings (stronger toward lens periphery, cleaner in the
central viewing zone), and subtle radial film/glass scatter.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image


def smooth_noise_2d(h: int, w: int, grid: int, rng: np.random.Generator) -> np.ndarray:
    coarse = rng.random((grid, grid), dtype=np.float32)
    img = Image.fromarray((coarse * 255.0).astype(np.uint8), mode="L")
    up = img.resize((w, h), resample=Image.Resampling.BICUBIC)
    return np.asarray(up, dtype=np.float32) / 255.0


def generate_lens_dirt(size: int = 512, seed: int = 202604) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size
    cx = (u - 0.5) * 2.0
    cy = (v - 0.5) * 2.0
    r_center = np.sqrt(cx * cx + cy * cy)

    # Keep the center slightly cleaner than the periphery (like a real cinema lens)
    periphery = 0.35 + 0.65 * np.clip((r_center - 0.15) / 0.95, 0.0, 1.0) ** 1.3

    # 1. Soft optical coating / smudge micro-haze (low-frequency)
    haze = (
        0.50 * smooth_noise_2d(size, size, 6, rng)
        + 0.32 * smooth_noise_2d(size, size, 14, rng)
        + 0.18 * smooth_noise_2d(size, size, 32, rng)
    )
    haze = np.clip((haze - 0.32) * 1.45, 0.0, 1.0) ** 1.6 * 0.28

    # 2. Defocused front-element dust & water-spot bokeh discs (R, G, B slightly
    #    tinted by optical coating reflections)
    acc = np.zeros((size, size, 3), dtype=np.float32)
    acc[:, :, 0] = haze * 1.03
    acc[:, :, 1] = haze * 1.00
    acc[:, :, 2] = haze * 0.96

    # Layer A: broad soft grease/moisture bokeh blooms (45)
    for _ in range(45):
        px = rng.uniform(0.05, 0.95) * size
        py = rng.uniform(0.05, 0.95) * size
        rad = rng.uniform(14.0, 42.0)
        amp = rng.uniform(0.06, 0.18)
        d2 = (xx - px) ** 2 + (yy - py) ** 2
        disc = np.exp(-d2 / (2.0 * (rad * 0.55) ** 2))
        tint = np.array([
            rng.uniform(0.92, 1.08),
            rng.uniform(0.95, 1.05),
            rng.uniform(0.90, 1.08),
        ], dtype=np.float32)
        acc += (amp * disc)[:, :, None] * tint[None, None, :]

    # Layer B: crisp defocused dust & dried water-spot rings (180)
    for _ in range(180):
        px = rng.uniform(0.02, 0.98) * size
        py = rng.uniform(0.02, 0.98) * size
        rad = rng.uniform(4.5, 18.0)
        amp = rng.uniform(0.08, 0.32)
        dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        rn = dist / rad
        # Soft bokeh disc with subtle bright edge rim (Fresnel / diffraction ring)
        body = np.clip(1.0 - np.clip((rn - 0.72) / 0.32, 0.0, 1.0), 0.0, 1.0)
        body = body * body * (3.0 - 2.0 * body)
        ring = np.exp(-((rn - 0.85) / 0.13) ** 2) * rng.uniform(0.15, 0.55)
        spot = (0.55 * body + ring) * np.exp(-0.25 * rn * rn)
        tint = np.array([
            rng.uniform(0.88, 1.12),
            rng.uniform(0.94, 1.06),
            rng.uniform(0.88, 1.14),
        ], dtype=np.float32)
        acc += (amp * spot)[:, :, None] * tint[None, None, :]

    # Layer C: fine pinpoint micro-dust specks (420)
    for _ in range(420):
        px = rng.uniform(0.0, 1.0) * size
        py = rng.uniform(0.0, 1.0) * size
        rad = rng.uniform(1.2, 4.5)
        amp = rng.uniform(0.10, 0.40)
        d2 = (xx - px) ** 2 + (yy - py) ** 2
        speck = np.exp(-d2 / (2.0 * (rad * 0.5) ** 2))
        acc += (amp * speck)[:, :, None]

    # Weight gently by periphery and normalize cleanly to [0, 1]
    acc *= periphery[:, :, None]
    p995 = float(np.percentile(acc, 99.6))
    acc = np.clip(acc / max(p995, 1e-4), 0.0, 1.0)
    # Apply subtle gamma curve for rich 8-bit storage (decoded with sRGB/sqr in shader)
    acc_srgb = np.power(acc, 1.0 / 2.2)
    return (np.clip(acc_srgb * 255.0 + 0.5, 0.0, 255.0)).astype(np.uint8)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_png = root / "shaders" / "image" / "lens_dirt.png"
    out_meta = root / "shaders" / "image" / "lens_dirt.png.mcmeta"

    rgb = generate_lens_dirt(512)
    Image.fromarray(rgb, mode="RGB").save(out_png, optimize=True)
    out_meta.write_text('{\n\t"texture": {\n\t\t"blur": true,\n\t\t"clamp": true\n\t}\n}\n', encoding="utf-8")
    print(f"Wrote {out_png} ({out_png.stat().st_size} bytes), mean={rgb.mean():.1f}, max={rgb.max()}")


if __name__ == "__main__":
    main()

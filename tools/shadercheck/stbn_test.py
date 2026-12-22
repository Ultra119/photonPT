#!/usr/bin/env python3
"""Spectral, autocorrelation, unbiasedness, and shader checks for STBN."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check import GLSLANG, ROOT, build
from properties_lint import preprocess_properties


SIZE = 64
CHANNELS = 4
WORLDS = ("world0", "world-1", "world1")
CP_RATES = np.array([0.61803399, 0.75487767, 0.56984029, 0.81917251], dtype=np.float64)


def load_stbn() -> np.ndarray:
    dat = ROOT / "image" / "stbn_64.dat"
    meta = ROOT / "image" / "stbn_64.dat.mcmeta"
    assert dat.is_file(), f"missing {dat}"
    assert meta.is_file(), f"missing {meta}"
    raw = dat.read_bytes()
    expected = SIZE * SIZE * SIZE * CHANNELS
    assert len(raw) == expected, (len(raw), expected)
    return np.frombuffer(raw, dtype=np.uint8).reshape(SIZE, SIZE, SIZE, CHANNELS)


def check_spectrum_and_marginals(rgba: np.ndarray):
    freqs = np.fft.fftfreq(SIZE)
    fy, fx = np.meshgrid(freqs, freqs, indexing="ij")
    r2 = fx * fx + fy * fy
    low_mask = (r2 > 0.0) & (r2 < 0.20 * 0.20)
    high_mask = r2 >= 0.25 * 0.25
    white_64f_std = math.sqrt((1.0 / 12.0) / SIZE)

    modes = ("scalar", "circular", "circular", "scalar")
    for c, mode in enumerate(modes):
        ch = rgba[..., c]
        # Exact uniform [0..255] histogram (16 copies of each value) on every 2D slice.
        for t in range(SIZE):
            counts = np.bincount(ch[t].ravel(), minlength=256)
            assert np.all(counts == 16), (c, t, counts.min(), counts.max())

        u = (ch.astype(np.float64) + 0.5) / 256.0
        assert abs(u.mean() - 0.5) < 1e-12
        if mode == "scalar":
            field = u - 0.5
            white_var = float(np.var(field))
            white_64f_rms = white_64f_std
        else:
            field = np.exp(1j * (2.0 * math.pi) * u)
            white_var = 1.0
            white_64f_rms = math.sqrt(1.0 / SIZE)

        # 2D spatial blue-noise suppression and flat isotropic high-frequency plateau.
        fft2 = np.fft.fft2(field, axes=(1, 2))
        psd2 = np.mean(np.abs(fft2) ** 2, axis=0) / (SIZE * SIZE)
        low_ratio = float(psd2[low_mask].mean() / white_var)
        high_peak_ratio = float(psd2[high_mask].max() / psd2[high_mask].mean())
        assert low_ratio < 0.16, (c, mode, low_ratio)
        assert high_peak_ratio < 1.25, (c, mode, high_peak_ratio)

        # Strongly negative lag-1 temporal autocorrelation (without Nyquist checkerboard lock).
        r1 = float(np.mean(np.real(field * np.conj(np.roll(field, -1, axis=0)))) / white_var)
        assert -0.75 < r1 < -0.25, (c, mode, r1)

        # Per-pixel 64-frame temporal mean RMS significantly below white noise.
        pixel_mean_rms = float(np.sqrt(np.mean(np.abs(np.mean(field, axis=0)) ** 2)))
        assert pixel_mean_rms < 0.50 * white_64f_rms, (c, mode, pixel_mean_rms, white_64f_rms)

    # Cross-channel independence across all 6 channel pairs.
    for i in range(CHANNELS):
        for j in range(i + 1, CHANNELS):
            a = rgba[..., i].astype(np.float64).ravel()
            b = rgba[..., j].astype(np.float64).ravel()
            corr = float(np.corrcoef(a, b)[0, 1])
            assert abs(corr) < 0.015, ((i, j), corr)


def check_monte_carlo_unbiasedness_and_error(rgba: np.ndarray):
    """Compare STBN (with epoch Cranley-Patterson rotation) vs white noise on a 2D cosine lobe."""
    rng = np.random.default_rng(12345)
    frames = 256

    # Cosine-hemisphere sky-opening + bounced-wall integrand:
    # dir = (sqrt(u1) cos(2pi u2), sqrt(u1) sin(2pi u2), sqrt(1 - u1)).
    # Tests real 3D directional lighting (directional sky gradient + bright sun-lit wall patch).
    def integrand(u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
        r = np.sqrt(u1)
        phi = (2.0 * math.pi) * u2
        dx = r * np.cos(phi)
        dy = r * np.sin(phi)
        dz = np.sqrt(np.maximum(1.0 - u1, 0.0))
        # Directional wall/window illumination aligned along (0.6, 0.4, 0.6928).
        align = 0.6 * dx + 0.4 * dy + 0.69282032 * dz
        return np.where(align > 0.55, 1.5 * align, 0.08 + 0.25 * dz)

    # Exact integral via dense 512x512 quadrature.
    g = (np.arange(512) + 0.5) / 512.0
    g1, g2 = np.meshgrid(g, g, indexing="ij")
    exact = float(integrand(g1, g2).mean())

    stbn_accum = np.zeros((SIZE, SIZE), dtype=np.float64)
    white_accum = np.zeros((SIZE, SIZE), dtype=np.float64)
    stbn_ema = np.zeros((SIZE, SIZE), dtype=np.float64)
    white_ema = np.zeros((SIZE, SIZE), dtype=np.float64)
    ema_alpha = 0.05

    stbn_low_err = 0.0
    white_low_err = 0.0
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]

    for f in range(frames):
        epoch = f >> 6
        sx = (epoch * 23) & 63
        sy = (epoch * 41) & 63
        z = f & 63
        raw = (rgba[z, (yy + sy) & 63, (xx + sx) & 63, :2].astype(np.float64) + 0.5) / 256.0
        cp = (epoch * CP_RATES[:2]) % 1.0
        u_stbn = (raw + cp) % 1.0
        val_s = integrand(u_stbn[..., 0], u_stbn[..., 1])

        u_white = rng.random((SIZE, SIZE, 2))
        val_w = integrand(u_white[..., 0], u_white[..., 1])

        stbn_accum += val_s
        white_accum += val_w
        if f == 0:
            stbn_ema = val_s.copy()
            white_ema = val_w.copy()
        else:
            stbn_ema = (1.0 - ema_alpha) * stbn_ema + ema_alpha * val_s
            white_ema = (1.0 - ema_alpha) * white_ema + ema_alpha * val_w

        # Measure 3x3 box-filtered spatial error (simulates spatial denoiser input).
        def box3(img):
            s = np.zeros_like(img)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    s += np.roll(np.roll(img, dy, axis=0), dx, axis=1)
            return s / 9.0

        stbn_low_err += float(np.mean((box3(val_s) - exact) ** 2))
        white_low_err += float(np.mean((box3(val_w) - exact) ** 2))

    stbn_mean = float(stbn_accum.mean() / frames)
    white_mean = float(white_accum.mean() / frames)
    assert abs(stbn_mean - exact) / exact < 0.005, (stbn_mean, exact)
    assert abs(white_mean - exact) / exact < 0.01, (white_mean, exact)

    # STBN must beat white noise in BOTH 3x3 spatial filter residual and temporal EMA MSE.
    assert stbn_low_err < 0.65 * white_low_err, (stbn_low_err, white_low_err)
    stbn_ema_mse = float(np.mean((stbn_ema - exact) ** 2))
    white_ema_mse = float(np.mean((white_ema - exact) ** 2))
    assert stbn_ema_mse < 0.65 * white_ema_mse, (stbn_ema_mse, white_ema_mse)


def check_properties_and_compiles() -> int:
    # STBN is shared by cloud jitter and RTGI since the removal of RTGI_STBN.
    binding = "customTexture.stbn_tex = image/stbn_64.dat TEXTURE_3D RGBA8 64 64 64 RGBA UNSIGNED_BYTE"
    for props in (preprocess_properties(), preprocess_properties({}, {"TAA", "RTGI_STBN"})):
        assert props.count("customTexture.stbn_tex") == 1 and binding in props

    compiled = 0
    with tempfile.TemporaryDirectory(prefix="rtgi-stbn-") as tmp:
        for world in WORLDS:
            for stem, ext, stage in (("deferred1_a", "csh", "comp"),
                                     ("deferred1_b", "csh", "comp"),
                                     ("deferred1", "fsh", "frag")):
                wrapper = f"/{world}/{stem}.{ext}"
                for tag, defs in (("default", []), ("no_taa", ["!TAA"])):
                    src = build(wrapper, stage, defs)
                    out_file = Path(tmp) / f"{world}_{stem}_{tag}.{stage}"
                    out_file.write_text(src, encoding="utf-8")
                    res = subprocess.run([GLSLANG, str(out_file)], capture_output=True, text=True)
                    assert res.returncode == 0, f"{wrapper} {tag}:\n{res.stdout}{res.stderr}"
                    compiled += 1
    return compiled


if __name__ == "__main__":
    rgba = load_stbn()
    check_spectrum_and_marginals(rgba)
    check_monte_carlo_unbiasedness_and_error(rgba)
    compiled = check_properties_and_compiles()
    print(f"STBN OK: 64^3 RGBA8 uniform marginals, isotropic blue-noise spectrum, negative lag-1 temporal corr, lower spatial/EMA error and {compiled} compiles")

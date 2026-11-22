#!/usr/bin/env python3
"""Generate a 64x64x64 RGBA8 Spatiotemporal Blue-Noise (STBN) 3D texture.

Uses Gerchberg-Saxton alternating projections between an isotropic 3D
spatiotemporal blue-noise target magnitude spectrum (flat high-frequency
plateau, smooth low-frequency void — avoiding Nyquist checkerboard collapse)
and exact per-slice uniform [0..255] histogram rank projection (16 copies of
each byte per 64x64 slice).

Channel specialization for RTGI:
  - R (ch 0): scalar STBN (polar elevation u1 in cosine-hemisphere sampling)
  - G (ch 1): circular/phasor STBN (azimuth u2 -> 2*pi*u2 so cos/sin are blue noise)
  - B (ch 2): circular/phasor STBN (ReSTIR spatial disk base angle)
  - A (ch 3): scalar STBN (radial jitter / scalar threshold)
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np


SIZE = 64
CHANNELS = 4


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_target_amplitude_rfft(size: int) -> np.ndarray:
    ft = np.fft.fftfreq(size)[:, None, None]
    fy = np.fft.fftfreq(size)[None, :, None]
    fx = np.fft.rfftfreq(size)[None, None, :]
    rs = np.sqrt(fx * fx + fy * fy)
    at = np.abs(ft)

    psd = smoothstep(0.14, 0.30, rs) * (0.02 + 0.98 * smoothstep(0.08, 0.28, at))
    psd[0, 0, 0] = 0.0

    weights = np.full(psd.shape, 2.0, dtype=np.float64)
    weights[:, :, 0] = 1.0
    weights[:, :, -1] = 1.0
    n_tot = float(size ** 3)
    cur_var = float(np.sum(psd * weights) / (n_tot * n_tot))
    psd *= (1.0 / 12.0) / cur_var
    return np.sqrt(psd)


def build_target_amplitude_fft(size: int) -> np.ndarray:
    ft = np.fft.fftfreq(size)[:, None, None]
    fy = np.fft.fftfreq(size)[None, :, None]
    fx = np.fft.fftfreq(size)[None, None, :]
    rs = np.sqrt(fx * fx + fy * fy)
    at = np.abs(ft)

    psd = smoothstep(0.14, 0.30, rs) * (0.02 + 0.98 * smoothstep(0.08, 0.28, at))
    psd[0, 0, 0] = 0.0

    n_tot = float(size ** 3)
    cur_var = float(np.sum(psd) / (n_tot * n_tot))
    # Complex unit phasor exp(i*2*pi*u) has total energy E[|z|^2] = 1.0.
    psd *= 1.0 / cur_var
    return np.sqrt(psd)


def synthesize_scalar_channel(seed: int, target_amp: np.ndarray, iters: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base_slice = np.repeat(np.arange(256, dtype=np.uint8), (SIZE * SIZE) // 256)
    n_pix = SIZE * SIZE
    axes = (0, 1, 2)
    shape = (SIZE, SIZE, SIZE)
    row_idx = np.arange(SIZE)[:, None]

    vol = np.empty(shape, dtype=np.uint8)
    for t in range(SIZE):
        vol[t] = rng.permutation(base_slice).reshape(SIZE, SIZE)

    f = (vol.astype(np.float64) + 0.5) / 256.0 - 0.5
    for _ in range(iters):
        spec = np.fft.rfftn(f, axes=axes)
        mag = np.abs(spec)
        phase = np.where(mag > 1e-12, spec / np.maximum(mag, 1e-12), 1.0 + 0.0j)
        f_filt = np.fft.irfftn(phase * target_amp, s=shape, axes=axes)

        flat = f_filt.reshape(SIZE, n_pix)
        order = np.argsort(flat, axis=1)
        out = np.empty_like(vol.reshape(SIZE, n_pix))
        out[row_idx, order] = base_slice
        vol = out.reshape(shape)
        f = (vol.astype(np.float64) + 0.5) / 256.0 - 0.5

    return vol


def synthesize_circular_channel(seed: int, target_amp: np.ndarray, iters: int = 32) -> np.ndarray:
    """Synthesize circular STBN where exp(i*2*pi*u) (cos & sin) has blue-noise spectrum."""
    rng = np.random.default_rng(seed)
    base_slice = np.repeat(np.arange(256, dtype=np.uint8), (SIZE * SIZE) // 256)
    n_pix = SIZE * SIZE
    axes = (0, 1, 2)
    shape = (SIZE, SIZE, SIZE)
    row_idx = np.arange(SIZE)[:, None]

    vol = np.empty(shape, dtype=np.uint8)
    for t in range(SIZE):
        vol[t] = rng.permutation(base_slice).reshape(SIZE, SIZE)

    u = (vol.astype(np.float64) + 0.5) / 256.0
    for _ in range(iters):
        z = np.exp(1j * (2.0 * math.pi) * u)
        spec = np.fft.fftn(z, axes=axes)
        mag = np.abs(spec)
        phase = np.where(mag > 1e-12, spec / np.maximum(mag, 1e-12), 1.0 + 0.0j)
        z_filt = np.fft.ifftn(phase * target_amp, s=shape, axes=axes)
        ang = (np.angle(z_filt) / (2.0 * math.pi)) % 1.0

        flat = ang.reshape(SIZE, n_pix)
        order = np.argsort(flat, axis=1)
        out = np.empty_like(vol.reshape(SIZE, n_pix))
        out[row_idx, order] = base_slice
        vol = out.reshape(shape)
        u = (vol.astype(np.float64) + 0.5) / 256.0

    return vol


def measure_field(field: np.ndarray) -> tuple[float, float, float, float]:
    fft2 = np.fft.fft2(field, axes=(1, 2))
    psd2 = np.mean(np.abs(fft2) ** 2, axis=0) / (SIZE * SIZE)
    white_var = float(np.mean(np.abs(field) ** 2))
    freqs = np.fft.fftfreq(SIZE)
    fy, fx = np.meshgrid(freqs, freqs, indexing="ij")
    r2 = fx * fx + fy * fy
    low_mask = (r2 > 0.0) & (r2 < 0.20 * 0.20)
    high_mask = r2 >= 0.25 * 0.25
    low_ratio = float(psd2[low_mask].mean() / white_var)
    nyquist_ratio = float(psd2[high_mask].max() / psd2[high_mask].mean())
    r1 = float(np.mean(np.real(field * np.conj(np.roll(field, -1, axis=0)))) / white_var)
    pixel_mean_std = float(np.sqrt(np.mean(np.abs(np.mean(field, axis=0)) ** 2)))
    return low_ratio, r1, pixel_mean_std, nyquist_ratio


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    out_dat = root / "shaders" / "image" / "stbn_64.dat"
    out_meta = root / "shaders" / "image" / "stbn_64.dat.mcmeta"

    amp_rfft = build_target_amplitude_rfft(SIZE)
    amp_fft = build_target_amplitude_fft(SIZE)
    modes = ("scalar", "circular", "circular", "scalar")
    rgba = np.empty((SIZE, SIZE, SIZE, CHANNELS), dtype=np.uint8)

    for c, mode in enumerate(modes):
        seed = 20260420 + c * 7919
        if mode == "scalar":
            ch = synthesize_scalar_channel(seed, amp_rfft)
            field = (ch.astype(np.float64) + 0.5) / 256.0 - 0.5
        else:
            ch = synthesize_circular_channel(seed, amp_fft)
            field = np.exp(1j * (2.0 * math.pi) * ((ch.astype(np.float64) + 0.5) / 256.0))
        low_ratio, r1, mean_std, nyq = measure_field(field)
        print(
            f"channel {c} ({mode:8s}): low_freq_power={low_ratio:.4f} (white=1.0), "
            f"lag1_temporal_corr={r1:+.4f}, pixel_64f_mean_rms={mean_std:.5f}, high_peak/mean={nyq:.2f}"
        )
        rgba[..., c] = ch

    for i in range(CHANNELS):
        for j in range(i + 1, CHANNELS):
            a = rgba[..., i].astype(np.float64).ravel()
            b = rgba[..., j].astype(np.float64).ravel()
            corr = float(np.corrcoef(a, b)[0, 1])
            print(f"cross-corr ({i},{j}) = {corr:+.5f}")

    out_dat.write_bytes(np.ascontiguousarray(rgba).tobytes())
    out_meta.write_text(
        '{\n\t"texture": {\n\t\t"blur": false,\n\t\t"clamp": false\n\t}\n}\n',
        encoding="utf-8",
    )
    print(f"wrote {out_dat} ({out_dat.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

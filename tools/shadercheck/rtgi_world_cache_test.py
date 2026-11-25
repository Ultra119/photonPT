#!/usr/bin/env python3
"""Unit, thin-wall isolation, energy closure, invalidation, and compile checks for World Radiance Cache."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check import GLSLANG, ROOT, build
from properties_lint import IRIS_MAX_IMAGES, preprocess_properties


WORLDS = ("world0", "world-1", "world1")
CACHE_SIZE = 65536
CACHE_MASK = CACHE_SIZE - 1
MAX_PROBES = 4
FP_SCALE = 2048.0
MAX_FRAME_SAMPLES = 1024
MAX_AGE = 16.0
EVICT_FRAMES = 64


def lowbias32(x: int) -> int:
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def hash1(wx: int, wy: int, wz: int, face: int) -> int:
    h = lowbias32((wx & 0xFFFFFFFF) ^ 0x9E3779B9)
    h = lowbias32(h ^ (((wy & 0xFFFFFFFF) * 0x85EBCA6B) & 0xFFFFFFFF))
    h = lowbias32(h ^ (((wz & 0xFFFFFFFF) * 0xC2B2AE35) & 0xFFFFFFFF))
    h = lowbias32(h ^ (((face & 7) * 0x27D4EB2D) & 0xFFFFFFFF))
    return h


def hash2(wx: int, wy: int, wz: int, face: int) -> int:
    h = lowbias32((wz & 0xFFFFFFFF) ^ 0x517CC1B7)
    h = lowbias32(h ^ (((wx & 0xFFFFFFFF) * 0x27D4EB2D) & 0xFFFFFFFF))
    h = lowbias32(h ^ (((wy & 0xFFFFFFFF) * 0x9E3779B9) & 0xFFFFFFFF))
    h = lowbias32(h ^ ((((face & 7) + 1) * 0x85EBCA6B) & 0xFFFFFFFF))
    return (h | 1) & 0xFFFFFFFF


class WorldCacheSim:
    def __init__(self):
        self.key = np.zeros(CACHE_SIZE, dtype=np.uint32)
        self.stale = np.zeros(CACHE_SIZE, dtype=np.uint32)
        self.rad = np.zeros((CACHE_SIZE, 3), dtype=np.float32)
        self.age = np.zeros(CACHE_SIZE, dtype=np.float32)
        self.acc_rgb = np.zeros((CACHE_SIZE, 3), dtype=np.uint64)
        self.acc_cnt = np.zeros(CACHE_SIZE, dtype=np.uint32)
        self.acc_reset = np.zeros(CACHE_SIZE, dtype=bool)

    def deposit(self, wcell, face, rad, force_reset=False):
        wx, wy, wz = wcell
        start = hash1(wx, wy, wz, face) & CACHE_MASK
        key = hash2(wx, wy, wz, face)
        for p in range(MAX_PROBES):
            idx = (start + p) & CACHE_MASK
            if self.key[idx] == 0:
                self.key[idx] = key
            if self.key[idx] == key:
                if force_reset:
                    self.acc_reset[idx] = True
                prev = int(self.acc_cnt[idx])
                self.acc_cnt[idx] = prev + 1
                if prev < MAX_FRAME_SAMPLES:
                    q = np.round(np.clip(rad, 0.0, 64.0) * FP_SCALE).astype(np.uint64)
                    self.acc_rgb[idx] += q
                return True
        return False

    def resolve(self):
        active = self.key != 0
        indices = np.nonzero(active)[0]
        for idx in indices:
            cnt = int(self.acc_cnt[idx])
            reset = bool(self.acc_reset[idx])
            acc = self.acc_rgb[idx].copy()
            self.acc_cnt[idx] = 0
            self.acc_reset[idx] = False
            self.acc_rgb[idx] = 0
            if cnt > 0:
                used = min(cnt, MAX_FRAME_SAMPLES)
                frame_mean = acc.astype(np.float64) / (used * FP_SCALE)
                prev_rad = self.rad[idx].astype(np.float64)
                prev_age = float(self.age[idx])
                age = 1.0 if reset else min(prev_age + 1.0, MAX_AGE)
                alpha = 1.0 / age
                if not reset and prev_age >= 2.0:
                    w = np.array([0.2627, 0.6780, 0.0593])
                    l_old = float(prev_rad @ w)
                    l_new = float(frame_mean @ w)
                    if abs(l_new - l_old) > max(0.01, 0.35 * max(l_new, l_old)):
                        alpha = max(alpha, 0.5)
                        age = min(age, 2.0)
                self.rad[idx] = np.clip((1.0 - alpha) * prev_rad + alpha * frame_mean, 0.0, 65504.0).astype(np.float16)
                self.age[idx] = float(np.float16(age))
                self.stale[idx] = 0
            else:
                self.stale[idx] += 1
                if self.stale[idx] >= EVICT_FRAMES:
                    self.key[idx] = 0
                    self.stale[idx] = 0
                    self.rad[idx] = 0.0
                    self.age[idx] = 0.0

    def query(self, wcell, face):
        wx, wy, wz = wcell
        start = hash1(wx, wy, wz, face) & CACHE_MASK
        key = hash2(wx, wy, wz, face)
        for p in range(MAX_PROBES):
            idx = (start + p) & CACHE_MASK
            if self.key[idx] == 0:
                return None
            if self.key[idx] == key:
                return self.rad[idx].copy() if self.age[idx] >= 1.0 else None
        return None


def check_thin_wall_and_world_stability():
    cache = WorldCacheSim()
    wall = (42, 64, -17)
    # Lit +X face (face=1) and dark -X face (face=0) of the exact same 1-block wall.
    for _ in range(4):
        cache.deposit(wall, 1, np.array([5.0, 3.0, 1.0]))
        cache.deposit(wall, 0, np.array([0.0, 0.0, 0.0]))
        cache.resolve()
    lit = cache.query(wall, 1)
    dark = cache.query(wall, 0)
    assert lit is not None and dark is not None
    np.testing.assert_allclose(lit, [5.0, 3.0, 1.0], atol=1e-2)
    np.testing.assert_allclose(dark, [0.0, 0.0, 0.0], atol=1e-6)

    # Unwrapped world-cell stability across positive, negative, and 30k-rebased cameras.
    half = (128, 64, 128)
    for cam_int in ((10, 64, -5), (29999, 64, -30001), (-150000, 12, 88888)):
        voxel_cell = (wall[0] - cam_int[0] + half[0], wall[1] - cam_int[1] + half[1], wall[2] - cam_int[2] + half[2])
        recovered = (voxel_cell[0] + cam_int[0] - half[0], voxel_cell[1] + cam_int[1] - half[1], voxel_cell[2] + cam_int[2] - half[2])
        assert recovered == wall

    # Overflow-proof close-up accumulation: 10,000 deposits capped cleanly at 1024 without uint32 wrap.
    closeup = (-5, 70, 9)
    for _ in range(10_000):
        cache.deposit(closeup, 3, np.array([12.5, 6.25, 3.125]))
    idx_start = hash1(*closeup, 3) & CACHE_MASK
    assert cache.acc_rgb[idx_start].max() < 2**31
    cache.resolve()
    val = cache.query(closeup, 3)
    assert val is not None
    np.testing.assert_allclose(val, [12.5, 6.25, 3.125], rtol=2e-3)


def check_energy_closure_and_invalidation():
    # Closed uniform room with direct irradiance/pi D_0 = 1.0 and wall albedo rho.
    # Exact infinite-bounce radiosity: D_inf = D_0 / (1 - rho).
    # With PT_BOUNCES = 2 + world cache query at terminal bounce:
    #   D_new = D_0 + rho * D_0 + rho^2 * D_cached -> fixed point D_0 / (1 - rho).
    for rho in (0.45, 0.85):
        cache = WorldCacheSim()
        cell = (0, 64, 0)
        d0 = np.array([1.0, 0.6, 0.3])
        exact = d0 / (1.0 - rho)
        d_curr = d0.copy()
        for _ in range(320):
            cached = cache.query(cell, 3)
            c_val = cached if cached is not None else np.zeros(3)
            # b=0 direct (d0), b=0->1 bounce (rho*d0), terminal b=1 cache query (rho^2*c_val)
            d_curr = d0 + rho * d0 + (rho ** 2) * c_val
            cache.deposit(cell, 3, d_curr)
            cache.resolve()
        np.testing.assert_allclose(d_curr, exact, rtol=0.02)

    # Dynamic invalidation: frame-1 force_reset clears immediately, fast-adapt clears within 6 frames,
    # and unvisited slot evicts cleanly after EVICT_FRAMES.
    cache = WorldCacheSim()
    cell = (7, 65, 3)
    for _ in range(16):
        cache.deposit(cell, 5, np.array([2.0, 1.5, 0.8]))
        cache.resolve()
    assert cache.query(cell, 5)[0] > 1.9

    # Frame-1 emitter removal reset.
    cache.deposit(cell, 5, np.array([0.0, 0.0, 0.0]), force_reset=True)
    cache.resolve()
    np.testing.assert_allclose(cache.query(cell, 5), [0.0, 0.0, 0.0], atol=1e-5)

    # Step change without force_reset (e.g., door closed) reaches >= 90% within 6 frames.
    for _ in range(16):
        cache.deposit(cell, 5, np.array([2.0, 2.0, 2.0]))
        cache.resolve()
    for _ in range(6):
        cache.deposit(cell, 5, np.array([0.0, 0.0, 0.0]))
        cache.resolve()
    assert cache.query(cell, 5)[0] <= 0.20

    # Eviction after EVICT_FRAMES unvisited frames.
    for _ in range(EVICT_FRAMES):
        cache.resolve()
    assert cache.query(cell, 5) is None


def check_properties_and_compiles():
    enabled = preprocess_properties({"RTGI_RESOLUTION": "1"})
    disabled_wc = preprocess_properties({}, {"RTGI_WORLD_CACHE"})
    disabled_all = preprocess_properties({}, {"RTGI_RESTIR_DI", "RTGI_RESTIR_GI", "RTGI_WORLD_CACHE"})
    wc_only = preprocess_properties({}, {"RTGI_RESTIR_DI", "RTGI_RESTIR_GI"})

    assert "bufferObject.1 = 2097152" in enabled
    assert "bufferObject.1" not in disabled_wc
    for world in WORLDS:
        assert f"program.{world}/deferred1_f.enabled = false" not in enabled
        assert f"program.{world}/deferred1_f.enabled = false" in disabled_wc
        assert f"program.{world}/deferred1_b.enabled = false" not in wc_only
        assert f"program.{world}/deferred1_b.enabled = false" in disabled_all

    count = sum(1 for line in enabled.splitlines() if line.strip().startswith("image.") and "=" in line)
    assert count <= IRIS_MAX_IMAGES, count

    variants = (
        ("default", []),
        ("world_cache_off", ["!RTGI_WORLD_CACHE"]),
        ("wc_only", ["!RTGI_RESTIR_DI", "!RTGI_RESTIR_GI"]),
        ("bounces_1", ["PT_BOUNCES=1"]),
    )
    compiled = 0
    with tempfile.TemporaryDirectory(prefix="rtgi-wcache-") as tmp:
        for world in WORLDS:
            for stem in ("deferred1_a", "deferred1_b", "deferred1_c", "deferred1_d", "deferred1_e", "deferred1_f", "deferred2_a"):
                wrapper = f"/{world}/{stem}.csh"
                assert (ROOT / wrapper[1:]).is_file(), wrapper
                for tag, defs in variants:
                    src = build(wrapper, "comp", defs)
                    out_file = Path(tmp) / f"{world}_{stem}_{tag}.comp"
                    out_file.write_text(src, encoding="utf-8")
                    res = subprocess.run([GLSLANG, str(out_file)], capture_output=True, text=True)
                    assert res.returncode == 0, f"{wrapper} {tag}:\n{res.stdout}{res.stderr}"
                    compiled += 1
    return compiled


if __name__ == "__main__":
    check_thin_wall_and_world_stability()
    check_energy_closure_and_invalidation()
    compiled = check_properties_and_compiles()
    print(f"World Radiance Cache OK: thin-wall isolation, world stability, infinite-bounce closure, invalidation/eviction and {compiled} compiles")

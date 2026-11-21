#!/usr/bin/env python3
"""Check the registered low-resolution diffuse gather used by deferred4."""

from pathlib import Path

import numpy as np

from pt_state_test import active_size, anchor, axis_taps
from rtgi_filter_test import geometry_weight


SHADERS = Path(__file__).resolve().parents[2] / "shaders"


def upsample(rgb, positions, normals, material, valid, pixel, full_size, max_chord, fallback):
    x, y = pixel
    gi_height, gi_width = rgb.shape
    full_width, full_height = full_size
    gx = [anchor(i, full_width, gi_width) for i in range(gi_width)]
    gy = [anchor(i, full_height, gi_height) for i in range(gi_height)]

    def tap_weight(tx, ty):
        if not (0 <= tx < gi_width and 0 <= ty < gi_height) or not valid[ty, tx]:
            return 0.0
        nx, ny = gx[tx], gy[ty]
        if material[ny, nx] != material[y, x]:
            return 0.0
        d = positions[ny, nx] - positions[y, x]
        return geometry_weight(d, normals[y, x], normals[ny, nx], 0.5, max_chord)

    seen = set()
    average = weight_sum = 0.0
    for tx, wx in axis_taps(x + 0.5, full_width, gi_width):
        for ty, wy in axis_taps(y + 0.5, full_height, gi_height):
            weight = wx * wy
            if weight <= 0.0:
                continue
            seen.add((tx, ty))
            w = weight * tap_weight(tx, ty)
            if w > 0.0:
                average += w * rgb[ty, tx]
                weight_sum += w
    if weight_sum > 1e-4:
        return average / weight_sum

    cx = ((x + 1) * gi_width - 1) // full_width
    cy = ((y + 1) * gi_height - 1) // full_height
    score = 0.0
    value = fallback
    for ty in range(cy - 1, cy + 2):
        for tx in range(cx - 1, cx + 2):
            if (tx, ty) in seen:
                continue
            w = tap_weight(tx, ty)
            if w > 0.0:
                candidate_score = w / (1.0 + (gx[tx] - x) ** 2 + (gy[ty] - y) ** 2)
                if candidate_score > score:
                    value = rgb[ty, tx]
                    score = candidate_score
    return value


def check_scene():
    width, height = 97, 71
    fallback = 0.125
    for scale in (0.71, 0.75, 1.0):
        w, h = active_size(width, scale), active_size(height, scale)
        y, x = np.mgrid[0:h, 0:w]
        near = x < w // 2
        thin = x == w // 2
        same_material = np.zeros_like(x)
        thin_material = np.where(thin, 1, 0)
        normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (*x.shape, 3))
        # Far receiver and foreground differ by only half a block, with the
        # same normal and material. View-Z similarity would blend these.
        z = np.where(near, -63.5, -64.0)
        positions = np.stack((0.05 * x, 0.05 * y, z), axis=-1)
        radiance = np.where(near, 10.0, 0.0)
        for divisor in (1, 2, 4):
            gw, gh = active_size(width // divisor, scale), active_size(height // divisor, scale)
            gx = [anchor(i, w, gw) for i in range(gw)]
            gy = [anchor(i, h, gh) for i in range(gh)]
            sampled = radiance[np.ix_(gy, gx)]
            valid = np.ones_like(sampled, dtype=bool)
            for px in (0, w // 2 - 1, w // 2, w - 1):
                py = h // 2
                result = upsample(sampled, positions, normals, same_material, valid,
                                  (px, py), (w, h), 1.5, fallback)
                assert abs(result - radiance[py, px]) < 1e-6
            if w // 2 not in gx:
                result = upsample(sampled, positions, normals, thin_material, valid,
                                  (w // 2, h // 2), (w, h), 1.5, fallback)
                assert result == fallback

            # A valid zero estimate survives composition, while a texel with
            # no compatible anchor receives deterministic fallback lighting.
            valid[:, :] = False
            assert upsample(sampled, positions, normals, same_material, valid,
                            (w - 1, h - 1), (w, h), 1.5, fallback) == fallback

    # Extreme grazing wall (cos ~ 0.02 -> foreshortened chord up to ~3.5 blocks)
    # must stay accepted at max_chord = 6.0 instead of dropping to fallback.
    g_w, g_h = 32, 16
    gy, gx = np.mgrid[0:g_h, 0:g_w]
    g_pos = np.stack((np.zeros_like(gx, dtype=float), 0.1 * gy, -4.0 - 1.5 * gx), axis=-1)
    g_norm = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (*gx.shape, 3))
    g_mat = np.zeros_like(gx)
    g_rad = np.full((g_h // 2, g_w // 2), 2.5)
    g_val = np.ones_like(g_rad, dtype=bool)
    res = upsample(g_rad, g_pos, g_norm, g_mat, g_val, (g_w // 2, g_h // 2), (g_w, g_h), 6.0, fallback)
    assert abs(res - 2.5) < 1e-6


def check_wiring():
    diffuse = (SHADERS / "include/lighting/diffuse_lighting.glsl").read_text(encoding="utf-8")
    d4 = (SHADERS / "program/d4_deferred_shading.fsh").read_text(encoding="utf-8")
    assert "sample_rtgi_diffuse(" in d4
    assert "rtgi_geometry_weight(" in diffuse
    assert "rtgi_in_bounds(tap, grid.gi_active)" in diffuse
    assert "rtgi_raster_jitter(taa_offset, full_size)" in diffuse
    assert "textureLod(rtgi_filtered_sampler" not in diffuse


if __name__ == "__main__":
    check_scene()
    check_wiring()
    print("RTGI upsample OK: odd extents, parallel layers, valid black and unsupported receivers")

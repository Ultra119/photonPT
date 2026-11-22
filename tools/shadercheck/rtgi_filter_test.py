#!/usr/bin/env python3
"""Check display-only filtering on oblique walls, corners and borders."""

import math
from pathlib import Path
import re

import numpy as np


SHADERS = Path(__file__).resolve().parents[2] / "shaders"


def smoothstep(lo, hi, x):
    t = min(max((x - lo) / (hi - lo), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def geometry_weight(delta, normal, tap_normal, footprint, max_chord):
    similarity = float(normal @ tap_normal)
    if similarity < 0.9 or delta @ delta > max_chord ** 2:
        return 0.0
    plane = max(abs(float(delta @ normal)), abs(float(delta @ tap_normal)))
    tolerance = min(max(0.02 + 0.05 * footprint + 0.012 * float(np.linalg.norm(delta)), 0.02), 0.10)
    return (1.0 - smoothstep(tolerance, 2.0 * tolerance, plane)) * smoothstep(0.9, 0.98, similarity)


def check_planes():
    theta = math.radians(80.0)
    normal = np.array([math.sin(theta), 0.0, math.cos(theta)])
    tangent = np.array([-math.cos(theta), 0.0, math.sin(theta)])
    for footprint in (0.01, 0.2, 0.8, 3.0):
        for side in (-1, 1):
            d = 1.2 * side * tangent
            assert math.isclose(geometry_weight(d, normal, normal, footprint, 1.5), 1.0)
            assert geometry_weight(d + 0.5 * normal, normal, normal, footprint, 1.5) == 0.0
            assert geometry_weight(4.5 * d, normal, normal, footprint, 1.5) == 0.0
            assert geometry_weight(d, normal, tangent, footprint, 1.5) == 0.0

    # Extreme grazing angle (87 deg): 8-bit oct-normal quantization (~0.008 rad)
    # across a foreshortened 3.5-block chord remains accepted, while a 0.5-block
    # parallel layer is still strictly rejected.
    grazing_theta = math.radians(87.0)
    g_normal = np.array([math.sin(grazing_theta), 0.0, math.cos(grazing_theta)])
    g_tangent = np.array([-math.cos(grazing_theta), 0.0, math.sin(grazing_theta)])
    quant_angle = 0.008
    q_normal = math.cos(quant_angle) * g_normal + math.sin(quant_angle) * g_tangent
    q_normal /= np.linalg.norm(q_normal)
    chord = 3.5 * g_tangent
    assert geometry_weight(chord, g_normal, q_normal, 0.05, 6.0) > 0.9
    assert geometry_weight(chord + 0.5 * g_normal, g_normal, q_normal, 0.05, 6.0) == 0.0


def normalized_gather(values, positions, normals, center):
    # The dense passes use a Gaussian 3x3, a single center and distinct taps.
    kernel = (0.25, 0.5, 0.25)
    x, y = center
    sum_value = 0.0
    sum_weight = 0.0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < values.shape[1] and 0 <= ny < values.shape[0]):
                continue
            d = positions[ny, nx] - positions[y, x]
            w = kernel[dx + 1] * kernel[dy + 1] * geometry_weight(
                d, normals[y, x], normals[ny, nx], 0.3, 1.0
            )
            sum_value += values[ny, nx] * w
            sum_weight += w
    return sum_value / sum_weight, sum_weight


def check_corner_and_border():
    y, x = np.mgrid[0:7, 0:8]
    positions = np.stack((0.3 * x, 0.3 * y, -64.0 - 0.5 * (x >= 4)), axis=-1)
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]), positions.shape).copy()
    radiance = np.where(x >= 4, 15.0, 0.375)
    for tx, ty in ((0, 0), (7, 6), (3, 3), (4, 3)):
        value, weight = normalized_gather(radiance, positions, normals, (tx, ty))
        assert value == radiance[ty, tx]
        assert 0.25 <= weight < 1.0
    # At a 90-degree corner, sharp normal disagreement alone rejects a tap.
    normals[:, 4:] = [1.0, 0.0, 0.0]
    positions[..., 2] = -64.0
    for tx in (3, 4):
        value, _ = normalized_gather(radiance, positions, normals, (tx, 3))
        assert value == radiance[3, tx]


def check_atrous_footprint_and_dark_wall():
    # Verify 4-pass 3x3 Gaussian à-trous (strides 1, 2, 4, 8) forms a smooth
    # unimodal kernel with radius 15 (31x31 support) and zero ringing/holes.
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    impulse = np.zeros(65, dtype=np.float64)
    impulse[32] = 1.0
    for step in (1, 2, 4, 8):
        nxt = np.zeros_like(impulse)
        for i in range(len(impulse)):
            for d, w in ((-1, kernel[0]), (0, kernel[1]), (1, kernel[2])):
                j = i + d * step
                if 0 <= j < len(impulse):
                    nxt[i] += w * impulse[j]
        impulse = nxt
    assert math.isclose(float(impulse.sum()), 1.0, rel_tol=1e-12)
    # Strictly positive across [-15, +15] and monotonically non-increasing from center.
    for offset in range(15):
        assert impulse[32 + offset] > 0.0
        assert impulse[32 + offset] >= impulse[32 + offset + 1] - 1e-12
    assert impulse[32 + 16] == 0.0


def check_wiring():
    source = (SHADERS / "program/rtgi/rtgi_filter.csh").read_text(encoding="utf-8")
    images = set(re.findall(r"uniform image2D (\w+);", source))
    assert images == {"rtgi_filter_inter_img", "rtgi_raw_img", "rtgi_filtered_img"}
    assert "imageLoad(" not in source
    assert source.count("frameCounter") == 2  # uniform and parity selection
    assert "frameCounter & 1" in source
    assert "rtgi_geometry_weight(" in source and "rtgi_mean_variance(stats)" in source
    assert "rtgi_atrous_step(" in source
    assert "copy_through" not in source  # zero-variance dark pixels must not bypass spatial smoothing


if __name__ == "__main__":
    check_wiring()
    check_planes()
    check_corner_and_border()
    check_atrous_footprint_and_dark_wall()
    print("RTGI filter OK: immutable history, 4-pass multi-scale a-trous, oblique walls, corners and border normalization")

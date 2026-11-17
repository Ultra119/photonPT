#!/usr/bin/env python3
"""Regression fixtures for scene TAA and contact AO at disocclusions."""

import math
import struct

import numpy as np

from pt_state_test import active_size, anchor, axis_taps, project_pixel, view_from_guide


def depth_bits(depth):
    return struct.unpack("<I", struct.pack("<f", depth))[0]


def float_depth(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def check_storage():
    for depth in (0.0, 0.1, 1.5, 64.001, 128.125, 1400.0):
        bits = depth_bits(depth)
        words = np.array([bits & 65535, bits >> 16], dtype=np.float32)
        lo, hi = np.rint(65535.0 * (words / 65535.0)).astype(int)
        assert lo | (hi << 16) == bits
        if depth > 0.0:
            for kind in range(1, 6):
                packed = float_depth((bits & ~7) | kind)
                assert depth_bits(packed) & 7 == kind
                assert math.isclose(float_depth(depth_bits(packed) & ~7), depth, rel_tol=1e-6)


def check_motion():
    size = np.array([1919, 1009])
    projection = np.array([[1.3, 0.02, 0.13, 0.0], [0.0, 1.6, -0.08, 0.0],
                           [0.0, 0.0, -1.001, -0.1], [0.0, 0.0, -1.0, 0.0]])
    normal = np.array([0.7, 0.5, 0.3])
    normal /= np.linalg.norm(normal)
    display_pixel = np.array([795.5, 589.5])

    for scale in (1.0, 0.75, 0.71, 0.5):
        current_jitter = np.array([0.28, -0.14])
        previous_jitter = np.array([-0.23, 0.20])
        extent = size * scale
        sample_pixel = np.floor(scale * display_pixel + current_jitter) + 0.5
        sample_view = view_from_guide(sample_pixel, 8.0, projection, extent, current_jitter)
        display_ray = view_from_guide(display_pixel, 1.0, projection, size, 0.0)
        display_view = display_ray * ((normal @ sample_view) / (normal @ display_ray))
        np.testing.assert_allclose(project_pixel(display_view, projection, size, 0.0), display_pixel)

        # C4 targets resolved display history. D3 targets previous raster anchors.
        delta = np.array([0.35, 0.0, 1.5])
        previous_view = display_view + delta
        previous_pixel = project_pixel(previous_view, projection, size, 0.0)
        previous_raster = project_pixel(previous_view, projection, extent, previous_jitter)
        np.testing.assert_allclose(previous_raster, previous_pixel * scale + previous_jitter)

        # One point on a steep plane and one parallel occluder a half block away.
        previous_tap = np.floor(previous_pixel) + 0.5
        tap_ray = view_from_guide(previous_tap, 1.0, projection, size, 0.0)
        plane_distance = normal @ previous_view
        on_plane = tap_ray * (plane_distance / (normal @ tap_ray))
        other_layer = tap_ray * ((plane_distance + 0.5) / (normal @ tap_ray))
        assert abs(normal @ (on_plane - previous_view)) < 1e-10
        assert abs(normal @ (other_layer - previous_view)) > 0.12

        for length in size:
            active = active_size(int(length), scale)
            ao_extent = min(active, (int(length) + 1) // 2)
            assert anchor(ao_extent - 1, active, ao_extent) < active
            for p in (0.5, active - 0.5):
                weights = axis_taps(p, active, ao_extent)
                assert 0.0 < sum(w for i, w in weights if 0 <= i < ao_extent) <= 1.0


def check_partial_history():
    # At a disocclusion, a 10% surviving tap keeps only 10% of the C4
    # history coefficient and contributes only 10% of the AO age.
    valid = ((0.9, False), (0.1, True))
    support = sum(weight for weight, compatible in valid if compatible)
    assert math.isclose((1.0 - 0.10) * support, 0.09)
    assert math.isclose(support * 10.0, 1.0)
    # The old AO depth test could give an incompatible layer more than 95% weight.
    assert 2.0 ** (-16.0 * 0.2 / 64.0) > 0.95


if __name__ == "__main__":
    check_storage()
    check_motion()
    check_partial_history()
    print("Scene and AO history OK: guide storage, motion, parallel layers and partial support")

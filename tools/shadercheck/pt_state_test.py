#!/usr/bin/env python3
"""Numerical and storage checks for registered RTGI temporal state."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from properties_lint import check_image_directives, preprocess_properties, read_settings_defines


SHADERS = Path(__file__).resolve().parents[2] / "shaders"


def active_size(size, scale):
    return min(size, max(0, math.ceil(np.float32(size) * np.float32(scale) - 0.5)))


def anchor(cell, full, gi):
    return (cell * full // gi + (cell + 1) * full // gi) // 2


def axis_taps(position, full, gi):
    cell = ((int(position) + 1) * gi - 1) // full
    base = cell - int(position < anchor(cell, full, gi) + 0.5)
    lo = anchor(max(base, 0), full, gi) + 0.5
    hi = anchor(min(base + 1, gi - 1), full, gi) + 0.5
    if base < 0:
        lo -= full / gi
    if base + 1 >= gi:
        hi += full / gi
    fraction = (position - lo) / (hi - lo)
    return ((base, 1.0 - fraction), (base + 1, fraction))


def check_anchors():
    for size in (1, 3, 7, 1280, 1919, 1920, 1009):
        for scale in (0.5, 0.71, 0.75, 1.0):
            full = active_size(size, scale)
            assert full == sum(float(x) + 0.5 < np.float32(size) * np.float32(scale)
                               for x in range(size))
            for divisor in (1, 2, 4):
                gi = active_size(size // divisor, scale)
                if gi == 0:
                    continue
                anchors = [anchor(i, full, gi) for i in range(gi)]
                assert len(set(anchors)) == gi
                for i, pixel in enumerate(anchors):
                    assert (i * full // gi <= pixel < (i + 1) * full // gi)
                    assert axis_taps(pixel + 0.5, full, gi) == ((i, 1.0), (i + 1, 0.0))
                for p in range(full):
                    taps = axis_taps(p + 0.5, full, gi)
                    assert all(0.0 <= w <= 1.0 for _, w in taps)
                    assert sum(w for i, w in taps if 0 <= i < gi) > 0.0
    assert active_size(1009, 0.75) == 757


def project_pixel(position, projection, extent, jitter):
    clip = projection @ np.r_[position, 1.0]
    return (clip[:2] / clip[3] * 0.5 + 0.5) * extent + jitter


def view_from_guide(pixel, depth, projection, extent, jitter):
    ndc = 2.0 * (pixel - jitter) / extent - 1.0
    origin = projection[:, 3] - depth * projection[:, 2]
    matrix = projection[:2, :2] - np.outer(ndc, projection[3, :2])
    rhs = ndc * origin[3] - origin[:2]
    return np.r_[np.linalg.solve(matrix, rhs), -depth]


def check_reprojection():
    projection = np.array([[1.2, 0.02, 0.13, 0.0], [-0.01, 1.5, -0.08, 0.0],
                           [0.0, 0.0, -1.0001, -0.1], [0.0, 0.0, -1.0, 0.0]])
    for size in (np.array([1919, 1009]), np.array([1280, 720])):
        for scale, gain in ((1.0, 0.0), (1.0, 0.66), (0.71, 1.0), (0.75, 1.0)):
            extent = size * scale
            jitter = np.array([-0.42, 0.17]) * size / size[0] * gain
            previous_jitter = np.array([0.47, -0.37]) * size / size[0] * gain
            pixel = np.array([458.5, 151.5])
            for depth in (0.1, 5.0, 64.0, 256.0):
                position = view_from_guide(pixel, depth, projection, extent, jitter)
                previous_pixel = project_pixel(position, projection, extent, previous_jitter)
                np.testing.assert_allclose(previous_pixel, pixel + previous_jitter - jitter, atol=1e-10)
                np.testing.assert_allclose(
                    view_from_guide(previous_pixel, depth, projection, extent, previous_jitter),
                    position, atol=1e-10,
                )
    # Split camera uniforms retain small movement around a large world coordinate.
    current, previous = 29876544.0025, 29876543.9995
    split = (math.floor(current) - math.floor(previous)
             + np.float32(current % 1) - np.float32(previous % 1))
    assert abs(split - (current - previous)) < 1e-6
    assert np.float32(current) == np.float32(previous)


def check_weighted_moments():
    samples = np.array([0.0, 0.8, 12.0, 0.75, 0.0, 0.75])
    alphas = (1.0, 0.5, 1.0 / 3.0, 0.21, 0.098, 0.17)
    mean = variance = q = 0.0
    weights = np.zeros(len(samples))
    for i, (x, a) in enumerate(zip(samples, alphas)):
        delta = x - mean
        mean += a * delta
        variance = (1.0 - a) * (variance + a * delta ** 2)
        q = (1.0 - a) ** 2 * q + a ** 2
        weights *= 1.0 - a
        weights[i] = a
        assert math.isclose(mean, weights @ samples)
        assert math.isclose(variance, weights @ (samples - mean) ** 2)
        assert math.isclose(q, weights @ weights)
    assert 0.0 < q < 1.0
    count = len(samples)
    assert math.isclose(np.var(samples) / (count - 1), np.var(samples, ddof=1) / count)


@dataclass
class State:
    mean: float
    variance: float
    q: float
    age: float
    evidence: float = 0.0

    def advance(self, sample, support=1.0, neighbors=0, rays=1, nbr_mean=None):
        if not math.isfinite(sample) or sample < 0.0:
            self.evidence = 0.0
            return 0.0

        age = min(self.age * support + 1.0, 128.0 / rays)
        alpha = max(1.0 / age, 0.01)
        delta = sample - self.mean
        evidence = 0.0
        adaptive = False
        nbr_count = neighbors + 1
        if support >= 0.65 and self.age >= 6.0 and nbr_count >= 4:
            mean_obs = sample if nbr_mean is None else nbr_mean
            nbr_delta = mean_obs - self.mean
            sigma = math.sqrt(self.variance / max(1.0 - self.q, 1e-5))
            nbr_sigma = sigma / math.sqrt(nbr_count)
            threshold = max(0.001, 0.2 * max(mean_obs, self.mean), 3.0 * nbr_sigma)
            if abs(nbr_delta) > threshold:
                direction = math.copysign(1.0, nbr_delta)
                evidence = min(max(self.evidence * direction + 1.0, 1.0), 3.0) * direction
                if abs(evidence) >= 3.0:
                    alpha = max(alpha, 0.30)
                    age = min(age, max(1.0 / alpha, 6.0))
                    adaptive = True
        self.mean += alpha * delta
        self.variance = (
            ((1.0 - alpha) ** 2) * self.variance
            if adaptive
            else (1.0 - alpha) * (self.variance + alpha * delta ** 2)
        )
        self.q = (1.0 - alpha) ** 2 * self.q + alpha ** 2
        self.age = age
        self.evidence = evidence
        return alpha


def check_signal_replay():
    settled = State(0.8, 0.0, 1.0, 1.0)
    for _ in range(300):
        settled.advance(0.8)
    assert settled.mean == 0.8 and settled.variance == 0.0
    assert settled.age == 128.0

    small_step = 1.0302734375
    assert float(np.float16(1.0 + 0.01 * (small_step - 1.0))) == 1.0
    stable = State(1.0, 0.0, 0.01, 128.0)
    for _ in range(120):
        stable.advance(small_step)
    assert stable.mean > 1.02

    dark = State(0.0, 0.0, 0.01, 128.0)
    assert dark.advance(12.0) == 0.01
    assert math.isclose(dark.mean, 0.12)
    for invalid in (float("nan"), float("inf"), -1.0):
        before = (dark.mean, dark.variance, dark.q, dark.age)
        assert dark.advance(invalid) == 0.0
        assert (dark.mean, dark.variance, dark.q, dark.age) == before
    assert dark.advance(0.0) == 0.01

    # Consecutive black samples are ordinary observations in this stationary
    # 8% Bernoulli signal, even when the accumulated mean is well established.
    sparse = State(0.96, 12.0 ** 2 * 0.08 * 0.92, 0.01, 128.0)
    for _ in range(10):
        assert sparse.advance(0.0, neighbors=8) == 0.01

    # Stationary 8% Bernoulli Monte Carlo with 9 independent pixels per 3x3:
    # false adaptive resets must remain well below 1%.
    rng = np.random.default_rng(2026)
    stationary = State(0.96, 12.0 ** 2 * 0.08 * 0.92, 0.01, 128.0)
    false_resets = 0
    for _ in range(2000):
        patch = (rng.random(9) < 0.08).astype(float) * 12.0
        a = stationary.advance(float(patch[0]), neighbors=8, nbr_mean=float(patch.mean()))
        if a > 0.05:
            false_resets += 1
    assert false_resets / 2000.0 < 0.01, false_resets

    changed = State(1.0, 0.0, 0.01, 128.0)
    assert changed.advance(0.2, neighbors=8) == 0.01
    assert changed.advance(0.2, neighbors=8) == 0.01
    assert changed.advance(0.2, neighbors=8) == 0.30

    # Torch broken with realistic noisy history (frame_sigma = 0.60): must reach
    # >= 90% response within 12 frames without variance self-locking.
    broken = State(1.0, 0.36 * 0.99, 0.01, 128.0)
    for _ in range(12):
        broken.advance(0.0, neighbors=8, nbr_mean=0.0)
    assert broken.mean <= 0.10, broken.mean

    # Torch placed with noisy raw observations: must reach >= 90% within 12 frames.
    placed = State(0.0, 0.0025 * 0.99, 0.01, 128.0)
    for _ in range(12):
        patch = np.clip(1.0 + rng.normal(0.0, 0.35, 9), 0.0, None)
        placed.advance(float(patch[0]), neighbors=8, nbr_mean=float(patch.mean()))
    assert placed.mean >= 0.90, placed.mean

    # Dim bounced light (0.004 linear, clearly visible after gamma/exposure) must
    # also adapt cleanly when occluded instead of locking behind a high floor.
    dim_bounce = State(0.004, (0.002 ** 2) * 0.99, 0.01, 128.0)
    for _ in range(12):
        dim_bounce.advance(0.0, neighbors=8, nbr_mean=0.0)
    assert dim_bounce.mean <= 0.0006, dim_bounce.mean

    unsupported = State(1.0, 0.0, 0.01, 128.0)
    assert unsupported.advance(2.0, support=0.05) > 0.1
    assert unsupported.age < 8.0


def check_images():
    source = (SHADERS / "shaders.properties").read_text(encoding="utf-8")
    declared = {
        "rtgi_history_img": "rgba32f", "rtgi_accum_img": "rgba32f",
        "rtgi_stats_even_img": "rgba32f", "rtgi_stats_odd_img": "rgba32f",
        "rtgi_guide_even_img": "rgba32ui", "rtgi_guide_odd_img": "rgba32ui",
        "rtgi_frame_state_img": "rgba32ui",
    }
    defaults = read_settings_defines()
    for resolution in ("0", "1", "2"):
        for debug in ("GI_DEBUG_OFF", "GI_DEBUG_RAW", "GI_DEBUG_REJECT", "GI_DEBUG_HIT", "GI_DEBUG_RESET", "GI_DEBUG_EMITTER"):
            options = {"RTGI_RESOLUTION": resolution, "GI_DEBUG": debug}
            props = preprocess_properties(options)
            images = dict(line.split("=", 1) for line in props.splitlines()
                          if line.startswith("image."))
            images = {key.strip()[6:]: value.split() for key, value in images.items()}
            for name, format_name in declared.items():
                assert images[name][2] == format_name, (name, resolution, debug)
            assert "bufferObject.3 = 32 true " in props
            assert "bufferObject.4 = " in props
            assert images["rtgi_frame_state_img"][4:] == ["false", "false", "5", "2"]
            assert ("rtgi_state_img" in images) == (debug == "GI_DEBUG_RESET")
            assert ("rtgi_filter_inter_img" in images) == (debug == "GI_DEBUG_RAW")
            assert images["voxel_shape_img"][2:] == images["voxel_img"][2:]
            assert "cloud_light_a_img" in images and "cloud_light_b_img" in images
            assert len(images) == (14 if debug == "GI_DEBUG_OFF" else 15)
            errors, _ = check_image_directives(source, props, {**defaults, **options})
            assert not errors, errors

            props_no_restir = preprocess_properties(options, {"RTGI_RESTIR_DI"})
            imgs_no_restir = {line.split("=", 1)[0].strip()[6:] for line in props_no_restir.splitlines()
                              if line.startswith("image.")}
            assert "bufferObject.3" not in props_no_restir
            assert len(imgs_no_restir) == (14 if debug == "GI_DEBUG_OFF" else 15)


def main():
    check_anchors()
    check_reprojection()
    check_weighted_moments()
    check_signal_replay()
    check_images()
    print("RTGI temporal state OK: raster anchors, jitter, weighted moments, replay and image layouts")


if __name__ == "__main__":
    main()

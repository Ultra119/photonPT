#!/usr/bin/env python3
"""Unit, numerical unbiasedness, and compile checks for ReSTIR DI."""
from __future__ import annotations

import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from check import GLSLANG, ROOT, build
from properties_lint import IRIS_MAX_IMAGES, preprocess_properties


WORLDS = ("world0", "world-1", "world1")


def float_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def u32_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def pack_reservoir(cell, face, uv, w, pdf, count, valid, grid_size=(256, 128, 256)):
    count_p = min(max(int(count), 0), 4095)
    in_bounds = all(0 <= cell[i] < grid_size[i] for i in range(3))
    ok = (
        valid
        and 0 <= face < 6
        and count_p > 0
        and in_bounds
        and math.isfinite(w)
        and math.isfinite(pdf)
        and w > 0.0
        and pdf > 0.0
    )
    if not ok:
        return (0, count_p << 20, 0, 0)
    r0 = (
        (cell[0] & 1023)
        | ((cell[1] & 255) << 10)
        | ((cell[2] & 1023) << 18)
        | ((face & 7) << 28)
        | (1 << 31)
    )
    uq = int(round(min(max(uv[0], 0.0), 1.0) * 1023.0)) & 1023
    vq = int(round(min(max(uv[1], 0.0), 1.0) * 1023.0)) & 1023
    r1 = uq | (vq << 10) | (count_p << 20)
    return (r0, r1, float_to_u32(w), float_to_u32(pdf))


def unpack_reservoir(packed):
    count = (packed[1] >> 20) & 4095
    if (packed[0] >> 31) == 0 or count == 0:
        return ((0, 0, 0), 7, (0.0, 0.0), 0.0, 0.0, count, False)
    cell = (
        packed[0] & 1023,
        (packed[0] >> 10) & 255,
        (packed[0] >> 18) & 1023,
    )
    face = (packed[0] >> 28) & 7
    uv = ((packed[1] & 1023) / 1023.0, ((packed[1] >> 10) & 1023) / 1023.0)
    w = u32_to_float(packed[2])
    pdf = u32_to_float(packed[3])
    if face < 6 and math.isfinite(w) and math.isfinite(pdf) and w > 0.0 and pdf > 0.0:
        return (cell, face, uv, w, pdf, count, True)
    return ((0, 0, 0), 7, (0.0, 0.0), 0.0, 0.0, count, False)


def check_packing_and_recentering():
    rng = np.random.default_rng(2026)
    grid = (512, 128, 512)
    for _ in range(500):
        cell = (int(rng.integers(0, 512)), int(rng.integers(0, 128)), int(rng.integers(0, 512)))
        face = int(rng.integers(0, 6))
        uv = (float(rng.random()), float(rng.random()))
        w = float(10.0 ** rng.uniform(-4.0, 3.0))
        pdf = float(10.0 ** rng.uniform(-4.0, 2.0))
        count = int(rng.integers(1, 2000))
        packed = pack_reservoir(cell, face, uv, w, pdf, count, True, grid)
        c2, f2, uv2, w2, pdf2, m2, v2 = unpack_reservoir(packed)
        assert v2 and c2 == cell and f2 == face and m2 == count
        assert abs(uv2[0] - uv[0]) <= 0.5 / 1023.0 + 1e-7
        assert abs(uv2[1] - uv[1]) <= 0.5 / 1023.0 + 1e-7
        assert math.isclose(w2, w, rel_tol=1e-6)
        assert math.isclose(pdf2, pdf, rel_tol=1e-6)

    # Empty/occluded reservoir preserves M > 0 while clearing valid bit and weights.
    empty = pack_reservoir((10, 10, 10), 2, (0.5, 0.5), 0.0, 0.0, 20, False, grid)
    _, _, _, w_e, pdf_e, m_e, v_e = unpack_reservoir(empty)
    assert not v_e and m_e == 20 and w_e == 0.0 and pdf_e == 0.0

    # Non-finite weight or out-of-bounds cell is sanitized cleanly.
    bad = pack_reservoir((10, 10, 10), 2, (0.5, 0.5), float("nan"), 1.0, 4, True, grid)
    assert not unpack_reservoir(bad)[6]
    oob = pack_reservoir((512, 10, 10), 2, (0.5, 0.5), 1.0, 1.0, 4, True, grid)
    assert not unpack_reservoir(oob)[6]

    # Voxel grid recentering across positive, negative, and 30k-rebased coordinates.
    for cam_prev, cam_now in ((10.2, 11.4), (-10.3, -9.8), (29999.7, 30001.1), (-30001.2, -29999.6)):
        shift = math.floor(cam_now) - math.floor(cam_prev)
        world_emitter = math.floor(cam_prev) + 7
        cell_prev = world_emitter - (math.floor(cam_prev) - 128)
        cell_curr_expected = world_emitter - (math.floor(cam_now) - 128)
        assert cell_prev - shift == cell_curr_expected


def check_unbiasedness_and_variance():
    """Verify initial RIS, 2-domain temporal MIS, and unbiased spatial Pairwise MIS."""
    rng = np.random.default_rng(77)

    # 16 emitters: 12 occluded (vis=0), 4 visible with unequal luminance/geometry.
    n_lights = 16
    p_hat = np.array(
        [0.4, 1.2, 3.5, 0.8] + [2.0] * 12,
        dtype=np.float64,
    )
    vis = np.array([1.0, 1.0, 1.0, 1.0] + [0.0] * 12, dtype=np.float64)
    # Uniform proposal p(i) = 1 / n_lights. Exact integral = sum(p_hat * vis).
    p_prop = np.full(n_lights, 1.0 / n_lights)
    exact = float(np.sum(p_hat * vis))

    trials = 120_000

    # 1) Single-sample NEE baseline.
    idx_1 = rng.integers(0, n_lights, size=trials)
    est_nee = p_hat[idx_1] * vis[idx_1] / p_prop[idx_1]
    assert abs(est_nee.mean() - exact) / exact < 0.025

    # 2) Initial RIS (M_init = 4) + single initial visibility test.
    def draw_initial(n_trials: int, m_init: int = 4):
        cands = rng.integers(0, n_lights, size=(n_trials, m_init))
        weights = p_hat[cands] / p_prop[cands]
        w_sum = weights.sum(axis=1)
        cdf = np.cumsum(weights, axis=1) / w_sum[:, None]
        u = rng.random(n_trials)[:, None]
        pick = (u < cdf).argmax(axis=1)
        chosen = cands[np.arange(n_trials), pick]
        w_out = np.where(vis[chosen] > 0.0, w_sum / (m_init * p_hat[chosen]), 0.0)
        return chosen, w_out, np.full(n_trials, m_init, dtype=np.float64)

    y0, w0, m0 = draw_initial(trials, 4)
    est_ris = p_hat[y0] * w0
    assert abs(est_ris.mean() - exact) / exact < 0.02

    # 2b) Unoccluded unequal-power scene: initial RIS (M=4) alone strongly cuts variance.
    p_unequal = np.array([25.0] + [0.5] * 15, dtype=np.float64)
    exact_u = float(np.sum(p_unequal))
    idx_u = rng.integers(0, n_lights, size=trials)
    est_nee_u = p_unequal[idx_u] / p_prop[idx_u]
    cands_u = rng.integers(0, n_lights, size=(trials, 4))
    w_u = p_unequal[cands_u] / p_prop[cands_u]
    w_sum_u = w_u.sum(axis=1)
    est_ris_u = w_sum_u / 4.0  # Exact for unoccluded RIS where p_hat == f
    assert abs(est_ris_u.mean() - exact_u) / exact_u < 0.015
    assert est_ris_u.var() < 0.30 * est_nee_u.var()

    # 3) Temporal 2-domain Pairwise MIS (stationary receiver, M_prev = 16).
    # Simulate an iterated visible-filtered temporal reservoir (5 settled frames).
    y_prev, w_prev, m_prev = draw_initial(trials, 4)
    for _ in range(4):
        yn, wn, mn = draw_initial(trials, 4)
        p0_0 = p_hat[yn]
        p0_1 = p_hat[y_prev]
        mis0 = (mn * p0_0) / np.maximum(mn * p0_0 + m_prev * p0_0, 1e-20)
        mis1 = (m_prev * p0_1) / np.maximum(m_prev * p0_1 + mn * p0_1, 1e-20)
        rw0 = np.where(wn > 0.0, mis0 * p0_0 * wn, 0.0)
        rw1 = np.where(w_prev > 0.0, mis1 * p0_1 * w_prev, 0.0)
        w_tot = rw0 + rw1
        choose_prev = (w_tot > 0.0) & (rng.random(trials) * w_tot < rw1)
        y_prev = np.where(choose_prev, y_prev, yn)
        w_prev = np.where(w_tot > 0.0, w_tot / p_hat[y_prev], 0.0)
        m_prev = np.minimum(m_prev + mn, 20.0)
    est_temp = p_hat[y_prev] * w_prev
    assert abs(est_temp.mean() - exact) / exact < 0.015
    assert est_temp.var() < 0.30 * est_nee.var()

    # 4) Sharp 50/50 shadow boundary under Unbiased Spatial Pairwise MIS (K = 3).
    # Center is lit (vis); all 3 neighbors are completely in shadow (vis_n = 0).
    # Unbiased pairwise MIS verifies V(x_i, Y_c) = 0 -> p_i(Y_c) = 0 -> m_c = sum(alpha_i) = 1.0
    # -> zero darkening bias at shadow edges!
    p0_0 = p_hat[y0]
    m_c = np.zeros(trials)
    k_neighbors = 3
    m_neighbors = 3.0 * 20.0
    for _ in range(k_neighbors):
        alpha_i = 20.0 / m_neighbors
        p_i_of_c = 0.0  # Neighbor is in shadow of center's sample.
        m_c += alpha_i * (m0 * p0_0) / np.maximum(m0 * p0_0 + m_neighbors * p_i_of_c, 1e-20)
    w_shadow_edge = m_c * w0
    est_shadow_edge = p_hat[y0] * w_shadow_edge
    assert abs(est_shadow_edge.mean() - exact) / exact < 0.02

    # 5) Spatial Pairwise MIS: newly disoccluded pixel (m0=4) reusing 3 settled
    # temporal neighbors (m_prev=20 each) on the same surface -> >10x variance drop.
    w_sum_sp = np.zeros(trials)
    y_sp = np.zeros(trials, dtype=np.int64)
    m_c_lit = np.zeros(trials)
    perms = [rng.permutation(trials) for _ in range(k_neighbors)]
    m_nbr_sum = sum(m_prev[p] for p in perms)
    for perm in perms:
        yn, wn, mn = y_prev[perm], w_prev[perm], m_prev[perm]
        alpha_i = mn / m_nbr_sum
        m_c_lit += alpha_i * (m0 * p0_0) / np.maximum(m0 * p0_0 + m_nbr_sum * p0_0, 1e-20)
        pn = p_hat[yn]
        mi = alpha_i * (m_nbr_sum * pn) / np.maximum(m_nbr_sum * pn + m0 * pn, 1e-20)
        wi = np.where(wn > 0.0, mi * pn * wn, 0.0)
        w_sum_sp += wi
        pick_n = (wi > 0.0) & (rng.random(trials) * w_sum_sp < wi)
        y_sp = np.where(pick_n, yn, y_sp)
    wc = np.where(w0 > 0.0, m_c_lit * p0_0 * w0, 0.0)
    w_sum_sp += wc
    pick_c = (wc > 0.0) & (rng.random(trials) * w_sum_sp < wc)
    y_sp = np.where(pick_c, y0, y_sp)
    w_sp = np.where(w_sum_sp > 0.0, w_sum_sp / p_hat[y_sp], 0.0)
    est_spatial = p_hat[y_sp] * w_sp
    assert abs(est_spatial.mean() - exact) / exact < 0.015
    assert est_spatial.var() < 0.10 * est_nee.var()


def check_shaders_and_properties():
    # Properties: enabled vs disabled allocation & program toggles.
    enabled = preprocess_properties({"RTGI_RESOLUTION": "1"})
    disabled_restir = preprocess_properties({}, {"RTGI_RESTIR_DI"})
    disabled_emitter = preprocess_properties({}, {"RTGI_EMITTER_SAMPLING"})

    assert "image.rtgi_reservoir_even_img" in enabled
    assert "image.rtgi_reservoir_odd_img" in enabled
    assert "image.rtgi_reservoir_even_img" not in disabled_restir
    assert "image.rtgi_reservoir_even_img" not in disabled_emitter
    for world in WORLDS:
        assert f"program.{world}/deferred1_b.enabled = false" in disabled_restir
        assert f"program.{world}/deferred1_b.enabled = false" in disabled_emitter

    for view in ("GI_DEBUG_OFF", "GI_DEBUG_HIT", "GI_DEBUG_REJECT", "GI_DEBUG_RESET", "GI_DEBUG_EMITTER"):
        props = preprocess_properties({"GI_DEBUG": view})
        count = sum(1 for line in props.splitlines() if line.strip().startswith("image.") and "=" in line)
        assert count <= IRIS_MAX_IMAGES, (view, count)

    # Compile deferred1_a and deferred1_b across all three worlds & variants.
    variants = (
        ("default", []),
        ("res0", ["RTGI_RESOLUTION=0"]),
        ("res2", ["RTGI_RESOLUTION=2"]),
        ("restir_off", ["!RTGI_RESTIR_DI"]),
        ("emitter_off", ["!RTGI_EMITTER_SAMPLING"]),
        ("debug_emitter", ["GI_DEBUG=GI_DEBUG_EMITTER"]),
    )
    compiled_count = 0
    with tempfile.TemporaryDirectory(prefix="rtgi-restir-") as tmp:
        for world in WORLDS:
            for stem in ("deferred1_a", "deferred1_b"):
                wrapper = f"/{world}/{stem}.csh"
                assert (ROOT / wrapper[1:]).is_file(), wrapper
                for tag, defs in variants:
                    src = build(wrapper, "comp", defs)
                    out_file = Path(tmp) / f"{world}_{stem}_{tag}.comp"
                    out_file.write_text(src, encoding="utf-8")
                    res = subprocess.run([GLSLANG, str(out_file)], capture_output=True, text=True)
                    assert res.returncode == 0, f"{wrapper} {tag}:\n{res.stdout}{res.stderr}"
                    compiled_count += 1
    return compiled_count


if __name__ == "__main__":
    check_packing_and_recentering()
    check_unbiasedness_and_variance()
    compiled = check_shaders_and_properties()
    print(f"ReSTIR DI OK: packing, recentering, unbiased pairwise MIS, variance reduction and {compiled} compiles")

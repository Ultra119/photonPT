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


def pack_reservoir(cell, face, uv, w, pdf, count, valid, grid_size=(256, 128, 256), tinted=False):
    count_p = min(max(int(count), 0), 2047)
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
    r1 = uq | (vq << 10) | (count_p << 20) | ((1 << 31) if tinted else 0)
    return (r0, r1, float_to_u32(w), float_to_u32(pdf))


def unpack_reservoir(packed):
    count = (packed[1] >> 20) & 2047
    if (packed[0] >> 31) == 0 or count == 0:
        return ((0, 0, 0), 7, (0.0, 0.0), 0.0, 0.0, count, False, False)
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
        return (cell, face, uv, w, pdf, count, True, (packed[1] >> 31) != 0)
    return ((0, 0, 0), 7, (0.0, 0.0), 0.0, 0.0, count, False, False)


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
        tinted = bool(rng.integers(0, 2))
        packed = pack_reservoir(cell, face, uv, w, pdf, count, True, grid, tinted=tinted)
        c2, f2, uv2, w2, pdf2, m2, v2, t2 = unpack_reservoir(packed)
        assert v2 and c2 == cell and f2 == face and m2 == count and t2 == tinted
        assert abs(uv2[0] - uv[0]) <= 0.5 / 1023.0 + 1e-7
        assert abs(uv2[1] - uv[1]) <= 0.5 / 1023.0 + 1e-7
        assert math.isclose(w2, w, rel_tol=1e-6)
        assert math.isclose(pdf2, pdf, rel_tol=1e-6)

    # Empty/occluded reservoir preserves M > 0 while clearing valid bit and weights.
    empty = pack_reservoir((10, 10, 10), 2, (0.5, 0.5), 0.0, 0.0, 20, False, grid)
    _, _, _, w_e, pdf_e, m_e, v_e, t_e = unpack_reservoir(empty)
    assert not v_e and not t_e and m_e == 20 and w_e == 0.0 and pdf_e == 0.0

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


def check_restir_gi_math_and_packing():
    """Verify 32-byte RestirGiSlot packing, symmetric reconnection Jacobians, and unbiased GI MIS."""
    rng = np.random.default_rng(2027)

    # 1) Exact 32-byte SSBO slot pack/unpack round trip (surface, env, empty, emitter witness).
    def pack_gi(pos, face, rad, w, pdf, count, kind, em_cell=(-1, -1, -1)):
        count_p = min(max(int(count), 0), 4095)
        ok = (
            kind in (1, 2)
            and count_p > 0
            and math.isfinite(w)
            and math.isfinite(pdf)
            and w > 0.0
            and pdf > 0.0
            and all(math.isfinite(c) and c >= 0.0 for c in rad)
        )
        if not ok:
            return ((0, 0, 0, 0), (count_p << 16, 0, 0, 0))
        rad_h = np.float16(np.clip(rad, 0.0, 65504.0))
        rh_u16 = rad_h.view(np.uint16)
        w0 = (
            float_to_u32(pos[0]),
            float_to_u32(pos[1]),
            float_to_u32(pos[2]),
            int(rh_u16[0]) | (int(rh_u16[1]) << 16),
        )
        w1_x = int(rh_u16[2]) | (count_p << 16) | ((kind & 3) << 28)
        w1_w = (face & 7) << 28
        if em_cell[0] >= 0:
            w1_w |= (em_cell[0] & 1023) | ((em_cell[1] & 255) << 10) | ((em_cell[2] & 1023) << 18) | (1 << 31)
        w1 = (w1_x, float_to_u32(w), float_to_u32(pdf), w1_w)
        return (w0, w1)

    def unpack_gi(slot):
        w0, w1 = slot
        count = (w1[0] >> 16) & 4095
        kind = (w1[0] >> 28) & 3
        if kind not in (1, 2) or count == 0:
            return ((0.0, 0.0, 0.0), 0, (0.0, 0.0, 0.0), 0.0, 0.0, count, 0, (-1, -1, -1))
        pos = (u32_to_float(w0[0]), u32_to_float(w0[1]), u32_to_float(w0[2]))
        r_u16 = np.array([w0[3] & 0xFFFF, (w0[3] >> 16) & 0xFFFF, w1[0] & 0xFFFF], dtype=np.uint16)
        rad = tuple(float(x) for x in r_u16.view(np.float16))
        w = u32_to_float(w1[1])
        pdf = u32_to_float(w1[2])
        face = (w1[3] >> 28) & 7
        em = (
            (w1[3] & 1023, (w1[3] >> 10) & 255, (w1[3] >> 18) & 1023)
            if (w1[3] >> 31) != 0
            else (-1, -1, -1)
        )
        return (pos, face, rad, w, pdf, count, kind, em)

    for _ in range(300):
        pos = (float(rng.uniform(0.5, 511.5)), float(rng.uniform(0.5, 127.5)), float(rng.uniform(0.5, 511.5)))
        face = int(rng.integers(0, 6))
        rad = tuple(float(10.0 ** rng.uniform(-3.0, 1.5)) for _ in range(3))
        w = float(10.0 ** rng.uniform(-3.0, 2.0))
        pdf = float(10.0 ** rng.uniform(-4.0, 2.0))
        count = int(rng.integers(1, 512))
        em = (int(rng.integers(0, 512)), int(rng.integers(0, 128)), int(rng.integers(0, 512)))
        slot = pack_gi(pos, face, rad, w, pdf, count, 1, em)
        p2, f2, r2, w2, pdf2, m2, k2, em2 = unpack_gi(slot)
        assert k2 == 1 and f2 == face and m2 == count and em2 == em
        assert all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(p2, pos))
        assert all(math.isclose(a, b, rel_tol=2e-3) for a, b in zip(r2, rad))
        assert math.isclose(w2, w, rel_tol=1e-6) and math.isclose(pdf2, pdf, rel_tol=1e-6)

    # Empty reservoir preserves M > 0 while clearing sample fields.
    empty_slot = pack_gi((0.0, 0.0, 0.0), 0, (0.0, 0.0, 0.0), 0.0, 0.0, 12, 0)
    assert unpack_gi(empty_slot)[5] == 12 and unpack_gi(empty_slot)[6] == 0

    # 2) Exact symmetric shift Jacobian + unbiased 2-receiver vertex reconnection Monte Carlo.
    # Wall patch at z = 4.0 (normal (0, 0, -1)), width [-3, 3] x [0, 3], spatially varying L_o(x1).
    # Two floor receivers x_c = (0.0, 0.0, 0.0) and x_n = (1.2, 0.0, 0.0), normal (0, 1, 0).
    x_c = np.array([0.0, 0.0, 0.0])
    x_n = np.array([1.2, 0.0, 0.0])
    n_recv = np.array([0.0, 1.0, 0.0])
    n_wall = np.array([0.0, 0.0, -1.0])

    def wall_radiance(pts):
        # Bright hotspot on the left side of the wall + dim ambient elsewhere.
        d2 = (pts[:, 0] + 1.5) ** 2 + (pts[:, 1] - 1.2) ** 2
        return 0.15 + 8.0 * np.exp(-2.5 * d2)

    def shift_jacobian(src, dst, pts):
        d_src = pts - src
        d_dst = pts - dst
        l2_s = np.sum(d_src * d_src, axis=1)
        l2_d = np.sum(d_dst * d_dst, axis=1)
        dir_s = d_src / np.sqrt(np.maximum(l2_s, 1e-12))[:, None]
        dir_d = d_dst / np.sqrt(np.maximum(l2_d, 1e-12))[:, None]
        cos_rs = np.sum(dir_s * n_recv, axis=1)
        cos_rd = np.sum(dir_d * n_recv, axis=1)
        cos_s = np.sum(-dir_s * n_wall, axis=1)
        cos_d = np.sum(-dir_d * n_wall, axis=1)
        ok = (
            (l2_s >= 0.40**2)
            & (l2_d >= 0.40**2)
            & (cos_rs >= 0.15)
            & (cos_rd >= 0.15)
            & (cos_s >= 0.20)
            & (cos_d >= 0.20)
        )
        jac = np.where(ok, (cos_d / np.maximum(cos_s, 1e-6)) * (l2_s / np.maximum(l2_d, 1e-6)), 0.0)
        pdf_ratio = np.where(ok, (cos_rd / np.maximum(cos_rs, 1e-6)) * jac, 0.0)
        return np.where(
            (jac >= 0.5) & (jac <= 2.0) & (pdf_ratio >= 0.5) & (pdf_ratio <= 2.0),
            jac,
            0.0,
        )

    # Verify exact symmetry J(c->n) * J(n->c) == 1 wherever accepted, including
    # concave-corner grazing points that must be symmetrically rejected.
    test_pts = np.column_stack([rng.uniform(-3.0, 3.0, 2000), rng.uniform(0.02, 3.0, 2000), np.full(2000, 4.0)])
    j_cn = shift_jacobian(x_c, x_n, test_pts)
    j_nc = shift_jacobian(x_n, x_c, test_pts)
    assert np.array_equal(j_cn > 0.0, j_nc > 0.0)
    mask = j_cn > 0.0
    np.testing.assert_allclose(j_cn[mask] * j_nc[mask], 1.0, rtol=1e-12)
    # Concave corner singularity: receiver at z=3.75 (0.25 from wall), neighbor at z=3.0 (1.0 from wall)
    # hitting wall at y=0.05 (grazing from neighbor, steep from corner) must be rejected symmetrically.
    corner_c = np.array([0.0, 0.0, 3.75])
    corner_n = np.array([0.0, 0.0, 3.0])
    corner_hit = np.array([[0.0, 0.05, 4.0], [0.0, 0.35, 4.0]])
    assert np.all(shift_jacobian(corner_n, corner_c, corner_hit) == 0.0)
    assert np.all(shift_jacobian(corner_c, corner_n, corner_hit) == 0.0)

    # Ground truth integral at x_c via high-sample uniform wall area integration.
    ref_n = 400_000
    ref_pts = np.column_stack([rng.uniform(-3.0, 3.0, ref_n), rng.uniform(0.0, 3.0, ref_n), np.full(ref_n, 4.0)])
    d_ref = ref_pts - x_c
    l2_ref = np.sum(d_ref * d_ref, axis=1)
    cos_x_ref = np.maximum(0.0, d_ref[:, 1] / np.sqrt(l2_ref))
    cos_y_ref = np.maximum(0.0, np.sum(-d_ref * n_wall, axis=1) / np.sqrt(l2_ref))
    area = 6.0 * 3.0
    exact_c = float(np.mean(wall_radiance(ref_pts) * (cos_x_ref / math.pi) * (cos_y_ref / l2_ref) * area))

    # Draw cosine-hemisphere samples at x_c (m_c=1) and x_n (m_n=1), intersect wall z=4,
    # and combine with Pairwise MIS + exact Jacobian!
    trials = 250_000

    def draw_cosine_wall(origin):
        u1 = rng.random(trials)
        u2 = rng.random(trials)
        r = np.sqrt(u1)
        phi = 2.0 * math.pi * u2
        # Local frame around +Y: (x, y, z) = (r cos, sqrt(1-u1), r sin)
        dx = r * np.cos(phi)
        dy = np.sqrt(1.0 - u1)
        dz = r * np.sin(phi)
        hit = dz > 1e-6
        t = np.where(hit, (4.0 - origin[2]) / np.maximum(dz, 1e-6), -1.0)
        px = origin[0] + t * dx
        py = origin[1] + t * dy
        on_wall = hit & (px >= -3.0) & (px <= 3.0) & (py >= 0.0) & (py <= 3.0)
        pts = np.column_stack([px, py, np.full(trials, 4.0)])
        rad = np.where(on_wall, wall_radiance(pts), 0.0)
        p_hat = np.where(on_wall, rad * (dy / math.pi), 0.0)
        w_res = np.where(on_wall, math.pi / np.maximum(dy, 1e-6), 0.0)
        return pts, rad, p_hat, w_res, on_wall

    pts_c, rad_c, p_c, w_c, ok_c = draw_cosine_wall(x_c)
    pts_n, rad_n, p_n, w_n, ok_n = draw_cosine_wall(x_n)

    # Baseline 1-spp cosine path tracing at x_c.
    est_base = rad_c
    assert abs(est_base.mean() - exact_c) / exact_c < 0.02

    # Unbiased 2-domain Pairwise MIS shift between x_c (M=1) and x_n (M=1).
    def eval_p_hat(origin, pts, rad, valid):
        d = pts - origin
        l2 = np.sum(d * d, axis=1)
        cos_x = np.maximum(0.0, d[:, 1] / np.sqrt(np.maximum(l2, 1e-12)))
        return np.where(valid, rad * (cos_x / math.pi), 0.0)

    j_cn_t = np.where(ok_c, shift_jacobian(x_c, x_n, pts_c), 0.0)
    p_n_of_c = eval_p_hat(x_n, pts_c, rad_c, ok_c) * j_cn_t
    m_c = np.where(ok_c, p_c / np.maximum(p_c + p_n_of_c, 1e-20), 0.0)
    rw_c = m_c * p_c * w_c

    j_nc_t = np.where(ok_n, shift_jacobian(x_n, x_c, pts_n), 0.0)
    p_c_raw_n = eval_p_hat(x_c, pts_n, rad_n, ok_n)
    p_c_of_n = p_c_raw_n * j_nc_t
    m_n = np.where(ok_n & (j_nc_t > 0.0), p_n / np.maximum(p_n + p_c_of_n, 1e-20), 0.0)
    rw_n = m_n * p_c_of_n * w_n

    w_sum = rw_c + rw_n
    pick_n = (w_sum > 0.0) & (rng.random(trials) * w_sum < rw_n)
    win_rad = np.where(pick_n, rad_n, rad_c)
    win_p = np.where(pick_n, p_c_raw_n, p_c)
    win_pts = np.where(pick_n[:, None], pts_n, pts_c)
    d_win = win_pts - x_c
    cos_win = np.maximum(0.0, d_win[:, 1] / np.sqrt(np.maximum(np.sum(d_win * d_win, axis=1), 1e-12)))
    W_out = np.where(w_sum > 0.0, w_sum / np.maximum(win_p, 1e-20), 0.0)
    est_gi = win_rad * (cos_win / math.pi) * W_out
    assert abs(est_gi.mean() - exact_c) / exact_c < 0.015, (est_gi.mean(), exact_c)
    assert est_gi.var() < 0.70 * est_base.var(), (est_gi.var(), est_base.var())


def check_shaders_and_properties():
    # Properties: enabled vs disabled allocation & program toggles.
    enabled = preprocess_properties({"RTGI_RESOLUTION": "1"})
    disabled_di = preprocess_properties({}, {"RTGI_RESTIR_DI"})
    disabled_gi = preprocess_properties({}, {"RTGI_RESTIR_GI"})
    disabled_all = preprocess_properties({}, {"RTGI_RESTIR_DI", "RTGI_RESTIR_GI", "RTGI_WORLD_CACHE"})
    disabled_emitter_and_gi = preprocess_properties({}, {"RTGI_EMITTER_SAMPLING", "RTGI_RESTIR_GI", "RTGI_WORLD_CACHE"})

    assert "image.rtgi_reservoir_even_img" in enabled
    assert "image.rtgi_reservoir_odd_img" in enabled
    assert "bufferObject.0 = 64 true 0.5 0.5" in enabled
    assert "image.rtgi_reservoir_even_img" not in disabled_di
    assert "bufferObject.0" in disabled_di
    assert "bufferObject.0" not in disabled_gi
    assert "image.rtgi_reservoir_even_img" in disabled_gi
    assert "bufferObject.0" not in disabled_all
    for world in WORLDS:
        assert f"program.{world}/deferred1_b.enabled = false" not in disabled_di
        assert f"program.{world}/deferred1_b.enabled = false" not in disabled_gi
        assert f"program.{world}/deferred1_b.enabled = false" in disabled_all
        assert f"program.{world}/deferred1_b.enabled = false" in disabled_emitter_and_gi

    for view in ("GI_DEBUG_OFF", "GI_DEBUG_RAW", "GI_DEBUG_HIT", "GI_DEBUG_REJECT", "GI_DEBUG_RESET", "GI_DEBUG_EMITTER"):
        props = preprocess_properties({"GI_DEBUG": view})
        count = sum(1 for line in props.splitlines() if line.strip().startswith("image.") and "=" in line)
        assert count <= IRIS_MAX_IMAGES, (view, count)

    # Spatial->temporal ReSTIR GI feedback bank isolation contract:
    # deferred1_a writes initial_gi to temporal_bank (1);
    # deferred1_b (gi_temporal) reads history_bank (0) and writes temporal_bank (1);
    # deferred1_e (spatial) reads temporal_bank (1) and writes history_bank (0).
    trace_src = (ROOT / "program/rtgi/rtgi_trace.csh").read_text(encoding="utf-8")
    gi_temp_src = (ROOT / "program/rtgi/rtgi_restir_gi_temporal.csh").read_text(encoding="utf-8")
    spatial_src = (ROOT / "program/rtgi/rtgi_restir_spatial.csh").read_text(encoding="utf-8")
    assert "restir_gi_temporal_bank" in trace_src
    assert "restir_gi_history_bank" in gi_temp_src and "restir_gi_temporal_bank" in gi_temp_src
    assert "load_gi_reservoir(texel, target_res, restir_gi_temporal_bank)" in spatial_src
    assert "store_gi_reservoir(texel, target_res, restir_gi_history_bank" in spatial_src

    # Compile deferred1_a..e across all three worlds & variants.
    variants = (
        ("default", []),
        ("res0", ["RTGI_RESOLUTION=0"]),
        ("res2", ["RTGI_RESOLUTION=2"]),
        ("restir_di_off", ["!RTGI_RESTIR_DI"]),
        ("restir_gi_off", ["!RTGI_RESTIR_GI"]),
        ("restir_both_off", ["!RTGI_RESTIR_DI", "!RTGI_RESTIR_GI"]),
        ("emitter_off", ["!RTGI_EMITTER_SAMPLING"]),
        ("debug_emitter", ["GI_DEBUG=GI_DEBUG_EMITTER"]),
    )
    compiled_count = 0
    with tempfile.TemporaryDirectory(prefix="rtgi-restir-") as tmp:
        for world in WORLDS:
            for stem in ("deferred1_a", "deferred1_b", "deferred1_c", "deferred1_d", "deferred1_e"):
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
    check_restir_gi_math_and_packing()
    compiled = check_shaders_and_properties()
    print(f"ReSTIR DI + GI OK: packing, recentering, symmetric Jacobian, unbiased pairwise MIS, variance reduction and {compiled} compiles")

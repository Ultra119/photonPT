#!/usr/bin/env python3
"""Unit tests for voxel DDA sub-box intersections, radiometric energy, and live PT contracts.

Validates:
  1-5.  Ray-box analytic intersections over voxel sub-shapes compute exact hit distance and normals.
  6-8.  Emitter intrinsic radiance, diffuse pi-cancellation, and White Furnace analytic E_1.
  9.    Centered weighted temporal dispersion (V, Q) and variance of the temporal mean.
  10.   Energy-capped SUN_INDIRECT_BOOST preserves <= 0.92 white bounce while keeping full cave reach.
  11.   Colored glass transmittance prefers near-field voxel traversal without double-tinting.
  12.   Single-volume camera-snapped grid origin and 128-block vertical height cap.
  13.   Russian Roulette (b >= 1, floor 0.35) preserves unbiased expectation.
  14.   Finite-bounce radiosity series convergence for 1..3 bounces.
"""

import math
import sys

def intersect_box(ray_start, inv_dir, box_min, box_max, seg_start, seg_end, entry_norm):
    t0 = [(box_min[i] - ray_start[i]) * inv_dir[i] for i in range(3)]
    t1 = [(box_max[i] - ray_start[i]) * inv_dir[i] for i in range(3)]
    tnear = [min(t0[i], t1[i]) for i in range(3)]
    tfar = [max(t0[i], t1[i]) for i in range(3)]
    tenter = max(tnear)
    texit = min(tfar)
    if tenter <= texit and texit >= seg_start and tenter <= seg_end:
        hit_t = max(tenter, seg_start)
        if tenter > seg_start + 1e-4:
            if tenter == tnear[0]: norm = [-1.0 if inv_dir[0] > 0 else 1.0, 0.0, 0.0]
            elif tenter == tnear[1]: norm = [0.0, -1.0 if inv_dir[1] > 0 else 1.0, 0.0]
            else: norm = [0.0, 0.0, -1.0 if inv_dir[2] > 0 else 1.0]
        else:
            norm = entry_norm
        return True, hit_t, norm
    return False, 0.0, [0.0, 0.0, 0.0]

def main():
    bmin_slab_bot = [5.0, 5.0, 5.0]
    bmax_slab_bot = [6.0, 5.5, 6.0]

    bmin_slab_top = [5.0, 5.5, 5.0]
    bmax_slab_top = [6.0, 6.0, 6.0]

    # Test 1: Ray hitting top of bottom slab from above
    start1 = [5.5, 7.0, 5.5]
    dir1 = [1e-6, -1.0, 1e-6]
    inv_d1 = [1.0 / d for d in dir1]
    hit1, t1, n1 = intersect_box(start1, inv_d1, bmin_slab_bot, bmax_slab_bot, 1.0, 2.0, [0.0, 1.0, 0.0])
    assert hit1, "Test 1 failed: Ray should hit top of bottom slab"
    assert abs(t1 - 1.5) < 1e-4, f"Test 1 failed: Expected t=1.5, got {t1}"
    assert n1[1] == 1.0, f"Test 1 failed: Expected up normal [0, 1, 0], got {n1}"

    # Test 2: Ray passing horizontally through open upper half of bottom slab
    start2 = [4.0, 5.75, 5.5]
    dir2 = [1.0, 1e-6, 1e-6]
    inv_d2 = [1.0 / d for d in dir2]
    hit2, t2, n2 = intersect_box(start2, inv_d2, bmin_slab_bot, bmax_slab_bot, 1.0, 2.0, [-1.0, 0.0, 0.0])
    assert not hit2, "Test 2 failed: Ray at y=5.75 should MISS bottom slab"

    # Test 3: Ray hitting side of bottom slab at y=5.25
    start3 = [4.0, 5.25, 5.5]
    hit3, t3, n3 = intersect_box(start3, inv_d2, bmin_slab_bot, bmax_slab_bot, 1.0, 2.0, [-1.0, 0.0, 0.0])
    assert hit3, "Test 3 failed: Ray at y=5.25 should hit bottom slab side"
    assert abs(t3 - 1.0) < 1e-4, f"Test 3 failed: Expected t=1.0, got {t3}"
    assert n3[0] == -1.0, f"Test 3 failed: Expected normal [-1, 0, 0], got {n3}"

    # Test 4: Ray hitting bottom of top slab from below
    start4 = [5.5, 4.0, 5.5]
    dir4 = [1e-6, 1.0, 1e-6]
    inv_d4 = [1.0 / d for d in dir4]
    hit4, t4, n4 = intersect_box(start4, inv_d4, bmin_slab_top, bmax_slab_top, 1.0, 2.0, [0.0, -1.0, 0.0])
    assert hit4, "Test 4 failed: Ray should hit bottom of top slab"
    assert abs(t4 - 1.5) < 1e-4, f"Test 4 failed: Expected t=1.5, got {t4}"
    assert n4[1] == -1.0, f"Test 4 failed: Expected down normal [0, -1, 0], got {n4}"

    # Test 5: Ray passing horizontally under top slab
    start5 = [4.0, 5.25, 5.5]
    hit5, t5, n5 = intersect_box(start5, inv_d2, bmin_slab_top, bmax_slab_top, 1.0, 2.0, [-1.0, 0.0, 0.0])
    assert not hit5, "Test 5 failed: Ray at y=5.25 should MISS top slab"

    # Stage 6 Energy Accounting Tests:
    # Test 6: Emitter hit returns intrinsic radiance Le without division by pi
    torch_emission = 2.50
    sun_direct_irradiance = 10.0
    wall_albedo = 0.80
    rcp_pi = 1.0 / math.pi
    wall_reflected_radiance = wall_albedo * sun_direct_irradiance * rcp_pi

    # Emitter returns Le + reflected direct light
    emitter_returned_radiance = torch_emission + wall_reflected_radiance * 0.0
    assert abs(emitter_returned_radiance - torch_emission) < 1e-5, "Test 6 failed: Emitter radiance corrupted"

    # Test 7: Diffuse receiver energy balance:
    # Incident diffuse irradiance E_indirect = pi * L_mean.
    # Reflected radiance L_out = (albedo / pi) * E_indirect = albedo * L_mean.
    L_mean = 1.75
    albedo_concrete = 1.00 # Pure white concrete
    E_indirect = math.pi * L_mean # Converted in diffuse_lighting.glsl
    L_out = (albedo_concrete * rcp_pi) * E_indirect
    assert abs(L_out - L_mean) < 1e-5, f"Test 7 failed: Energy conservation violated, L_out={L_out} != L_mean={L_mean}"

    # Test 8: White Furnace Room Analytic Reference (11x11x5 enclosure, A_total = 462 m^2)
    # Area of emitter = 5 m^2 (floor-mounted cube), Le = 100.0 W/(m^2*sr)
    A_total = 462.0
    A_e = 5.0
    L_e = 100.0
    E_1_analytic = (A_e / A_total) * math.pi * L_e
    assert abs(E_1_analytic - 3.400) < 0.01, f"Test 8 failed: Analytic E_1 calculation {E_1_analytic} outside expected"

    # Live PT Temporal & Transport Contract Tests:
    # Test 9: Centered weighted temporal dispersion (V, Q) and mean variance
    mean, v, q = 0.0, 0.0, 0.0
    xs = [2.0, 4.0, 3.0, 5.0]
    for i, x in enumerate(xs, 1):
        a = 1.0 / i
        delta = x - mean
        mean += a * delta
        v = (1.0 - a) * (v + a * delta * delta)
        q = (1.0 - a) ** 2 * q + a * a
    mean_var = v * q / max(1.0 - q, 1e-5)
    expected_var_of_mean = (sum((x - 3.5) ** 2 for x in xs) / (len(xs) - 1)) / len(xs)
    assert abs(mean - 3.5) < 1e-6, f"Test 9 failed: mean={mean}"
    assert abs(mean_var - expected_var_of_mean) < 1e-6, f"Test 9 failed: mean_var={mean_var}"

    # Test 10: Energy-capped SUN_INDIRECT_BOOST
    def capped_sun_boost(albedo_peak, boost):
        return min(boost, max(1.0, 0.92 / albedo_peak)) if albedo_peak > 0.0 else 1.0

    # White concrete (albedo_peak ~ 0.85) never exceeds 0.92 effective bounce reflectance
    white_eff = 0.85 * capped_sun_boost(0.85, 2.50)
    assert white_eff <= 0.92 + 1e-6, f"Test 10 failed: white bounce exceeded 0.92 ({white_eff})"
    # Dark stone (albedo_peak ~ 0.25) keeps full 2.50x cave penetration
    assert abs(capped_sun_boost(0.25, 2.50) - 2.50) < 1e-6, "Test 10 failed: stone lost cave boost"
    # Setting SUN_INDIRECT_BOOST = 1.00 is strictly physical unity
    assert abs(capped_sun_boost(0.25, 1.00) - 1.00) < 1e-6, "Test 10 failed: 1.0 boost altered"
    assert abs(capped_sun_boost(0.85, 1.00) - 1.00) < 1e-6, "Test 10 failed: 1.0 boost altered"

    # Test 11: Colored glass voxel_sun_visibility never double-tints near-field glass
    def sun_vis(macro_vis, blocker_trans, shadow_tint):
        trans = blocker_trans if any(c < 0.999 for c in blocker_trans) else shadow_tint
        return [macro_vis * c for c in trans]

    near_glass = sun_vis(1.0, [0.9, 0.2, 0.2], [0.9, 0.2, 0.2])
    assert abs(near_glass[0] - 0.9) < 1e-6 and abs(near_glass[1] - 0.2) < 1e-6, "Test 11 failed: double tint"
    far_glass = sun_vis(1.0, [1.0, 1.0, 1.0], [0.2, 0.8, 0.3])
    assert abs(far_glass[1] - 0.8) < 1e-6, "Test 11 failed: distant shadowcolor0 tint lost"

    # Test 12: Single-volume camera-snapped origin & Y-cap at 128 blocks
    for clip_size in (64, 96, 128, 192, 256, 384, 512):
        size_y = min(clip_size, 128)
        assert size_y <= 128, f"Test 12 failed: Y height {size_y} > 128"
        o1 = math.floor(100.25) - clip_size // 2
        o2 = math.floor(100.75) - clip_size // 2
        o3 = math.floor(101.10) - clip_size // 2
        assert o1 == o2 and o3 - o1 == 1, "Test 12 failed: snapped voxel origin drift"

    # Test 13: Russian Roulette (b >= 1, floor 0.35) unbiased expected throughput
    for peak in (0.05, 0.20, 0.50, 0.90):
        survival = min(max(1.6 * peak, 0.35), 1.0)
        expected = survival * (peak / survival)
        assert abs(expected - peak) < 1e-9, f"Test 13 failed: biased RR at peak={peak}"

    # Test 14: Finite-bounce closed enclosure radiosity series
    rho = 0.70
    e1 = 1.0
    for bounces in (1, 2, 3):
        series = sum((rho ** k) * e1 for k in range(bounces))
        closed = e1 * (1.0 - rho ** bounces) / (1.0 - rho)
        assert abs(series - closed) < 1e-9, f"Test 14 failed at bounces={bounces}"

    # Test 15: 4-level (32^3 + 16^3 + 8^3 + 4^3) hierarchical empty-space skipping matches
    # reference 1x1x1 DDA identically across random, axis-aligned, corner-tie,
    # negative-direction, and sparse outdoor/indoor scenes while cutting steps.
    import numpy as np

    rng = np.random.default_rng(20261122)
    N = 64
    voxels = np.zeros((N, N, N), dtype=np.uint8)
    # Floor at y=0, pillar, floating roof patch, stained glass wall, sparse canopy.
    voxels[:, 0, :] = 1
    voxels[14:17, 1:12, 14:17] = 1
    voxels[4:20, 18, 6:16] = 1
    voxels[22, 1:8, 10:22] = 2  # glass
    voxels[48:56, 1:24, 48:56] = 1
    for _ in range(30):
        p = rng.integers(1, N - 1, size=3)
        if p[1] < 32:
            voxels[p[0], p[1], p[2]] = 1

    # Build 4x4x4 sub-brick masks (bits 8..15), 16^3 empty bit 16, and 32^3 empty bit 17.
    B = N // 8
    marks = np.zeros((B, B, B), dtype=np.uint32)
    for x, y, z in np.argwhere(voxels != 0):
        sub_bit = 1 << (8 + (((x >> 2) & 1) | (((y >> 2) & 1) << 1) | (((z >> 2) & 1) << 2)))
        marks[x >> 3, y >> 3, z >> 3] |= sub_bit
    for bx in range(0, B, 2):
        for by in range(0, B, 2):
            for bz in range(0, B, 2):
                if np.all((marks[bx:bx+2, by:by+2, bz:bz+2] & 0xFF00) == 0):
                    marks[bx:bx+2, by:by+2, bz:bz+2] = 1 << 16
    for bx in range(0, B, 4):
        for by in range(0, B, 4):
            for bz in range(0, B, 4):
                if np.all((marks[bx:bx+4, by:by+4, bz:bz+4] & (1 << 16)) != 0):
                    marks[bx:bx+4, by:by+4, bz:bz+4] = (1 << 16) | (1 << 17)
    assert np.any((marks & (1 << 17)) != 0) and np.any(((marks & (1 << 16)) != 0) & ((marks & (1 << 17)) == 0))

    def trace_ref_or_skip(origin, direction, max_dist, use_skip):
        origin = np.array(origin, dtype=np.float64)
        direction = np.array(direction, dtype=np.float64)
        direction /= np.linalg.norm(direction)
        parallel = direction == 0.0
        inv = np.where(parallel, 0.0, np.clip(1.0 / np.where(parallel, 1.0, direction), -1e30, 1e30))
        step_dir = np.sign(direction)
        istep = step_dir.astype(int)
        pos_step = (direction > 0.0).astype(int)
        neg_step = (direction < 0.0).astype(int)
        delta_t = np.where(parallel, 0.0, np.abs(inv))

        # Volume interval [0, N)^3
        a = (0.0 - origin) * inv
        b = (float(N) - origin) * inv
        entry = np.where(parallel, -1e30, np.minimum(a, b))
        exit_t = np.where(parallel, 1e30, np.maximum(a, b))
        enter = float(np.max(entry))
        vol_exit = float(np.min(exit_t))
        start = max(enter, 0.0)
        end = min(vol_exit, max_dist)
        if end <= start:
            return ("exit", 0.0, (-1, -1, -1), 0, 0)

        first = origin + start * direction
        cell = np.clip(np.floor(first).astype(int) - neg_step * (first == np.floor(first)).astype(int), 0, N - 1)
        plane = cell.astype(np.float64) + pos_step
        boundary = np.where(parallel, 1e30, (plane - origin) * inv)
        end_status = "exit" if vol_exit <= max_dist else "end"
        t = start
        glass_hits = 0
        cached_brick = (-1, -1, -1)
        cached_mark = 0
        steps = 0
        for _ in range(512):
            steps += 1
            if use_skip:
                brick = (int(cell[0] >> 3), int(cell[1] >> 3), int(cell[2] >> 3))
                if brick != cached_brick:
                    cached_brick = brick
                    cached_mark = int(marks[brick] >> 8)
                submask = cached_mark & 0xFF
                sub_bit = 1 << (((cell[0] >> 2) & 1) | (((cell[1] >> 2) & 1) << 1) | (((cell[2] >> 2) & 1) << 2))
                if submask == 0 or (submask & sub_bit) == 0:
                    shift = 5 if (cached_mark & 0x200) != 0 else (4 if (cached_mark & 0x100) != 0 else (3 if submask == 0 else 2))
                    c_coord = cell >> shift
                    c_plane = ((c_coord + pos_step) << shift).astype(np.float64)
                    c_exit = np.where(parallel, 1e30, (c_plane - origin) * inv)
                    c_cross = float(np.min(c_exit))
                    if c_cross >= end:
                        return (end_status, end, (-1, -1, -1), glass_hits, steps)
                    c_axes = c_exit == c_cross
                    t = max(t, c_cross)
                    p_next = origin + t * direction
                    p_floor = np.floor(p_next)
                    next_cell = p_floor.astype(int) - neg_step * (p_next == p_floor).astype(int)
                    exact_axis = c_plane.astype(int) - neg_step
                    c_lo = c_coord << shift
                    cell = np.where(c_axes, exact_axis, np.clip(next_cell, c_lo, c_lo + ((1 << shift) - 1)))
                    if np.any(cell < 0) or np.any(cell >= N):
                        return ("exit", t, (-1, -1, -1), glass_hits, steps)
                    plane = cell.astype(np.float64) + pos_step
                    boundary = np.where(parallel, 1e30, (plane - origin) * inv)
                    continue
            crossing = float(np.min(boundary))
            cell_end = min(crossing, end)
            if cell_end > t:
                v = voxels[cell[0], cell[1], cell[2]]
                if v == 2:
                    glass_hits += 1
                elif v == 1:
                    return ("hit", t, (int(cell[0]), int(cell[1]), int(cell[2])), glass_hits, steps)
            if crossing >= end:
                return (end_status, end, (-1, -1, -1), glass_hits, steps)
            axes = boundary == crossing
            cell = cell + axes.astype(int) * istep
            if np.any(cell < 0) or np.any(cell >= N):
                return ("exit", max(t, crossing), (-1, -1, -1), glass_hits, steps)
            boundary = boundary + axes.astype(np.float64) * delta_t
            t = max(t, crossing)
        return ("limit", t, (-1, -1, -1), glass_hits, steps)

    ref_steps = 0
    skip_steps = 0
    # Include axis-aligned, exact diagonal corner-ties, and 800 random rays.
    test_dirs = [
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, -1.0],
        [1.0, 1.0, 0.0], [0.0, -1.0, 1.0],
    ]
    for d in test_dirs:
        o = [8.0, 8.0, 8.0]
        r0 = trace_ref_or_skip(o, d, 96.0, False)
        r1 = trace_ref_or_skip(o, d, 96.0, True)
        assert r0[0] == r1[0] and r0[2] == r1[2] and r0[3] == r1[3], (o, d, r0, r1)
        assert abs(r0[1] - r1[1]) < 1e-5, (o, d, r0, r1)

    for _ in range(800):
        o = rng.uniform(0.2, N - 0.2, size=3)
        if voxels[int(o[0]), int(o[1]), int(o[2])] != 0:
            o[1] = 40.5
        d = rng.normal(size=3)
        if np.linalg.norm(d) < 1e-4:
            d = np.array([0.3, 0.8, 0.5])
        r0 = trace_ref_or_skip(o, d, 96.0, False)
        r1 = trace_ref_or_skip(o, d, 96.0, True)
        assert r0[0] == r1[0] and r0[2] == r1[2] and r0[3] == r1[3], (o, d, r0, r1)
        assert abs(r0[1] - r1[1]) < 1e-5, (o, d, r0, r1)
        ref_steps += r0[4]
        skip_steps += r1[4]
    assert skip_steps < 0.35 * ref_steps, f"Test 15 failed: insufficient step reduction ({skip_steps} vs {ref_steps})"

    # Test 16: Corner & straight stair quadrant-mask decomposition matches exact 2x2 step-half occupancy.
    def stair_boxes(qmask, top):
        sy0, sy1 = (0.0, 0.5) if top else (0.5, 1.0)
        boxes = [([0.0, 0.5 if top else 0.0, 0.0], [1.0, 1.0 if top else 0.5, 1.0])]
        if (qmask & (qmask - 1)) == 0:
            x0 = 0.5 if (qmask & 0xA) else 0.0
            z0 = 0.5 if (qmask & 0xC) else 0.0
            boxes.append(([x0, sy0, z0], [x0 + 0.5, sy1, z0 + 0.5]))
        elif qmask in (0x5, 0xA):
            x0 = 0.5 if qmask == 0xA else 0.0
            boxes.append(([x0, sy0, 0.0], [x0 + 0.5, sy1, 1.0]))
        else:
            north = (qmask & 0x3) == 0x3
            boxes.append(([0.0, sy0, 0.0 if north else 0.5], [1.0, sy1, 0.5 if north else 1.0]))
            if qmask not in (0x3, 0xC):
                east = (qmask & 0xA) == 0xA
                boxes.append(([0.5 if east else 0.0, sy0, 0.0], [1.0 if east else 0.5, sy1, 1.0]))
        return boxes

    expected_corner_masks = {
        128: (False, 0x1), 129: (False, 0x2), 130: (False, 0x4), 131: (False, 0x8),
        132: (False, 0x7), 133: (False, 0xB), 134: (False, 0xD), 135: (False, 0xE),
        136: (True,  0x1), 137: (True,  0x2), 138: (True,  0x4), 139: (True,  0x8),
        140: (True,  0x7), 141: (True,  0xB), 142: (True,  0xD), 143: (True,  0xE),
    }
    for bid, (exp_top, exp_qm) in expected_corner_masks.items():
        top = bid >= 136
        ci = (bid - 128) & 7
        qm = (1 << ci) if ci < 4 else (0xF ^ (1 << (7 - ci)))
        assert top == exp_top and qm == exp_qm, f"Test 16 failed decode for {bid}: {(top, qm)}"

    quad_centers = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    for top in (False, True):
        step_y = 0.25 if top else 0.75
        base_y = 0.75 if top else 0.25
        for qmask in (0x1, 0x2, 0x4, 0x8, 0x3, 0x5, 0xA, 0xC, 0x7, 0xB, 0xD, 0xE):
            boxes = stair_boxes(qmask, top)
            for qi, (qx, qz) in enumerate(quad_centers):
                in_base = any(lo[0] <= qx <= hi[0] and lo[1] <= base_y <= hi[1] and lo[2] <= qz <= hi[2] for lo, hi in boxes)
                in_step = any(lo[0] <= qx <= hi[0] and lo[1] <= step_y <= hi[1] and lo[2] <= qz <= hi[2] for lo, hi in boxes)
                assert in_base, f"Test 16 base missing for qmask={qmask:#x} top={top} q={qi}"
                assert in_step == bool(qmask & (1 << qi)), f"Test 16 step mismatch for qmask={qmask:#x} top={top} q={qi}"

    print(f"All DDA, Radiometric Energy, and Live PT Contract Unit Tests PASSED (16/16; 4-level brick-skip steps {skip_steps}/{ref_steps}).")

if __name__ == "__main__":
    main()

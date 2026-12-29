#!/usr/bin/env python3
"""Offline exact 3D Snell verifier for Photon's 3 multi-element lens prescriptions.

Mirrors shaders/include/post_processing/lens_flare_common.glsl + c5_flare_trace.csh
to inspect all 16 two-bounce ghost pairs across incidence angles (on-screen & off-screen).
"""
from __future__ import annotations

import math
import numpy as np


def get_surfaces(design: int, f_stop: float = 2.8):
    if design == 1:
        # Cooke Speed Panchro 50mm f/2 (asymmetric 6-element cinema Double-Gauss, stop at 4)
        return 56.0, [
            (0.0,   48.0, 20.5, 1.620, 60.3, False, False),
            (4.5,  175.0, 19.5, 1.000,  0.0, False, False),
            (5.5,   35.0, 18.0, 1.670, 38.0, False, False),
            (10.8,  29.5, 15.5, 1.000,  0.0, False, False),
            (15.5,   0.0, min(9.5, max(1.2, 11.5 / f_stop)), 1.0, 0.0, True, False),
            (20.5, -31.0, 15.5, 1.640, 34.0, False, False),
            (26.0, -42.0, 18.0, 1.000,  0.0, False, False),
            (27.2,  96.0, 19.0, 1.620, 60.3, False, False),
            (32.0, -52.0, 19.5, 1.000,  0.0, False, False),
        ]
    if design == 2:
        # Anamorphic 2x: Large Front Cylindrical Pair + Double-Gauss Core (stop at 4)
        return 62.0, [
            (0.0, -110.0, 27.0, 1.620, 45.0, False, True),
            (3.8,  145.0, 26.0, 1.000,  0.0, False, True),
            (9.0,   38.0, 23.0, 1.720, 29.5, False, False),
            (14.5,  30.5, 20.0, 1.000,  0.0, False, False),
            (19.5,   0.0, min(10.0, max(1.2, 12.0 / f_stop)), 1.0, 0.0, True, False),
            (24.8, -31.5, 20.0, 1.650, 33.8, False, False),
            (30.5, -42.0, 22.0, 1.000,  0.0, False, False),
            (31.8,  94.0, 23.0, 1.690, 54.7, False, False),
            (36.8, -50.0, 23.5, 1.000,  0.0, False, False),
        ]
    # Design 0: Double-Gauss 50mm f/1.4 (Zeiss Planar / Biotar / ARRI / Helios)
    return 58.0, [
        (0.0,   44.0, 21.0, 1.670, 47.0, False, False),
        (4.8,  145.0, 20.0, 1.000,  0.0, False, False),
        (5.8,   33.0, 18.5, 1.720, 29.5, False, False),
        (11.2,  27.5, 15.5, 1.000,  0.0, False, False),
        (16.0,   0.0, min(10.0, max(1.2, 12.0 / f_stop)), 1.0, 0.0, True, False),
        (21.2, -28.5, 15.5, 1.650, 33.8, False, False),
        (27.0, -39.0, 18.5, 1.000,  0.0, False, False),
        (28.2,  88.0, 19.5, 1.690, 54.7, False, False),
        (33.2, -48.0, 20.0, 1.000,  0.0, False, False),
    ]


def intersect(ro, rd, s):
    z, R, h, n_d, abbe, is_stop, cyl_x = s
    if abs(R) < 1e-3:
        if abs(rd[2]) < 1e-6:
            return None
        t = (z - ro[2]) / rd[2]
        if t <= 1e-4:
            return None
        return ro + rd * t, np.array([0.0, 0.0, -1.0 if rd[2] > 0 else 1.0])
    cz = z + R
    if cyl_x:
        oc = np.array([ro[0], ro[2] - cz])
        d2 = np.array([rd[0], rd[2]])
        a = float(np.dot(d2, d2))
        b = float(np.dot(oc, d2))
        c = float(np.dot(oc, oc) - R * R)
        disc = b * b - a * c
        if disc <= 0:
            return None
        sq = math.sqrt(disc)
        t = ((-b - sq) if R * rd[2] > 0 else (-b + sq)) / a
        if t <= 1e-4:
            return None
        hit = ro + rd * t
        n = np.array([hit[0], 0.0, hit[2] - cz])
    else:
        oc = ro - np.array([0.0, 0.0, cz])
        b = float(np.dot(oc, rd))
        c = float(np.dot(oc, oc) - R * R)
        disc = b * b - c
        if disc <= 0:
            return None
        sq = math.sqrt(disc)
        t = (-b - sq) if R * rd[2] > 0 else (-b + sq)
        if t <= 1e-4:
            return None
        hit = ro + rd * t
        n = hit - np.array([0.0, 0.0, cz])
    n = n / np.linalg.norm(n)
    if np.dot(n, rd) > 0:
        n = -n
    return hit, n


def refract_vec(d, n, eta):
    cosi = -float(np.dot(d, n))
    k = 1.0 - eta * eta * (1.0 - cosi * cosi)
    if k < 0.0:
        return None
    v = eta * d + (eta * cosi - math.sqrt(k)) * n
    return v / np.linalg.norm(v)


def trace_pair(surfs, z_sens, b1, b2, ang_deg=18.0, f_stop=2.4, z_aim=10.0):
    ang = math.radians(ang_deg)
    in_dir = np.array([math.sin(ang) * 0.7, math.sin(ang) * 0.7, math.cos(ang)])
    in_dir /= np.linalg.norm(in_dir)
    ent_r = min(14.0, max(2.0, 14.0 / f_stop))

    pts_su, pts_st, brs = [], [], []
    for iy in range(5):
        for ix in range(5):
            pn = np.array([(ix * 0.5 - 1.0) * 0.75, (iy * 0.5 - 1.0) * 0.75])
            pm = pn * ent_r
            shift = (10.0 + z_aim) / in_dir[2]
            ro = np.array([pm[0] - in_dir[0] * shift, pm[1] - in_dir[1] * shift, -10.0])
            rd = in_dir.copy()
            cur_n = 1.0
            stop_uv = pn / 0.75
            hit_stop = False
            max_br = 0.0
            ok = True

            # Forward 0..b1
            for i in range(0, b1 + 1):
                s = surfs[i]
                res = intersect(ro, rd, s)
                if res is None:
                    ok = False; break
                hit, n = res
                rh = math.hypot(hit[0], hit[1])
                if s[5]:
                    stop_uv = hit[:2] / s[2]; hit_stop = True
                    if rh > s[2] * 1.65: ok = False; break
                    ro = hit; continue
                br = rh / s[2]; max_br = max(max_br, br)
                if br > 1.65: ok = False; break
                if i == b1:
                    rd = rd - 2.0 * np.dot(rd, n) * n
                    rd /= np.linalg.norm(rd); ro = hit
                else:
                    rd2 = refract_vec(rd, n, cur_n / s[3])
                    if rd2 is None: ok = False; break
                    rd = rd2; ro = hit; cur_n = s[3]
            if not ok: continue

            # Backward b1-1..b2
            for i in range(b1 - 1, b2 - 1, -1):
                s = surfs[i]
                prev_n = surfs[i - 1][3] if i > 0 else 1.0
                res = intersect(ro, rd, s)
                if res is None:
                    ok = False; break
                hit, n = res
                rh = math.hypot(hit[0], hit[1])
                if s[5]:
                    if not hit_stop: stop_uv = hit[:2] / s[2]; hit_stop = True
                    if rh > s[2] * 1.65: ok = False; break
                    ro = hit; continue
                br = rh / s[2]; max_br = max(max_br, br)
                if br > 1.65: ok = False; break
                if i == b2:
                    rd = rd - 2.0 * np.dot(rd, n) * n
                    rd /= np.linalg.norm(rd); ro = hit
                else:
                    rd2 = refract_vec(rd, n, cur_n / prev_n)
                    if rd2 is None: ok = False; break
                    rd = rd2; ro = hit; cur_n = prev_n
            if not ok: continue

            # Forward b2+1..N-1
            for i in range(b2 + 1, len(surfs)):
                s = surfs[i]
                res = intersect(ro, rd, s)
                if res is None:
                    ok = False; break
                hit, n = res
                rh = math.hypot(hit[0], hit[1])
                if s[5]:
                    if not hit_stop: stop_uv = hit[:2] / s[2]; hit_stop = True
                    if rh > s[2] * 1.65: ok = False; break
                    ro = hit; continue
                br = rh / s[2]; max_br = max(max_br, br)
                if br > 1.65: ok = False; break
                rd2 = refract_vec(rd, n, cur_n / s[3])
                if rd2 is None: ok = False; break
                rd = rd2; ro = hit; cur_n = s[3]
            if not ok or rd[2] <= 1e-4: continue

            ts = (z_sens - ro[2]) / rd[2]
            if ts <= 0: continue
            p = ro + rd * ts
            su = np.array([0.5 - p[0] / (2.0 * 12.0 * 1.9), 0.5 - p[1] / (2.0 * 12.0)])
            pts_su.append(su); pts_st.append(stop_uv); brs.append(max_br)

    if len(pts_su) < 4:
        return len(pts_su), 0, (0, 0), (0, 0)
    su = np.array(pts_su); st = np.array(pts_st)
    pass_cnt = sum(1 for b in brs if b <= 1.02)
    su_m = su.mean(0); st_m = st.mean(0)
    ds = st - st_m; du = su - su_m
    J, *_ = np.linalg.lstsq(ds, du, rcond=None)
    J = J.T
    c = su_m - J @ st_m
    ext = (math.hypot(J[0, 0], J[0, 1]), math.hypot(J[1, 0], J[1, 1]))
    return len(pts_su), pass_cnt, (float(c[0]), float(c[1])), ext


for design, name, z_aim in [(0, "Double-Gauss", 9.0), (1, "Vintage Asymmetric", 9.0), (2, "Anamorphic", 13.5)]:
    z_sens, surfs = get_surfaces(design, 2.4)
    print(f"\n=== Design {design}: {name} (z_sens={z_sens}, z_aim={z_aim}) ===")
    non_stop = [i for i, s in enumerate(surfs) if not s[5]]
    for ang in [8.0, 18.0, 26.0, 34.0]:
        good = 0
        details = []
        for idx_a in range(len(non_stop)):
            for idx_b in range(idx_a):
                b1, b2 = non_stop[idx_a], non_stop[idx_b]
                vc, pc, c, ext = trace_pair(surfs, z_sens, b1, b2, ang_deg=ang, f_stop=2.4, z_aim=z_aim)
                max_u = 0.65 if design == 2 else 0.54
                max_v = 0.56
                on = (vc >= 5 and pc >= 2 and -0.2 < c[0] < 1.2 and -0.2 < c[1] < 1.2 and ext[0] < max_u and ext[1] < max_v and max(ext) > 0.008)
                if on:
                    good += 1
                    details.append(f"({b1},{b2}):vc={vc}/{pc},ext=({ext[0]:.2f}x{ext[1]:.2f})")
        print(f"  ang={ang:4.1f} deg -> {good:2d} ghosts: " + " ".join(details[:6]))

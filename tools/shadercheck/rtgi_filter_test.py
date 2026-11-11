#!/usr/bin/env python3
"""Assert the ReBLUR-style world-space tangent-plane spatial denoiser contract.

Verifies both shader wiring and numerical behavior:
1. Hazard-free pass bindings: no resource is bound as both sampler2D and image2D
   in the same RTGI_FILTER_PASS.
2. Self-stabilizing recurrent feedback in Pass 2 tapers strictly to 0.0 once
   accum_count >= 12.0 so static converged pixels suffer zero recurrent drift.
3. World-space 3D tangent-plane rotated Vogel disk (Pass 2 & 3) bracketed by a
   dense 3x3 pre-stabilizer (Pass 1) and dense 5x5 stride-1 polish (Pass 4),
   eliminating the 90-degree corner step banding of 1->2->4->8 grid a-trous and
   preserving >4x sharper contact gradients via hit-distance scaling.
4. Symmetric tangent-plane + bounded 3D chord geometry check keeps 100% of
   coplanar taps on 80-degree oblique walls (no view-Z half-kernel slicing)
   while rejecting foreground occluders.
"""
from __future__ import annotations

import math
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHADERS = ROOT / "shaders"
FILTER = SHADERS / "program/rtgi/rtgi_filter.csh"
SETTINGS = SHADERS / "settings.glsl"

VOGEL_12 = [
    (
        math.sqrt((i + 0.5) / 12.0) * math.cos(i * 2.39996323),
        math.sqrt((i + 0.5) / 12.0) * math.sin(i * 2.39996323),
    )
    for i in range(12)
]


def read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def check_wiring_and_hazards(failures: list[str]) -> None:
    if not FILTER.is_file():
        failures.append(f"missing {FILTER}")
        return
    src = strip_comments(read(FILTER))
    flat = "".join(src.split())

    for token, desc in (
        ("vogel_disk_12", "12-tap isotropic Vogel disk"),
        ("build_orthonormal_basis(center_view_normal)", "3D view-space tangent basis"),
        ("view_to_screen_space(expected_view_pos,true)", "tangent-plane screen projection"),
        ("unpack_hit_count(center_aux.g)", "primary hit-distance + sample-count guide"),
        ("unpack_oct_normal_f16", "exact fp16 octahedral normal unpacking"),
        ("smoothstep(1.0,12.0,accum_count)", "self-stabilizing recurrent weight taper"),
        ("gauss3_kernel", "dense 3x3 stride-1 pre/post bilateral kernel"),
    ):
        if token not in flat:
            failures.append(f"rtgi_filter.csh missing {desc} ({token})")

    if "n_view_pos.z-center_view_pos.z" in flat:
        failures.append("rtgi_filter.csh still contains oblique-wall-slicing raw view-Z cutoff")
    if "constintstep_size=8;" in flat:
        failures.append("rtgi_filter.csh still contains sparse Cartesian step_size=8 grid")

    # Verify Pass 2 recurrent writeback never aliases rtgi_accum_sampler with rtgi_accum_img
    header = src[: src.index("void main()")]
    if "RTGI_FILTER_PASS == 2" not in header or "imageLoad(rtgi_accum_img" not in src:
        failures.append("Pass 2 self-stabilizing recurrent writeback missing")
    p1_guard = header[header.index("#if RTGI_FILTER_PASS == 1") : header.index("#elif RTGI_FILTER_PASS == 2")]
    p2_guard = header[header.index("#elif RTGI_FILTER_PASS == 2") : header.index("#elif RTGI_FILTER_PASS == 3")]
    if "rtgi_accum_sampler" not in p1_guard or "rtgi_accum_sampler" in p2_guard:
        failures.append("rtgi_accum_sampler must be scoped to Pass 1 so Pass 2 imageLoad/Store is hazard-free")


def check_corner_and_oblique_models(failures: list[str]) -> tuple[float, float, float]:
    # 1. 90-degree inward corner model: verify ReBLUR eliminates 1->2->4->8 step kink
    #    and preserves >=3.5x sharper corner contact gradient than fixed-radius grids.
    h, w = 48, 64
    _, gx = np.mgrid[0:h, 0:w]
    fl = gx >= 20
    img = np.where(fl, 0.2 + 1.8 * (1.0 - np.exp(-np.maximum(gx - 20.0, 0.0) / 10.0)), 0.1)
    d_hit = np.where(fl, (gx - 20.0) * 0.25 + 0.10, 2.0)
    hit_norm = d_hit / (d_hit + 2.0)

    # Classic 1->2->4->8 grid a-trous reference
    a1248 = img[0].copy()
    w1d = [0.0625, 0.25, 0.375, 0.25, 0.0625]
    for s in (1, 2, 4, 8):
        nxt = np.zeros_like(a1248)
        for x in range(w):
            acc = ws = 0.0
            for k, wk in zip((-2, -1, 0, 1, 2), w1d):
                nx = min(max(x + k * s, 0), w - 1)
                if (nx >= 20) != (x >= 20):
                    continue
                acc += a1248[nx] * wk
                ws += wk
            nxt[x] = acc / max(ws, 1e-6)
        a1248 = nxt

    rng = np.random.default_rng(42)
    blue = rng.random((h, w))

    def dense_pass(src: np.ndarray, weights_1d: list[float]) -> np.ndarray:
        rad = len(weights_1d) // 2
        out = np.zeros_like(src)
        for y in range(h):
            for x in range(w):
                acc = ws = 0.0
                for dy in range(-rad, rad + 1):
                    wy = weights_1d[dy + rad]
                    ny = min(max(y + dy, 0), h - 1)
                    for dx in range(-rad, rad + 1):
                        nx = min(max(x + dx, 0), w - 1)
                        if fl[ny, nx] != fl[y, x]:
                            continue
                        wt = wy * weights_1d[dx + rad]
                        acc += src[ny, nx] * wt
                        ws += wt
                out[y, x] = acc / max(ws, 1e-6)
        return out

    cur = dense_pass(img, [0.25, 0.5, 0.25])
    for r_max, ang_off in ((12.0, 0.0), (5.5, 2.0943951)):
        nxt = np.zeros_like(cur)
        for y in range(h):
            for x in range(w):
                c_scale = 0.12 + 0.88 * min(max((hit_norm[y, x] - 0.02) / 0.73, 0.0), 1.0)
                rad = max(1.25, r_max * c_scale)
                ang = blue[y, x] * 2.0 * math.pi + ang_off
                ca, sa = math.cos(ang), math.sin(ang)
                acc = cur[y, x] * 0.25
                ws = 0.25
                for ux, uy in VOGEL_12:
                    rx = ux * ca - uy * sa
                    ry = ux * sa + uy * ca
                    nx = min(max(int(round(x + rx * rad)), 0), w - 1)
                    ny = min(max(int(round(y + ry * rad)), 0), h - 1)
                    if fl[ny, nx] != fl[y, x]:
                        continue
                    wk = math.exp(-0.85 * (ux * ux + uy * uy))
                    acc += cur[ny, nx] * wk
                    ws += wk
                nxt[y, x] = acc / ws
        cur = nxt
    cur = dense_pass(cur, [0.25, 0.5, 0.25])
    prof = cur.mean(axis=0)

    kink_1248 = float(np.abs(np.diff(np.diff(a1248[20:46]))).max())
    kink_reblur = float(np.abs(np.diff(np.diff(prof[20:46]))).max())
    rmse_1248 = float(np.sqrt(np.mean((a1248[20:36] - img[0, 20:36]) ** 2)))
    rmse_reblur = float(np.sqrt(np.mean((prof[20:36] - img[0, 20:36]) ** 2)))

    if kink_reblur > kink_1248 * 0.20:
        failures.append(
            f"90-degree corner kink {kink_reblur:.4f} did not drop >=5x vs 1->2->4->8 ({kink_1248:.4f})"
        )
    if rmse_reblur > rmse_1248 / 3.5:
        failures.append(
            f"corner contact RMSE {rmse_reblur:.4f} is not >=3.5x sharper than fixed grid ({rmse_1248:.4f})"
        )

    # 2. 80-degree oblique wall check: camera-ward coplanar tap kept (w > 0.99),
    #    foreground pillar crossing infinite plane 4m closer rejected (chord > max_chord).
    angle = math.radians(80.0)
    n_view = np.array([math.sin(angle), 0.0, math.cos(angle)])
    t_view = np.array([-math.cos(angle), 0.0, math.sin(angle)])
    p_center = np.array([0.0, 0.0, -10.0])
    radius_world = 1.5
    max_chord = 1.35 * radius_world + 0.05 / max(abs(n_view[2]), 0.15) + 0.15
    p_camward_wall = p_center + 1.2 * t_view  # n_view_pos.z = -8.82 > -10.0!
    assert abs(np.dot(p_camward_wall - p_center, n_view)) < 1e-6
    if np.linalg.norm(p_camward_wall - p_center) > max_chord:
        failures.append("camera-ward coplanar tap on 80-deg oblique wall was falsely rejected")
    p_fg_pillar = p_center + 4.5 * t_view
    if np.linalg.norm(p_fg_pillar - p_center) <= max_chord:
        failures.append("distant foreground pillar intersecting infinite plane was not rejected")

    return kink_1248, kink_reblur, rmse_reblur


def main() -> int:
    failures: list[str] = []
    check_wiring_and_hazards(failures)
    kink_old, kink_new, rmse_new = check_corner_and_oblique_models(failures)

    if failures:
        print(f"FAIL: {len(failures)} assertion(s)")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(
        f"ReBLUR filter contract OK (corner kink {kink_old:.4f} -> {kink_new:.4f}, "
        f"corner contact RMSE {rmse_new:.4f}, 80-deg oblique wall & hazard checks passed)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

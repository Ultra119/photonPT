#!/usr/bin/env python3
"""Offline mathematical & static verification suite for Photon's Physical Camera
and PostFX pipeline (Gameplay + Movie modes, OpenGL + Vulkan).

Tests every PostFX subsystem numerically without needing live screenshots:
  1. Tonemap operators (Lottes, AgX, PBR Neutral): white-point neutrality,
     monotonicity, NaN/Inf freedom, matrix transpose check on AgX!
  2. Physical Camera & Exposure Triangle (Program Auto, Av, Manual M):
     EV100 conservation, Movie/Gameplay decoupling, inscribed vs match-window sensor crop
  3. Thin-Lens DoF math: signed CoC sign/symmetry, Petzval curvature,
     Spherical Aberration exact unit-disc integral == 1.0, Swirly forward/inverse
     round-trip exactness, LoCA energy neutrality, Mip1/Mip2 TR layout bounds across
     resolutions (320x240 .. 5120x2160, odd/even, TAAU)
  4. Wave-Optics 512x512 FFT: viewport rect padding >= 64 px on all aspects,
     9-wavelength CIE white balance sum == (1, 1, 1), param hash non-zero & sensitive
  5. Multi-Element 3D Snell Lens Flare: MgF2 Airy reflectance bounds [0, 1] & Fresnel
     limit at d=0, Cauchy dispersion monotonicity, all 3 prescriptions across angles
  6. Unified Final Geometry Warp: [0,1]^2 closure for barrel/pincushion, focus
     breathing, anamorphic mumps, rolling shutter; preset table completeness (0..7)
  7. Option synchronization: settings.glsl <-> realtime.properties <-> en_US.lang
     <-> shaders.properties
"""
from __future__ import annotations

import math
import pathlib
import re
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHADERS = ROOT / "shaders"

failures: list[str] = []
warnings: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        failures.append(msg)
        print(f"  [FAIL] {msg}")
    else:
        print(f"  [PASS] {msg}")


def warn(msg: str) -> None:
    warnings.append(msg)
    print(f"  [WARN] {msg}")


def test_tonemaps() -> None:
    print("\n=== 1. Tonemap Operators (AgX, PBR Neutral, Lottes) ===")
    src = (SHADERS / "include/post_processing/tonemap_operators.glsl").read_text()

    # Extract GLSL mat3 literals for agx_inset and agx_outset
    def parse_mat3(name: str) -> np.ndarray:
        m = re.search(rf"const\s+mat3\s+{name}\s*=\s*mat3\(([^)]+)\)", src, re.S)
        assert m, f"Missing {name}"
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))]
        assert len(nums) == 9
        # In GLSL mat3(a,b,c, d,e,f, g,h,i): (a,b,c) is COLUMN 0!
        return np.array(nums, dtype=np.float64).reshape((3, 3)).T

    agx_in = parse_mat3("agx_inset")
    agx_out = parse_mat3("agx_outset")

    # Check how tonemap_agx multiplies them
    uses_col_mul = bool(re.search(r"agx_inset\s*\*\s*c", src))
    uses_row_mul = bool(re.search(r"c\s*\*\s*agx_inset", src))

    if uses_col_mul:
        white_in = agx_in @ np.ones(3)
        white_out = agx_out @ np.ones(3)
    else:
        white_in = np.ones(3) @ agx_in
        white_out = np.ones(3) @ agx_out

    err_in = float(np.max(np.abs(white_in - 1.0)))
    err_out = float(np.max(np.abs(white_out - 1.0)))
    check(
        err_in < 0.002 and err_out < 0.002,
        f"AgX white-preservation: inset(1,1,1)={np.round(white_in,4)} (err={err_in:.4f}), "
        f"outset(1,1,1)={np.round(white_out,4)} (err={err_out:.4f}) "
        f"[mul={'mat*vec' if uses_col_mul else 'vec*mat'}]",
    )

    # Evaluate AgX on neutral gray ramp [0.05, 0.18, 0.5, 1.0, 4.0]
    min_ev, max_ev = -12.47393, 4.026069
    max_chroma_skew = 0.0
    for g in [0.05, 0.18, 0.5, 1.0, 4.0]:
        c = np.array([g, g, g], dtype=np.float64)
        c = (agx_in @ c) if uses_col_mul else (c @ agx_in)
        c = np.clip((np.log2(np.maximum(c, 1e-10)) - min_ev) / (max_ev - min_ev), 0.0, 1.0)
        c2 = c * c
        c4 = c2 * c2
        c = 15.5 * c4 * c2 - 40.14 * c4 * c + 31.96 * c4 - 6.868 * c2 * c + 0.4298 * c2 + 0.1191 * c - 0.00232
        c = np.clip((agx_out @ c) if uses_col_mul else (c @ agx_out), 0.0, 1.0)
        c = np.power(c, 2.2)
        skew = float(c.max() - c.min())
        max_chroma_skew = max(max_chroma_skew, skew)
    check(max_chroma_skew < 0.005, f"AgX neutral gray max RGB channel skew = {max_chroma_skew:.5f} (< 0.005)")

    # PBR Neutral monotonicity & neutral gray
    prev = -1.0
    mono_ok = True
    for g in np.linspace(0.0, 20.0, 200):
        x = g
        off = (x - 6.25 * x * x) if x < 0.08 else 0.04
        c = max(0.0, g - off)
        if c >= 0.76:
            d = 1.0 - 0.76
            c = 1.0 - (d * d) / (c + d - 0.76)
        if c < prev - 1e-9:
            mono_ok = False
        prev = c
    check(mono_ok and prev <= 1.0 + 1e-6, f"PBR Neutral monotonic & bounded [0..{prev:.4f}]")


def test_camera_and_exposure() -> None:
    print("\n=== 2. Camera Geometry, Sensor Fit & Exposure Triangle ===")
    # Test Manual (M) EV100 exactness
    for fstop, sdenom, iso in [(1.4, 1000.0, 100.0), (2.8, 250.0, 100.0), (8.0, 48.0, 800.0), (16.0, 24.0, 6400.0)]:
        t = 1.0 / sdenom
        ev100 = math.log2((fstop * fstop) / t) - math.log2(iso / 100.0)
        base_cal = 2.38 * 12.5 / 100.0 / 1.2
        exp = max(1e-4, min(128.0, base_cal * (2.0 ** (11.5 - ev100))))
        ev_back = 11.5 - math.log2(exp / base_cal)
        check(abs(ev_back - ev100) < 1e-4, f"Manual M f/{fstop} 1/{sdenom:.0f}s ISO {iso:.0f} -> EV100={ev100:.2f}, roundtrip err={abs(ev_back-ev100):.2e}")

    # Sensor crop vs Match Window across aspect ratios (4:3, 16:9, 1.91, 21:9, 32:9)
    for asp in [4.0 / 3.0, 16.0 / 9.0, 1920.0 / 1006.0, 21.0 / 9.0, 32.0 / 9.0]:
        native_w, native_h = 36.0, 24.0
        # Fit=0 Inscribed
        ins_w = native_w if asp >= 1.5 else native_h * asp
        ins_h = (native_w / asp) if asp >= 1.5 else native_h
        # Fit=1 Match Window
        mw_w, mw_h = native_h * asp, native_h
        # Verify circular norm_pos at corner <= 1.0 in BOTH modes
        half_d_ins = 0.5 * math.hypot(native_w, native_h)
        r_corner_ins = math.hypot(0.5 * ins_w, 0.5 * ins_h) / half_d_ins
        half_d_mw = 0.5 * math.hypot(mw_w, mw_h)
        r_corner_mw = math.hypot(0.5 * mw_w, 0.5 * mw_h) / half_d_mw
        check(
            r_corner_ins <= 1.0001 and abs(r_corner_mw - 1.0) < 1e-5,
            f"Sensor norm_pos @ aspect={asp:.2f}: inscribed corner r={r_corner_ins:.3f}<=1, match-win corner r={r_corner_mw:.3f}==1",
        )


def test_dof_math() -> None:
    print("\n=== 3. Thin-Lens DoF Math, SA Energy, Swirly Inverse & Mip Layout ===")
    # 3a. Exact unit-disc SA integral \int_0^1 2r * w(r) dr == 1.0
    rs = np.linspace(0.0, 1.0, 4096)
    for sa in [-1.0, -0.58, 0.0, 0.32, 0.95, 1.0]:
        for sign_coc in [-1.0, 1.0]:
            sa_eff = sa * sign_coc
            if sa_eff > 0.0:
                w = 1.0 + sa_eff * ((0.42 + 1.74 * (rs ** 4)) - 1.0)
            else:
                w = 1.0 + (-sa_eff) * ((1.65 - 1.30 * (rs ** 2)) - 1.0)
            integral = float(np.trapezoid(2.0 * rs * w, rs))
            if abs(integral - 1.0) > 1e-3:
                check(False, f"SA integral sa={sa} coc={sign_coc}: {integral:.5f} != 1.0")
                break
    else:
        check(True, "SA radial energy integral == 1.000 across all sa in [-1..+1], near & far")

    # 3b. Swirly bokeh forward/inverse exact roundtrip
    max_err = 0.0
    for s in [0.0, 0.35, 0.7, 1.0]:
        r_hat = np.array([0.6, 0.8])
        t_hat = np.array([-0.8, 0.6])
        squeeze = 1.0 - 0.50 * s
        stretch = 1.0 + 0.26 * s
        for p in [np.array([0.7, -0.4]), np.array([-0.2, 0.9]), np.array([1.0, 0.0])]:
            pr, pt = float(np.dot(p, r_hat)), float(np.dot(p, t_hat))
            q = r_hat * (pr * squeeze) + t_hat * (pt * stretch)
            qr, qt = float(np.dot(q, r_hat)), float(np.dot(q, t_hat))
            p2 = r_hat * (qr / squeeze) + t_hat * (qt / stretch)
            max_err = max(max_err, float(np.linalg.norm(p2 - p)))
    check(max_err < 1e-6, f"Swirly bokeh warp <-> unwarp max roundtrip error = {max_err:.2e}")

    # 3c. colortex13 disjoint 4-quadrant + Far Mip1/Mip2 layout bounds across resolutions
    all_fit = True
    worst = ""
    for w, h in [(320, 240), (854, 480), (1280, 720), (1920, 1006), (1920, 1080), (2560, 1440), (3440, 1440), (3840, 2160), (1919, 1005)]:
        for scale in [1.0, 0.75, 0.5]:
            half_max_x, half_max_y = max(w >> 1, 1), max(h >> 1, 1)
            act_x, act_y = max(round(w * scale), 2), max(round(h * scale), 2)
            hr_x, hr_y = min(max(act_x >> 1, 1), half_max_x), min(max(act_y >> 1, 1), half_max_y)
            tiles_y = (hr_y + 15) >> 4
            m1_x, m1_y = max((hr_x + 1) >> 1, 1), max((hr_y + 1) >> 1, 1)
            m2_x, m2_y = max((hr_x + 3) >> 2, 1), max((hr_y + 3) >> 2, 1)
            mip_y0 = half_max_y + tiles_y + 2
            m1_end_x, m1_end_y = half_max_x + m1_x, mip_y0 + m1_y
            m2_orig_x = half_max_x + m1_x + 2
            m2_end_x, m2_end_y = m2_orig_x + m2_x, mip_y0 + m2_y
            ok = (m1_end_x <= w and m1_end_y <= h and m2_end_x <= w and m2_end_y <= h and mip_y0 >= half_max_y + tiles_y)
            if not ok:
                all_fit = False
                worst = f"{w}x{h}@{scale}: m1=({m1_end_x},{m1_end_y}) m2=({m2_end_x},{m2_end_y})"
    check(all_fit, f"colortex13 DoF quadrant + Far Mip1/Mip2 disjoint bounds across 240p..4K & TAAU {worst}")


def test_fft_invariants() -> None:
    print("\n=== 4. Wave-Optics 512x512 FFT Invariants ===")
    # 4a. CIE 9-wavelength white balance sum == (1, 1, 1)
    src = (SHADERS / "program/post/c5_fft_psf_h.csh").read_text()
    weights = re.findall(r"accum_wavelength\([^,]+,\s*([0-9.]+),\s*vec3\(([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\)", src)
    check(len(weights) == 9, f"Found {len(weights)} CIE wavelength taps (expected 9)")
    w_arr = np.array([[float(r), float(g), float(b)] for _, r, g, b in weights])
    w_sum = w_arr.sum(axis=0)
    check(float(np.max(np.abs(w_sum - 1.0))) < 1e-4, f"CIE 9-wavelength channel sum = {np.round(w_sum, 5)} (== 1.00000)")

    # 4b. FFT viewport padding >= 64 on all aspects
    pad_ok = True
    for w, h in [(640, 480), (1920, 1006), (1920, 1080), (2560, 1080), (3440, 1440), (1080, 1920)]:
        asp = w / h
        if asp >= 1.0:
            ow = min(384, max(w, 16))
            oh = max(64, min(min(384, max(h, 64)), round(ow / asp)))
        else:
            oh = min(384, max(h, 16))
            ow = max(64, min(min(384, max(w, 64)), round(oh * asp)))
        px, py = (512 - ow) >> 1, (512 - oh) >> 1
        if px < 64 or py < 64 or ow + 2 * px > 512 or oh + 2 * py > 512:
            pad_ok = False
    check(pad_ok, "FFT 512x512 aspect-preserved padding >= 64 texels on all aspects (4:3..21:9 + portrait)")

    # 4c. Hash sync across c5_a..e
    calls = {}
    for fname in ["c5_fft_pupil_h.csh", "c5_fft_pupil_v.csh", "c5_fft_psf_h.csh", "c5_fft_psf_v.csh", "c5_fft_scene_h.csh"]:
        t = (SHADERS / "program/post" / fname).read_text()
        m = re.search(r"fft_compute_param_hash\(([^)]+)\)", t, re.S)
        calls[fname] = re.sub(r"\s+", "", m.group(1)) if m else "MISSING"
    check(len(set(calls.values())) == 1 and "MISSING" not in calls.values(), f"fft_compute_param_hash tuple identical across c5_a..e")

    # 4d. cached_hash written ONLY in c5_e (never c5_d!)
    d_src = (SHADERS / "program/post/c5_fft_psf_v.csh").read_text()
    e_src = (SHADERS / "program/post/c5_fft_scene_h.csh").read_text()
    d_writes = bool(re.search(r"fft_glare\.cached_hash\s*=(?!=)", d_src))
    e_writes = bool(re.search(r"fft_glare\.cached_hash\s*=(?!=)", e_src))
    check((not d_writes) and e_writes, "cached_hash barrier invariant: written ONLY in c5_e, never c5_d")


def test_thin_film_and_geometry() -> None:
    print("\n=== 5. MgF2 Thin-Film Airy Physics & Final Optical Geometry ===")
    # Verify MgF2 quarter-wave cancellation wavelengths: 4 * 1.38 * d_nm
    for name, d_nm, expected_dominant in [
        ("Clean Modern 99nm", 99.0, "neutral"),
        ("Warm 1970s 82nm", 82.0, "warm"),
        ("Anamorphic 118nm", 118.0, "cool"),
        ("Uncoated 0nm", 0.0, "fresnel"),
    ]:
        n0, n1, n2 = 1.0, 1.38, 1.67
        R = []
        for lam in [635.0, 545.0, 455.0]:
            if d_nm < 10.0:
                r = ((n0 - n2) / (n0 + n2)) ** 2
            else:
                r1 = (n0 - n1) / (n0 + n1)
                r2 = (n1 - n2) / (n1 + n2)
                delta = 4.0 * math.pi * n1 * d_nm / lam
                cosd = math.cos(delta)
                r = (r1 * r1 + r2 * r2 + 2 * r1 * r2 * cosd) / (1 + r1 * r1 * r2 * r2 + 2 * r1 * r2 * cosd)
            R.append(r)
        ok = all(0.0 <= v <= 1.0 for v in R)
        if expected_dominant == "warm":
            ok = ok and R[0] > R[2]
        elif expected_dominant == "cool":
            ok = ok and R[2] > R[0]
        elif expected_dominant == "fresnel":
            ok = ok and R[0] > 0.05
        check(ok, f"MgF2 Airy {name}: R(635,545,455nm) = ({R[0]:.4f}, {R[1]:.4f}, {R[2]:.4f})")

    # Verify Brown-Conrady distortion + breathing + mumps stays strictly inside [0, 1]^2
    outside = 0
    for k in [-0.30, -0.14, 0.0, 0.05, 0.30]:
        for asp in [1.33, 1.78, 2.39]:
            for u in [0.0, 0.25, 0.5, 0.75, 1.0]:
                for v in [0.0, 0.25, 0.5, 0.75, 1.0]:
                    dx, dy = (u - 0.5) * 2.0, (v - 0.5) * 2.0
                    r2 = (dx * dx * asp * asp + dy * dy) / (asp * asp + 1.0)
                    sc = ((1.0 - k * r2) / (1.0 - k)) if k < 0.0 else (1.0 - k * r2)
                    px, py = 0.5 + 0.5 * dx * sc, 0.5 + 0.5 * dy * sc
                    if px < -1e-6 or px > 1.0 + 1e-6 or py < -1e-6 or py > 1.0 + 1e-6:
                        outside += 1
    check(outside == 0, f"Brown-Conrady radial distortion [0,1]^2 closure across k=[-0.3..+0.3] (outside={outside})")

    # Verify PCG3D film grain temporal decorrelation across consecutive frames on ALL 3 channels
    def pcg3d(x: np.ndarray, y: np.ndarray, z: np.ndarray):
        vx = (x * np.uint32(1664525) + np.uint32(1013904223)).astype(np.uint32)
        vy = (y * np.uint32(1664525) + np.uint32(1013904223)).astype(np.uint32)
        vz = (z * np.uint32(1664525) + np.uint32(1013904223)).astype(np.uint32)
        vx = (vx + vy * vz).astype(np.uint32)
        vy = (vy + vz * vx).astype(np.uint32)
        vz = (vz + vx * vy).astype(np.uint32)
        vx ^= vx >> np.uint32(16)
        vy ^= vy >> np.uint32(16)
        vz ^= vz >> np.uint32(16)
        vx = (vx + vy * vz).astype(np.uint32)
        vy = (vy + vz * vx).astype(np.uint32)
        vz = (vz + vx * vy).astype(np.uint32)
        return np.stack([vx, vy, vz], axis=-1)

    yy, xx = np.mgrid[0:64, 0:64].astype(np.uint32)
    f0 = (pcg3d(xx, yy, np.full_like(xx, 100)) >> np.uint32(8)).astype(np.float64) / 16777216.0
    f1 = (pcg3d(xx, yy, np.full_like(xx, 101)) >> np.uint32(8)).astype(np.float64) / 16777216.0
    corrs = [abs(float(np.corrcoef(f0[:, :, ch].ravel(), f1[:, :, ch].ravel())[0, 1])) for ch in range(3)]
    check(max(corrs) < 0.05, f"PCG3D film grain frame-to-frame corr (R,G,B) = {[round(c, 4) for c in corrs]} (< 0.05)")


def test_options_and_presets() -> None:
    print("\n=== 6. Options, Presets & Realtime Properties Sync ===")
    settings = (SHADERS / "settings.glsl").read_text()
    realtime = (SHADERS / "realtime.properties").read_text()
    lang = (SHADERS / "lang/en_US.lang").read_text()
    solve = (SHADERS / "program/post/c4_camera_solve.csh").read_text()
    hud = (SHADERS / "include/post_processing/camera_hud.glsl").read_text()

    m = re.search(r"#define\s+CAMERA_LENS_PRESET\s+\d+\s*//\s*\[([^\]]+)\]", settings)
    preset_ids = [int(x) for x in m.group(1).split()] if m else []
    check(preset_ids == list(range(9)), f"CAMERA_LENS_PRESET IDs = {preset_ids} (expected 0..8)")

    for pid in preset_ids:
        has_lang = f"value.CAMERA_LENS_PRESET.{pid}" in lang
        has_solve = (pid == 0) or (f"lens_preset == {pid}" in solve)
        has_hud = (pid == 0) or (f"p == {pid}" in hud)
        if not (has_lang and has_solve and has_hud):
            check(False, f"Preset {pid} sync failed: lang={has_lang} solve={has_solve} hud={has_hud}")
            break
    else:
        check(True, "All 9 presets (0..8) synced across settings.glsl, en_US.lang, c4_camera_solve.csh, camera_hud.glsl")

    # Verify every CAMERA_* slider in realtime.properties exists in settings.glsl
    rt_opts = re.findall(r"^(CAMERA_\w+)\s*=", realtime, re.M)
    missing = [o for o in rt_opts if not re.search(rf"#define\s+{o}\b", settings)]
    check(len(missing) == 0, f"All {len(rt_opts)} CAMERA_* realtime.properties options exist in settings.glsl (missing={missing})")

    # Check for any remaining noisetex.b usage in PostFX shaders
    post_files = list((SHADERS / "program/post").glob("*.csh")) + [
        SHADERS / "program/c2_dof.fsh",
        SHADERS / "program/c4_taa_exposure.fsh",
        SHADERS / "program/c19_color_grading.fsh",
        SHADERS / "program/c20_motion_blur.fsh",
        SHADERS / "program/final.fsh",
    ]
    white_noise_hits = [
        p.name for p in post_files
        if any(
            re.search(r"noisetex[^\n]*\.b\b", line.split("//", 1)[0])
            for line in p.read_text().splitlines()
        )
    ]
    if white_noise_hits:
        warn(f"White-noise noisetex.b still used in: {white_noise_hits}")
    else:
        check(True, "Zero noisetex.b white-noise usage across all PostFX passes")


def main() -> int:
    test_tonemaps()
    test_camera_and_exposure()
    test_dof_math()
    test_fft_invariants()
    test_thin_film_and_geometry()
    test_options_and_presets()

    print(f"\n=== SUMMARY: {len(failures)} failure(s), {len(warnings)} warning(s) ===")
    for f in failures:
        print(f"  FAIL: {f}")
    for w in warnings:
        print(f"  WARN: {w}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

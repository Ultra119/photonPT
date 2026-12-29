#!/usr/bin/env python3
"""Diagnostic tool for live RTGI inspection via Viewfinder MCP."""

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder  # noqa: E402


def cmd_status(vf, _args):
    diag = vf.tool(
        "get_diagnostics",
        compact=False,
        sections=[
            "environment",
            "shaderpack",
            "render",
            "errors",
            "textures",
            "ssbos",
        ],
    )
    rs = vf.tool("get_render_settings")
    print("=== RENDER SETTINGS ===")
    print(json.dumps(rs, indent=2))
    print("=== ENVIRONMENT ===")
    print(json.dumps(diag.get("environment"), indent=2))
    print("=== RENDER ===")
    print(json.dumps(diag.get("render"), indent=2))
    print("=== SHADERPACK ===")
    sp = diag.get("shaderpack", {})
    print(
        json.dumps(
            {k: v for k, v in sp.items() if k != "options"},
            indent=2,
        )
    )
    opts = sp.get("options", {})
    interesting = {
        k: v
        for k, v in sorted(opts.items())
        if any(
            tok in k
            for tok in (
                "RTGI",
                "PT_",
                "RT_",
                "TAA",
                "INFO",
                "SHADOW",
                "shadow",
                "VOXEL",
                "RESTIR",
                "WORLD_CACHE",
                "GI_DEBUG",
            )
        )
    }
    print("=== ACTIVE OPTIONS (RTGI/TAA/SHADOW) ===")
    print(json.dumps(interesting, indent=2))
    print("=== ERRORS ===")
    print(json.dumps(diag.get("errors"), indent=2))
    print("=== RTGI TEXTURES ===")
    texs = diag.get("textures", [])
    if isinstance(texs, dict):
        texs = texs.get("items", texs.get("textures", []))
    for t in texs:
        name = str(t.get("name", ""))
        if any(k in name for k in ("rtgi", "voxel", "colortex")):
            print(
                f"  {name:28s} {t.get('width')}x{t.get('height')}x{t.get('depth', 1)} "
                f"{t.get('format', t.get('internalFormat', ''))}"
            )
    print("=== SSBOS ===")
    print(json.dumps(diag.get("ssbos"), indent=2))


def cmd_inspect(vf, args):
    for name in args.names:
        res = vf.tool("inspect_texture", name=name, samples=args.samples)
        print(f"=== TEXTURE {name} ===")
        print(json.dumps(res, indent=2))


def cmd_ssbo(vf, args):
    for idx in args.indices:
        res = vf.tool(
            "inspect_ssbo",
            index=idx,
            bytes=args.bytes,
            offset=args.offset,
            scan=args.scan,
        )
        print(f"=== SSBO {idx} ===")
        print(json.dumps(res, indent=2))


def dump_raw_rgba(vf, name, dtype, channels=4):
    res = vf.tool("dump_texture", name=name, format="raw")
    path = pathlib.Path(res["path"])
    w = int(res["width"])
    h = int(res["height"])
    arr = np.frombuffer(path.read_bytes(), dtype=dtype)
    return arr.reshape(h, w, channels), res


def cmd_temporal_diff(vf, args):
    """Dump an RTGI texture across N frames and quantify temporal fluctuation & spatial blobs."""
    vf.tool("control_ticks", action="freeze")
    time.sleep(0.2)
    frames = []
    meta = None
    for i in range(args.frames):
        arr, meta = dump_raw_rgba(vf, args.name, np.float16 if args.f16 else np.float32)
        frames.append(arr.astype(np.float32))
        if i + 1 < args.frames:
            time.sleep(args.delay)

    stack = np.stack(frames, axis=0)  # (N, H, W, 4)
    rgb = stack[..., :3]
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    mean_lum = np.mean(lum, axis=0)
    std_lum = np.std(lum, axis=0)
    max_lum = np.max(lum, axis=0)
    min_lum = np.min(lum, axis=0)
    valid = mean_lum > 1e-4

    rel_std = np.where(valid, std_lum / np.maximum(mean_lum, 1e-4), 0.0)
    rel_range = np.where(valid, (max_lum - min_lum) / np.maximum(mean_lum, 1e-4), 0.0)

    print(
        f"Texture {args.name}: {meta['width']}x{meta['height']} "
        f"frames={args.frames} valid_px={int(valid.sum())}/{valid.size}"
    )
    if valid.any():
        v_rel = rel_std[valid]
        v_rng = rel_range[valid]
        v_std = std_lum[valid]
        v_mean = mean_lum[valid]
        print(
            f"  mean_lum:  p50={np.percentile(v_mean, 50):.4f} "
            f"p90={np.percentile(v_mean, 90):.4f} p99={np.percentile(v_mean, 99):.4f} max={v_mean.max():.4f}"
        )
        print(
            f"  std_lum:   p50={np.percentile(v_std, 50):.4f} "
            f"p90={np.percentile(v_std, 90):.4f} p99={np.percentile(v_std, 99):.4f} max={v_std.max():.4f}"
        )
        print(
            f"  rel_std:   p50={np.percentile(v_rel, 50):.4f} "
            f"p90={np.percentile(v_rel, 90):.4f} p99={np.percentile(v_rel, 99):.4f} max={v_rel.max():.4f}"
        )
        print(
            f"  rel_range: p50={np.percentile(v_rng, 50):.4f} "
            f"p90={np.percentile(v_rng, 90):.4f} p99={np.percentile(v_rng, 99):.4f} max={v_rng.max():.4f}"
        )
        # Spatial autocorrelation of frame-to-frame delta (measures blob size in texels!)
        delta = lum[1:] - lum[:-1]
        d_var = np.mean(delta * delta)
        if d_var > 1e-12:
            corrs = []
            for lag in (1, 2, 4, 8, 16):
                c_x = np.mean(delta[:, :, :-lag] * delta[:, :, lag:]) / d_var
                c_y = np.mean(delta[:, :-lag, :] * delta[:, lag:, :]) / d_var
                corrs.append(f"lag{lag}=({c_x:.3f},{c_y:.3f})")
            print("  delta spatial autocorr (x,y): " + " ".join(corrs))


def cmd_energy_ab(vf, args):
    """Compare raw/accum/filtered energy & valid pixel counts across A/B/D/F/J."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_bench_profiles import load_profiles
    from vk_rtgi_bench import dump_raw, read_shader_txt

    all_profiles = load_profiles(ROOT / "shaders" / "shaders.properties")
    ultra_base = dict(all_profiles["ultra"])
    diag = vf.tool("get_diagnostics", compact=True, sections=["shaderpack"])
    pack_path = pathlib.Path(diag["shaderpack"]["path"])
    orig_opts = read_shader_txt(pack_path.with_suffix(".txt"))

    cases = [
        ("A_restir_gi", {"RTGI_RESTIR_GI": True, "RTGI_RAY_COUNT": "1", "RTGI_WORLD_CACHE": True, "RTGI_RESTIR_DI": True}),
        ("B_1r_di_wc", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "1", "RTGI_WORLD_CACHE": True, "RTGI_RESTIR_DI": True}),
        ("D_2r_di_wc", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "2", "RTGI_WORLD_CACHE": True, "RTGI_RESTIR_DI": True}),
        ("F_4r_di_wc", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "4", "RTGI_WORLD_CACHE": True, "RTGI_RESTIR_DI": True}),
        ("J_1r_pure", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "1", "RTGI_WORLD_CACHE": False, "RTGI_RESTIR_DI": False}),
        ("K_4r_pure", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "4", "RTGI_WORLD_CACHE": False, "RTGI_RESTIR_DI": False}),
    ]
    vf.tool("control_ticks", action="freeze")
    try:
        for name, ov in cases:
            opts = dict(ultra_base)
            opts.update(ov)
            vf.tool("set_shader_options", reset=True, options=opts)
            time.sleep(2.5)
            vf.tool("flush_history")
            vf.tool("profile_frames", frames=80, maxSeconds=60, includeSamples=False)

            acc, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
            flt, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
            flt = flt.astype(np.float32)
            st, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
            gd, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)

            covered = (gd[..., 3] & (1 << 13)) != 0
            raw_valid = (gd[..., 3] & (1 << 14)) != 0
            flt_ok = flt[..., 3] >= 0.0
            acc_lum = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
            flt_lum = 0.2126 * flt[..., 0] + 0.7152 * flt[..., 1] + 0.0722 * flt[..., 2]
            age = st[..., 2]
            var = st[..., 0]

            # Center 50% crop for clean terrain check
            h, w = covered.shape
            mask = covered & flt_ok
            print(
                f"{name:12s} | cov={int(covered.sum()):6d} valid={int(raw_valid.sum()):6d} ({100*raw_valid.sum()/max(covered.sum(),1):5.1f}%) "
                f"| acc_lum={acc_lum[mask].mean():.4f} flt_lum={flt_lum[mask].mean():.4f} "
                f"| p50={np.percentile(flt_lum[mask], 50):.4f} p95={np.percentile(flt_lum[mask], 95):.4f} "
                f"| age_p50={np.percentile(age[mask], 50):4.1f} var_p50={np.percentile(var[mask], 50):.5f}",
                flush=True,
            )
    finally:
        vf.tool("control_ticks", action="resume")
        vf.tool("set_shader_options", reset=True, options=orig_opts)


def cmd_contrast_ab(vf, args):
    """Compare saturation, spatial contrast, and filter blur vs converged 8-ray reference."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_bench_profiles import load_profiles
    from vk_rtgi_bench import dump_raw, read_shader_txt

    all_profiles = load_profiles(ROOT / "shaders" / "shaders.properties")
    ultra_base = dict(all_profiles["ultra"])
    diag = vf.tool("get_diagnostics", compact=True, sections=["shaderpack"])
    pack_path = pathlib.Path(diag["shaderpack"]["path"])
    orig_opts = read_shader_txt(pack_path.with_suffix(".txt"))

    cases = [
        ("REF_8r_3b_pure", {
            "RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "8", "PT_BOUNCES": "3",
            "RTGI_SPP_CAP": "255", "RTGI_MIN_ACCUM": "0.0", "RTGI_ADAPT_STRENGTH": "0.0",
            "RTGI_FILTER_PHI": "4.0", "INFO": "4",
        }, 120),
        ("ULTRA_restir_gi", {
            "RTGI_RESTIR_GI": True, "RTGI_RAY_COUNT": "1", "PT_BOUNCES": "2",
            "INFO": "3",
        }, 80),
        ("4r_3b_stock", {
            "RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "4", "PT_BOUNCES": "3",
            "INFO": "3",
        }, 80),
        ("4r_3b_spp255_phi4", {
            "RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "4", "PT_BOUNCES": "3",
            "RTGI_SPP_CAP": "255", "RTGI_FILTER_PHI": "4.0", "INFO": "3",
        }, 80),
    ]
    vf.tool("control_ticks", action="freeze")
    ref_acc = None
    try:
        for name, ov, warm in cases:
            opts = dict(ultra_base)
            opts.update(ov)
            vf.tool("set_shader_options", reset=True, options=opts)
            time.sleep(2.5)
            vf.tool("flush_history")
            vf.tool("profile_frames", frames=warm, maxSeconds=60, includeSamples=False)

            acc, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
            flt, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
            flt = flt.astype(np.float32)
            st, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
            gd, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)

            mask = ((gd[..., 3] & (1 << 13)) != 0) & (flt[..., 3] >= 0.0)
            a_rgb = acc[..., :3]
            f_rgb = flt[..., :3]
            a_lum = 0.2126 * a_rgb[..., 0] + 0.7152 * a_rgb[..., 1] + 0.0722 * a_rgb[..., 2]
            f_lum = 0.2126 * f_rgb[..., 0] + 0.7152 * f_rgb[..., 1] + 0.0722 * f_rgb[..., 2]

            # Chroma / saturation metric: (max(R,G,B) - min(R,G,B)) / max(max(R,G,B), 1e-4)
            f_max = np.max(f_rgb, axis=-1)
            f_min = np.min(f_rgb, axis=-1)
            f_sat = np.where(f_max > 1e-3, (f_max - f_min) / np.maximum(f_max, 1e-4), 0.0)

            # Local spatial contrast (mean abs gradient |L(x+2)-L(x)| / mean L)
            gx = np.abs(f_lum[:, 2:] - f_lum[:, :-2])
            gy = np.abs(f_lum[2:, :] - f_lum[:-2, :])
            m_grad = mask[:, 2:] & mask[:, :-2]
            grad_norm = float(gx[m_grad].mean() / max(f_lum[mask].mean(), 1e-5))

            if ref_acc is None:
                ref_acc = a_rgb.copy()
                l1_err = 0.0
                bias_ratio = 1.0
            else:
                l1_err = float(np.mean(np.abs(f_rgb[mask] - ref_acc[mask])))
                ref_l = 0.2126 * ref_acc[..., 0] + 0.7152 * ref_acc[..., 1] + 0.0722 * ref_acc[..., 2]
                bias_ratio = float(f_lum[mask].mean() / max(ref_l[mask].mean(), 1e-6))

            print(
                f"{name:18s} | acc_lum={a_lum[mask].mean():.4f} flt_lum={f_lum[mask].mean():.4f} "
                f"(vsRef={bias_ratio:.2f}x L1={l1_err:.4f}) "
                f"| sat={f_sat[mask].mean():.3f} contrast={grad_norm:.3f} "
                f"| age_p50={np.percentile(st[..., 2][mask], 50):5.1f} se_p50={np.percentile(flt[..., 3][mask], 50):.5f}",
                flush=True,
            )
    finally:
        vf.tool("control_ticks", action="resume")
        vf.tool("set_shader_options", reset=True, options=orig_opts)


def cmd_diagnose_live(vf, _args):
    """Read-only deep inspection of current live scene: raw/accum/filtered/stats/guide/SSBO0."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_rtgi_bench import dump_raw

    vf.tool("control_ticks", action="freeze")
    try:
        # Capture 8 frames of filtered + accum (frozen ticks!)
        flt_frames = []
        acc_frames = []
        raw_frames = []
        for i in range(8):
            f_arr, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
            a_arr, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
            r_arr, _ = dump_raw(vf, "rtgi_raw_img", np.float16)
            flt_frames.append(f_arr.astype(np.float32))
            acc_frames.append(a_arr)
            raw_frames.append(r_arr.astype(np.float32))
            if i < 7:
                time.sleep(0.06)

        st, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
        gd, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
    finally:
        vf.tool("control_ticks", action="resume")

    flt = np.stack(flt_frames, axis=0)  # (N, H, W, 4)
    acc = np.stack(acc_frames, axis=0)
    raw = np.stack(raw_frames, axis=0)
    f_lum = 0.2126 * flt[..., 0] + 0.7152 * flt[..., 1] + 0.0722 * flt[..., 2]
    a_lum = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
    r_lum = 0.2126 * raw[..., 0] + 0.7152 * raw[..., 1] + 0.0722 * raw[..., 2]

    covered = (gd[..., 3] & (1 << 13)) != 0
    raw_valid = (gd[..., 3] & (1 << 14)) != 0
    flt_ok = np.all(flt[..., 3] >= 0.0, axis=0) & covered

    f_mean = f_lum.mean(axis=0)
    f_std = f_lum.std(axis=0)
    f_rng = f_lum.max(axis=0) - f_lum.min(axis=0)
    a_mean = a_lum.mean(axis=0)
    a_std = a_lum.std(axis=0)
    a_rng = a_lum.max(axis=0) - a_lum.min(axis=0)

    # Decode depth and normal from guide
    depth = gd[..., 1].view(np.float32)
    nx = (gd[..., 2] & 0xFFFF).astype(np.float32) / 65535.0
    ny = ((gd[..., 2] >> 16) & 0xFFFF).astype(np.float32) / 65535.0
    age = st[..., 2]
    var = st[..., 0]

    print(f"Grid: {gd.shape[1]}x{gd.shape[0]} covered={int(covered.sum())} raw_valid={int(raw_valid.sum())} flt_ok={int(flt_ok.sum())}")
    for label, d_lo, d_hi in [("near <12m", 0.1, 12.0), ("mid 12-30m", 12.0, 30.0), ("far 30-90m", 30.0, 90.0)]:
        m = flt_ok & (depth >= d_lo) & (depth < d_hi) & (f_mean > 0.05)
        if m.sum() < 100:
            continue
        f_rel = f_std[m] / np.maximum(f_mean[m], 1e-4)
        a_rel = a_std[m] / np.maximum(a_mean[m], 1e-4)
        f_rr = f_rng[m] / np.maximum(f_mean[m], 1e-4)
        print(
            f"  {label:11s} (px={int(m.sum()):6d}): "
            f"acc_rstd p50={np.percentile(a_rel,50)*100:4.2f}% p95={np.percentile(a_rel,95)*100:5.2f}% p99={np.percentile(a_rel,99)*100:5.2f}% | "
            f"flt_rstd p50={np.percentile(f_rel,50)*100:4.2f}% p95={np.percentile(f_rel,95)*100:5.2f}% p99={np.percentile(f_rel,99)*100:5.2f}% | "
            f"flt_rr p99={np.percentile(f_rr,99)*100:5.1f}% max={f_rr.max()*100:5.1f}% | "
            f"age p10={np.percentile(age[m],10):4.1f} p50={np.percentile(age[m],50):4.1f}"
        )

    # Spatial structure check: check for periodic grid / blockiness at lags 1..16 on SINGLE frame and DELTA
    # Look at center terrain patch (mid+far)
    df = (f_lum[1:] - f_lum[:-1]) * flt_ok[None, :, :]
    da = (a_lum[1:] - a_lum[:-1]) * flt_ok[None, :, :]
    for name, arr in [("DELTA_ACCUM", da), ("DELTA_FILTERED", df)]:
        v = float(np.mean(arr * arr))
        cs = []
        for lag in (1, 2, 3, 4, 6, 8, 12, 16):
            cx = float(np.mean(arr[:, :, :-lag] * arr[:, :, lag:]) / max(v, 1e-12))
            cy = float(np.mean(arr[:, :-lag, :] * arr[:, lag:, :]) / max(v, 1e-12))
            cs.append(f"{lag}:({cx:+.2f},{cy:+.2f})")
        print(f"  {name:15s} autocorr: " + " ".join(cs))

    # Check high-frequency spatial error (|filtered - local_5x5_mean| and |accum - filtered|)
    # AND check periodic 4/8-pixel step edges (JPEG blockiness!)
    f0 = f_lum[-1]
    a0 = a_lum[-1]
    for label, img in [("SINGLE_ACCUM", a0), ("SINGLE_FILTERED", f0)]:
        gx = np.abs(img[:, 1:] - img[:, :-1])
        gy = np.abs(img[1:, :] - img[:-1, :])
        m_x = flt_ok[:, 1:] & flt_ok[:, :-1] & (np.abs(depth[:, 1:] - depth[:, :-1]) < 0.3)
        m_y = flt_ok[1:, :] & flt_ok[:-1, :] & (np.abs(depth[1:, :] - depth[:-1, :]) < 0.3)
        # Group gradients by x % 8 and y % 4 (workgroup 8x4 boundaries!)
        by_x8 = [float(gx[:, k::8][m_x[:, k::8]].mean()) if m_x[:, k::8].any() else 0.0 for k in range(8)]
        by_y4 = [float(gy[k::4, :][m_y[k::4, :]].mean()) if m_y[k::4, :].any() else 0.0 for k in range(4)]
        print(f"  {label:15s} |grad_x| by x%8: " + " ".join(f"{k}:{v:.5f}" for k, v in enumerate(by_x8)))
        print(f"  {label:15s} |grad_y| by y%4: " + " ".join(f"{k}:{v:.5f}" for k, v in enumerate(by_y4)))

    # Print top 10 worst fluctuating pixels in mid/far (12-60m)
    m_mid = flt_ok & (depth >= 12.0) & (depth < 60.0) & (f_mean > 0.05)
    if m_mid.any():
        score = np.where(m_mid, f_rng / np.maximum(f_mean, 1e-4), -1.0)
        flat_idx = np.argpartition(score.ravel(), -10)[-10:]
        flat_idx = flat_idx[np.argsort(-score.ravel()[flat_idx])]
        print("  Top 10 worst fluctuating pixels (12-60m):")
        for fi in flat_idx:
            y, x = divmod(int(fi), gd.shape[1])
            print(
                f"    ({x:3d},{y:3d}) d={depth[y,x]:5.1f}m age={age[y,x]:4.1f} var={var[y,x]:.4f} "
                f"flt_se={flt[-1,y,x,3]:.4f} acc_lum={[round(float(v),3) for v in a_lum[:,y,x]]} "
                f"flt_lum={[round(float(v),3) for v in f_lum[:,y,x]]}"
            )


def cmd_inspect_spikes(vf, _args):
    """Dump bufferObject.0 (ReSTIR GI SSBO) + rtgi_raw/accum/stats/guide on spiking pixels."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_rtgi_bench import dump_raw

    vf.tool("control_ticks", action="freeze")
    try:
        # Take 6 snapshots of accum + raw + stats + SSBO 0
        acc_list, raw_list, age_list = [], [], []
        for i in range(6):
            a, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
            r, _ = dump_raw(vf, "rtgi_raw_img", np.float16)
            s, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
            acc_list.append(a)
            raw_list.append(r.astype(np.float32))
            age_list.append(s[..., 2])
            if i < 5:
                time.sleep(0.05)
        gd, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
        ssbo_res = vf.tool("dump_ssbo", index=0)
    finally:
        vf.tool("control_ticks", action="resume")

    acc = np.stack(acc_list, axis=0)
    raw = np.stack(raw_list, axis=0)
    ages = np.stack(age_list, axis=0)
    a_lum = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
    r_lum = 0.2126 * raw[..., 0] + 0.7152 * raw[..., 1] + 0.0722 * raw[..., 2]

    h, w = gd.shape[:2]
    depth = gd[..., 1].view(np.float32)
    covered = (gd[..., 3] & (1 << 13)) != 0
    # Parse bufferObject.0: 2 banks x (H*W) x 8 uint32 (32 bytes per RestirGiSlot)
    ssbo_bytes = pathlib.Path(ssbo_res["path"]).read_bytes()
    slots = np.frombuffer(ssbo_bytes, dtype=np.uint32)
    stride = h * w
    bank0 = slots[: stride * 8].reshape(h, w, 8)
    bank1 = slots[stride * 8 : stride * 16].reshape(h, w, 8)

    def decode_slot(s):
        pos = s[:3].view(np.float32)
        rad_rg = np.frombuffer(s[3:4].tobytes(), dtype=np.float16).astype(np.float32)
        rad_b = np.frombuffer(np.array([s[4] & 0xFFFF], dtype=np.uint16).tobytes(), dtype=np.float16).astype(np.float32)[0]
        cnt = int((s[4] >> 16) & 63)
        kind = int((s[4] >> 28) & 3)
        W = float(s[5:6].view(np.float32)[0])
        pdf = float(s[6:7].view(np.float32)[0])
        return kind, cnt, W, pdf, (float(rad_rg[0]), float(rad_rg[1]), float(rad_b)), tuple(round(float(v), 2) for v in pos)

    # Check overall SSBO stats (W distribution, count distribution, kind distribution)
    for bname, bk in [("bank0(hist)", bank0), ("bank1(temp)", bank1)]:
        m = covered
        cnts = (bk[..., 4] >> 16) & 63
        kinds = (bk[..., 4] >> 28) & 3
        Ws = bk[..., 5].view(np.float32)
        pdfs = bk[..., 6].view(np.float32)
        valid_w = m & (kinds > 0) & np.isfinite(Ws) & (Ws > 0)
        print(
            f"SSBO0 {bname}: valid={int(valid_w.sum())}/{int(m.sum())} "
            f"kind1(surf)={int((m & (kinds==1)).sum())} kind2(env)={int((m & (kinds==2)).sum())} "
            f"cnt p50={np.percentile(cnts[m],50):.0f} max={cnts[m].max()} | "
            f"W p50={np.percentile(Ws[valid_w],50):.3f} p95={np.percentile(Ws[valid_w],95):.3f} "
            f"p99={np.percentile(Ws[valid_w],99):.3f} max={Ws[valid_w].max():.2f} | "
            f"W*pdf p99={np.percentile((Ws*pdfs)[valid_w],99):.3f} max={(Ws*pdfs)[valid_w].max():.2f}"
        )

    # Also break down ALL extreme W*pdf > 2.0 slots in bank0 (where do the 4.0..16.8 spikes come from?!)
    bk = bank0
    kinds = (bk[..., 4] >> 28) & 3
    Ws = bk[..., 5].view(np.float32)
    pdfs = bk[..., 6].view(np.float32)
    wp = Ws * pdfs
    extreme = covered & (kinds > 0) & np.isfinite(wp) & (wp > 2.0)
    ex_k1 = extreme & (kinds == 1)
    ex_k2 = extreme & (kinds == 2)
    print(f"EXTREME W*pdf > 2.0 in bank0: total={int(extreme.sum())} kind1(surf)={int(ex_k1.sum())} kind2(env/sky)={int(ex_k2.sum())}")
    if extreme.any():
        ys, xs = np.where(extreme)
        order = np.argsort(-wp[ys, xs])[:10]
        for idx in order:
            y, x = int(ys[idx]), int(xs[idx])
            k0, c0, w0, p0, rad0, pos0 = decode_slot(bk[y, x])
            print(f"  EX ({x:3d},{y:3d}) d={depth[y,x]:5.1f}m k={k0} c={c0} W={w0:7.2f} pdf={p0:.4f} W*pdf={w0*p0:6.2f} rad={[round(v,2) for v in rad0]} pos={pos0}")

    # Print top 8 interior spiking pixels (non-sky in all frames: min(acc) > 0.05) in 12-60m!
    a_min = a_lum.min(axis=0)
    a_rng = a_lum.max(axis=0) - a_min
    a_mean = a_lum.mean(axis=0)
    m_mid = covered & (depth >= 12.0) & (depth < 60.0) & (a_min > 0.05)
    score = np.where(m_mid, a_rng / np.maximum(a_mean, 1e-4), -1.0)
    flat_idx = np.argpartition(score.ravel(), -8)[-8:]
    flat_idx = flat_idx[np.argsort(-score.ravel()[flat_idx])]
    print("Top 8 INTERIOR spiking pixels (12-60m, min>0.05) with raw/accum/age & SSBO0:")
    for fi in flat_idx:
        y, x = divmod(int(fi), w)
        k0, c0, w0, p0, rad0, pos0 = decode_slot(bank0[y, x])
        k1, c1, w1, p1, rad1, pos1 = decode_slot(bank1[y, x])
        # Also print 3x3 neighbor W and rad in bank0 to check spatial cloning!
        nb_pos = [decode_slot(bank0[y + dy, x + dx])[5] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if 0 <= y + dy < h and 0 <= x + dx < w]
        same_pos = sum(1 for p in nb_pos if p == pos0)
        print(
            f"  ({x:3d},{y:3d}) d={depth[y,x]:5.1f}m ages={[round(float(v),1) for v in ages[:,y,x]]} same_3x3={same_pos}/9\n"
            f"    acc={[round(float(v),3) for v in a_lum[:,y,x]]} raw={[round(float(v),3) for v in r_lum[:,y,x]]}\n"
            f"    b0: k={k0} c={c0} W={w0:.2f} pdf={p0:.3f} rad={[round(v,2) for v in rad0]} pos={pos0}\n"
            f"    b1: k={k1} c={c1} W={w1:.2f} pdf={p1:.3f} rad={[round(v,2) for v in rad1]} pos={pos1}"
        )


def _decode_oct_normal(packed_u32):
    """Decode photon's decode_unit_vector(vec2(z&65535, z>>16)/65535.0)."""
    u = (packed_u32 & 0xFFFF).astype(np.float32) / 65535.0
    v = ((packed_u32 >> 16) & 0xFFFF).astype(np.float32) / 65535.0
    x = u * 2.0 - 1.0
    y = v * 2.0 - 1.0
    z = 1.0 - np.abs(x) - np.abs(y)
    t = np.maximum(-z, 0.0)
    x = np.where(z < 0.0, x + np.where(x >= 0.0, -t, t), x)
    y = np.where(z < 0.0, y + np.where(y >= 0.0, -t, t), y)
    n = np.stack([x, y, z], axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    return n


def cmd_oblique_diag(vf, args):
    """Deep breakdown by grazing angle & distance + horizon-band inspection."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_rtgi_bench import dump_raw

    rs = vf.tool("get_render_settings")
    fov_deg = float(rs.get("settings", {}).get("fov", 70.0))

    vf.tool("control_ticks", action="freeze")
    try:
        n_frames = args.frames
        flt_frames, acc_frames, raw_frames, gd_frames, st_frames = [], [], [], [], []
        for i in range(n_frames):
            f_arr, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
            a_arr, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
            r_arr, _ = dump_raw(vf, "rtgi_raw_img", np.float16)
            g_arr, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
            s_arr, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
            flt_frames.append(f_arr.astype(np.float32))
            acc_frames.append(a_arr)
            raw_frames.append(r_arr.astype(np.float32))
            gd_frames.append(g_arr)
            st_frames.append(s_arr)
            if i + 1 < n_frames:
                time.sleep(args.delay)
        gd_odd, _ = dump_raw(vf, "rtgi_guide_odd_img", np.uint32)
        ssbo_res = vf.tool("dump_ssbo", index=0)
    finally:
        vf.tool("control_ticks", action="resume")

    flt = np.stack(flt_frames, axis=0)
    acc = np.stack(acc_frames, axis=0)
    raw = np.stack(raw_frames, axis=0)
    gds = np.stack(gd_frames, axis=0)
    sts = np.stack(st_frames, axis=0)

    gd = gds[-1]
    h, w = gd.shape[:2]
    depth = gd[..., 1].view(np.float32)
    covered = (gd[..., 3] & (1 << 13)) != 0
    kind = (gd[..., 3] >> 8) & 7
    wn = _decode_oct_normal(gd[..., 2])
    wn_odd = _decode_oct_normal(gd_odd[..., 2])

    # Estimate grazing cosine = 1 / sqrt(1 + |grad_depth / footprint|^2) on coplanar neighbors
    tan_half_fov = np.tan(np.radians(fov_deg * 0.5))
    footprint = (2.0 * np.maximum(depth, 0.1) * tan_half_fov) / float(h)

    dx_same = np.zeros_like(covered)
    dx_same[:, 1:-1] = (
        covered[:, :-2] & covered[:, 2:]
        & (np.sum(wn[:, :-2] * wn[:, 2:], axis=-1) > 0.98)
    )
    dy_same = np.zeros_like(covered)
    dy_same[1:-1, :] = (
        covered[:-2, :] & covered[2:, :]
        & (np.sum(wn[:-2, :] * wn[2:, :], axis=-1) > 0.98)
    )
    ddx = np.zeros_like(depth)
    ddy = np.zeros_like(depth)
    ddx[:, 1:-1] = np.where(dx_same[:, 1:-1], 0.5 * (depth[:, 2:] - depth[:, :-2]), 0.0)
    ddy[1:-1, :] = np.where(dy_same[1:-1, :], 0.5 * (depth[2:, :] - depth[:-2, :]), 0.0)
    # Fallback one-sided differences at edges
    dx_r = np.zeros_like(covered)
    dx_r[:, :-1] = covered[:, :-1] & covered[:, 1:] & (np.sum(wn[:, :-1] * wn[:, 1:], axis=-1) > 0.98)
    dy_u = np.zeros_like(covered)
    dy_u[:-1, :] = covered[:-1, :] & covered[1:, :] & (np.sum(wn[:-1, :] * wn[1:, :], axis=-1) > 0.98)
    ddx[:, :-1] = np.where(~dx_same[:, :-1] & dx_r[:, :-1], depth[:, 1:] - depth[:, :-1], ddx[:, :-1])
    ddy[:-1, :] = np.where(~dy_same[:-1, :] & dy_u[:-1, :], depth[1:, :] - depth[:-1, :], ddy[:-1, :])
    slope_ok = dx_same | dy_same | dx_r | dy_u
    slope = np.hypot(ddx, ddy) / np.maximum(footprint, 1e-4)
    grazing = np.where(slope_ok, 1.0 / np.sqrt(1.0 + slope * slope), -1.0)

    f_lum = 0.2126 * flt[..., 0] + 0.7152 * flt[..., 1] + 0.0722 * flt[..., 2]
    a_lum = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
    r_lum = 0.2126 * raw[..., 0] + 0.7152 * raw[..., 1] + 0.0722 * raw[..., 2]

    # Check frame-to-frame guide stability (normal flip / depth jump / coverage flip!)
    g_cov_all = (gds[..., 3] & (1 << 13)) != 0
    g_depth_all = gds[..., 1].view(np.float32)
    g_norm_all = gds[..., 2]
    cov_flip = np.any(g_cov_all != g_cov_all[0:1], axis=0)
    norm_flip = np.any(g_norm_all != g_norm_all[0:1], axis=0) & np.all(g_cov_all, axis=0)
    depth_jump = (np.max(g_depth_all, axis=0) - np.min(g_depth_all, axis=0)) > 0.5
    stable_geom = np.all(g_cov_all, axis=0) & (~norm_flip) & (~depth_jump)

    print(
        f"Scene {w}x{h} fov={fov_deg:.0f} | covered={int(covered.sum())} "
        f"cov_flip={int(cov_flip.sum())} norm_flip={int(norm_flip.sum())} depth_jump={int((depth_jump & covered).sum())}"
    )
    print(
        f"  Normals: top(|ny|>0.9)={int((covered & (np.abs(wn[...,1])>0.9)).sum())} "
        f"vert(|ny|<0.3)={int((covered & (np.abs(wn[...,1])<0.3)).sum())}"
    )

    f_mean = f_lum.mean(axis=0)
    f_std = f_lum.std(axis=0)
    f_rng = f_lum.max(axis=0) - f_lum.min(axis=0)
    a_mean = a_lum.mean(axis=0)
    a_std = a_lum.std(axis=0)
    r_std = r_lum.std(axis=0)
    age_min = sts[..., 2].min(axis=0)
    age_med = np.median(sts[..., 2], axis=0)
    flt_ok = np.all(flt[..., 3] >= 0.0, axis=0) & covered

    # Parse SSBO0 bank0 for cloning stats
    ssbo_bytes = pathlib.Path(ssbo_res["path"]).read_bytes()
    slots = np.frombuffer(ssbo_bytes, dtype=np.uint32)
    bank0 = slots[: h * w * 8].reshape(h, w, 8)
    b0_kind = (bank0[..., 4] >> 28) & 3
    b0_W = bank0[..., 5].view(np.float32)
    b0_pdf = bank0[..., 6].view(np.float32)
    b0_wp = np.where((b0_kind > 0) & np.isfinite(b0_W) & np.isfinite(b0_pdf), b0_W * b0_pdf, 0.0)
    # Count exact 3x3 identical pos_or_dir clones (w0.xyz equal)
    clone3 = np.zeros((h, w), dtype=np.int32)
    pos_hash = bank0[..., 0] ^ (bank0[..., 1] * np.uint32(2654435761)) ^ (bank0[..., 2] * np.uint32(2246822519))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            ys0, ys1 = max(0, -dy), min(h, h - dy)
            xs0, xs1 = max(0, -dx), min(w, w - dx)
            clone3[ys0:ys1, xs0:xs1] += (
                (pos_hash[ys0:ys1, xs0:xs1] == pos_hash[ys0 + dy : ys1 + dy, xs0 + dx : xs1 + dx])
                & (b0_kind[ys0:ys1, xs0:xs1] > 0)
            )

    print("\n=== STABILITY BY DISTANCE x GRAZING (stable_geom interior pixels, f_mean > 0.02) ===")
    for d_lbl, d_lo, d_hi in [("near 1-15m", 1.0, 15.0), ("mid 15-35m", 15.0, 35.0), ("far 35-80m", 35.0, 80.0)]:
        for g_lbl, g_lo, g_hi in [
            ("direct >0.45", 0.45, 1.01),
            ("mid 0.20-0.45", 0.20, 0.45),
            ("obliq 0.08-0.20", 0.08, 0.20),
            ("graz <0.08", 0.0, 0.08),
        ]:
            m = (
                flt_ok & stable_geom & (f_mean > 0.02)
                & (depth >= d_lo) & (depth < d_hi)
                & (grazing >= g_lo) & (grazing < g_hi)
            )
            n_px = int(m.sum())
            if n_px < 30:
                continue
            f_rel = f_std[m] / np.maximum(f_mean[m], 1e-4)
            a_rel = a_std[m] / np.maximum(a_mean[m], 1e-4)
            r_rel = r_std[m] / np.maximum(a_mean[m], 1e-4)
            f_rr = f_rng[m] / np.maximum(f_mean[m], 1e-4)
            print(
                f"  {d_lbl:10s} | {g_lbl:15s} (px={n_px:6d}): "
                f"raw_rstd={np.percentile(r_rel,50)*100:5.1f}% "
                f"acc_rstd p50={np.percentile(a_rel,50)*100:4.2f}% p95={np.percentile(a_rel,95)*100:5.2f}% | "
                f"flt_rstd p50={np.percentile(f_rel,50)*100:4.2f}% p95={np.percentile(f_rel,95)*100:5.2f}% "
                f"rr_p95={np.percentile(f_rr,95)*100:5.1f}% | "
                f"age_min<10={100*(age_min[m]<10).mean():4.1f}% clone3={clone3[m].mean():.2f} wp>1.5={100*(b0_wp[m]>1.5).mean():4.2f}%"
            )

    # Also check UNSTABLE geometry pixels (norm_flip / depth_jump / cov_flip) vs stable!
    print("\n=== GEOMETRY-FLIPPING PIXELS (TAA jitter switching faces/sky) ===")
    for lbl, m in [
        ("cov_flip (sky/terr edge)", cov_flip),
        ("norm_flip (face edge)", norm_flip),
        ("depth_jump (>0.5m)", depth_jump & covered & (~norm_flip)),
        ("stable_geom interior", stable_geom & flt_ok),
    ]:
        n_px = int(m.sum())
        if n_px == 0:
            continue
        f_rel = f_std[m] / np.maximum(f_mean[m], 1e-3)
        f_rr = f_rng[m] / np.maximum(f_mean[m], 1e-3)
        ys, xs = np.where(m)
        print(
            f"  {lbl:26s}: px={n_px:6d} y_range=[{ys.min():3d}..{ys.max():3d}] "
            f"flt_rstd p50={np.percentile(f_rel,50)*100:5.2f}% p95={np.percentile(f_rel,95)*100:6.2f}% "
            f"rr_p95={np.percentile(f_rr,95)*100:6.1f}% age_min<10={100*(age_min[m]<10).mean():4.1f}%"
        )

    # Inspect worst STABLE-GEOMETRY fluctuating pixels at oblique angles (15-60m, grazing < 0.25)
    m_ob = flt_ok & stable_geom & (depth >= 15.0) & (depth < 60.0) & (grazing >= 0.0) & (grazing < 0.25) & (f_mean > 0.03)
    if m_ob.any():
        score = np.where(m_ob, f_rng / np.maximum(f_mean, 1e-4), -1.0)
        flat_idx = np.argpartition(score.ravel(), -8)[-8:]
        flat_idx = flat_idx[np.argsort(-score.ravel()[flat_idx])]
        print("\n=== TOP 8 WORST STABLE-GEOM OBLIQUE PIXELS (15-60m, grazing<0.25) ===")
        for fi in flat_idx:
            y, x = divmod(int(fi), w)
            print(
                f"  ({x:3d},{y:3d}) d={depth[y,x]:5.1f}m grz={grazing[y,x]:.3f} n=({wn[y,x,0]:+.2f},{wn[y,x,1]:+.2f},{wn[y,x,2]:+.2f}) "
                f"clone3={clone3[y,x]}/8 wp={b0_wp[y,x]:.2f} ages={[round(float(v),1) for v in sts[:,y,x,2]]}\n"
                f"    raw={[round(float(v),3) for v in r_lum[:,y,x]]}\n"
                f"    acc={[round(float(v),3) for v in a_lum[:,y,x]]}\n"
                f"    flt={[round(float(v),3) for v in f_lum[:,y,x]]}"
            )

    # Inspect the worst norm_flip/cov_flip pixels to verify Bug B!
    m_flip = (norm_flip | cov_flip) & (f_mean > 0.02)
    if m_flip.any():
        score = np.where(m_flip, f_rng / np.maximum(f_mean, 1e-4), -1.0)
        flat_idx = np.argpartition(score.ravel(), -6)[-6:]
        flat_idx = flat_idx[np.argsort(-score.ravel()[flat_idx])]
        print("\n=== TOP 6 WORST JITTER-FLIP PIXELS (horizon/edge check) ===")
        for fi in flat_idx:
            y, x = divmod(int(fi), w)
            ns_y = [round(float(_decode_oct_normal(gds[t, y, x, 2])[1]), 2) for t in range(n_frames)]
            cov_t = [int((gds[t, y, x, 3] & (1 << 13)) != 0) for t in range(n_frames)]
            ds_t = [round(float(g_depth_all[t, y, x]), 1) for t in range(n_frames)]
            print(
                f"  ({x:3d},{y:3d}) cov={cov_t} ny={ns_y} d={ds_t}\n"
                f"    acc={[round(float(v),3) for v in a_lum[:,y,x]]} flt={[round(float(v),3) for v in f_lum[:,y,x]]}"
            )


def cmd_blob_trace(vf, args):
    """Capture a live blob surge in acc + SSBO0 simultaneously to pinpoint exact reservoir cause."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_rtgi_bench import dump_raw

    vf.tool("control_ticks", action="freeze")
    time.sleep(0.15)
    try:
        acc_list, flt_list, st_list, b0_list, b1_list = [], [], [], [], []
        gd0, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
        h, w = gd0.shape[:2]
        stride = h * w
        for i in range(args.frames):
            a, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
            f, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
            s, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
            sb = vf.tool("dump_ssbo", index=0)
            slots = np.frombuffer(pathlib.Path(sb["path"]).read_bytes(), dtype=np.uint32)
            acc_list.append(a)
            flt_list.append(f.astype(np.float32))
            st_list.append(s)
            b0_list.append(slots[: stride * 8].reshape(h, w, 8).copy())
            b1_list.append(slots[stride * 8 : stride * 16].reshape(h, w, 8).copy())
            if i + 1 < args.frames:
                time.sleep(args.delay)
        gd1, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
    finally:
        vf.tool("control_ticks", action="resume")

    acc = np.stack(acc_list, axis=0)
    flt = np.stack(flt_list, axis=0)
    st = np.stack(st_list, axis=0)
    b0 = np.stack(b0_list, axis=0)
    b1 = np.stack(b1_list, axis=0)

    a_lum = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
    f_lum = 0.2126 * flt[..., 0] + 0.7152 * flt[..., 1] + 0.0722 * flt[..., 2]
    depth = gd1[..., 1].view(np.float32)
    covered = ((gd0[..., 3] & (1 << 13)) != 0) & ((gd1[..., 3] & (1 << 13)) != 0)
    same_geom = covered & (gd0[..., 2] == gd1[..., 2]) & (np.abs(gd0[..., 1].view(np.float32) - depth) < 0.2)
    wn = _decode_oct_normal(gd1[..., 2])

    # Decode W*pdf across all frames in bank0
    b0_k = (b0[..., 4] >> 28) & 3
    b0_W = b0[..., 5].view(np.float32)
    b0_pdf = b0[..., 6].view(np.float32)
    b0_wp = np.where((b0_k > 0) & np.isfinite(b0_W) & np.isfinite(b0_pdf), b0_W * b0_pdf, 0.0)

    def dec(slot):
        pos = slot[:3].view(np.float32)
        rg = np.frombuffer(slot[3:4].tobytes(), dtype=np.float16).astype(np.float32)
        rb = np.frombuffer(np.array([slot[4] & 0xFFFF], dtype=np.uint16).tobytes(), dtype=np.float16).astype(np.float32)[0]
        cnt = int((slot[4] >> 16) & 63)
        tq = int((slot[4] >> 22) & 63)
        k = int((slot[4] >> 28) & 3)
        W = float(slot[5:6].view(np.float32)[0])
        pdf = float(slot[6:7].view(np.float32)[0])
        nf = int((slot[7] >> 28) & 7)
        rad = (float(rg[0]), float(rg[1]), float(rb))
        lum = 0.2126 * rad[0] + 0.7152 * rad[1] + 0.0722 * rad[2]
        cos_x = (pdf * np.pi / lum) if lum > 1e-5 else 0.0
        return k, cnt, tq, nf, W, pdf, W * pdf, lum, cos_x, tuple(round(float(v), 2) for v in pos)

    # Find top 8 interior stable pixels (10-65m) with largest acc_range!
    a_rng = a_lum.max(axis=0) - a_lum.min(axis=0)
    a_med = np.median(a_lum, axis=0)
    m = same_geom & (depth >= 10.0) & (depth < 65.0) & (a_med > 0.05)
    score = np.where(m, a_rng, -1.0)
    flat_idx = np.argpartition(score.ravel(), -8)[-8:]
    flat_idx = flat_idx[np.argsort(-score.ravel()[flat_idx])]

    print(f"Captured {args.frames} frames ({w}x{h}), stable_10_65m={int(m.sum())}")
    print(f"Overall acc_rng (10-65m): p50={np.percentile(a_rng[m],50):.4f} p95={np.percentile(a_rng[m],95):.4f} p99={np.percentile(a_rng[m],99):.4f} max={a_rng[m].max():.4f}")
    print(f"Overall b0 W*pdf > 1.5 across frames: mean_px={int((b0_wp[:, m] > 1.5).sum(axis=1).mean())}, max_wp={b0_wp[:, m].max():.2f}")

    for fi in flat_idx:
        y, x = divmod(int(fi), w)
        print(
            f"\nPIXEL ({x:3d},{y:3d}) d={depth[y,x]:5.1f}m n=({wn[y,x,0]:+.2f},{wn[y,x,1]:+.2f},{wn[y,x,2]:+.2f}) "
            f"a_rng={a_rng[y,x]:.3f} f_rng={f_lum[:,y,x].max()-f_lum[:,y,x].min():.3f}"
        )
        for t in range(args.frames):
            k0, c0, tq0, nf0, W0, p0, wp0, lum0, cx0, pos0 = dec(b0[t, y, x])
            # Count identical pos in 11x11 window around (x,y) on frame t
            y0, y1 = max(0, y - 5), min(h, y + 6)
            x0, x1 = max(0, x - 5), min(w, x + 6)
            patch = b0[t, y0:y1, x0:x1]
            same_11 = int(np.sum((patch[..., 0] == b0[t, y, x, 0]) & (patch[..., 1] == b0[t, y, x, 1]) & (patch[..., 2] == b0[t, y, x, 2])))
            print(
                f"  t={t:2d}: acc={a_lum[t,y,x]:.3f} flt={f_lum[t,y,x]:.3f} age={st[t,y,x,2]:4.1f} var={st[t,y,x,0]:.4f} fast={st[t,y,x,3]:.3f} | "
                f"b0: k={k0} c={c0} W={W0:6.2f} pdf={p0:.4f} W*p={wp0:5.2f} lum={lum0:.2f} cos={cx0:.3f} nf={nf0} cl11={same_11:3d}/121 pos={pos0}"
            )


def cmd_horizon_diag(vf, _args):
    """Inspect sky-silhouette full-res upsample misses, shadow dots, and even/odd bank parity."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_rtgi_bench import dump_raw

    vf.tool("control_ticks", action="freeze")
    time.sleep(0.15)
    try:
        # Dump full-res depth + colortex0 + half-res guides, accum, history, filtered
        d1_res = vf.tool("dump_texture", name="depthtex1", format="raw")
        d1_w, d1_h = int(d1_res["width"]), int(d1_res["height"])
        d1_bytes = pathlib.Path(d1_res["path"]).read_bytes()
        if len(d1_bytes) == d1_w * d1_h * 4:
            depth_full = np.frombuffer(d1_bytes, dtype=np.float32).reshape(d1_h, d1_w)
        else:
            depth_full = None
            print(f"depthtex1 format size={len(d1_bytes)} vs {d1_w}x{d1_h}x4 ({d1_res.get('format')})")
        c0_res = vf.tool("dump_texture", name="colortex0", format="raw")
        c0_w, c0_h = int(c0_res["width"]), int(c0_res["height"])
        c0_bytes = pathlib.Path(c0_res["path"]).read_bytes()
        c0_fmt = str(c0_res.get("format", ""))
        if len(c0_bytes) == c0_w * c0_h * 8:
            c0 = np.frombuffer(c0_bytes, dtype=np.float16).reshape(c0_h, c0_w, 4).astype(np.float32)
        elif "11" in c0_fmt or "B10G11R11" in c0_fmt.upper() or len(c0_bytes) == c0_w * c0_h * 4:
            if "UNORM" in c0_fmt.upper() or "RGBA8" in c0_fmt.upper():
                c0 = np.frombuffer(c0_bytes, dtype=np.uint8).reshape(c0_h, c0_w, 4).astype(np.float32) / 255.0
            else:
                # Decode R11F_G11F_B10F packed uint32
                u = np.frombuffer(c0_bytes, dtype=np.uint32).reshape(c0_h, c0_w)
                def _uf(bits, mbits):
                    e = (bits >> mbits) & 31
                    m = bits & ((1 << mbits) - 1)
                    return np.where(e == 0, (m / float(1 << mbits)) * (2.0 ** -14), (1.0 + m / float(1 << mbits)) * (2.0 ** (e.astype(np.float32) - 15.0)))
                r = _uf(u & 0x7FF, 6)
                g = _uf((u >> 11) & 0x7FF, 6)
                b = _uf((u >> 22) & 0x3FF, 5)
                c0 = np.stack([r, g, b, np.ones_like(r)], axis=-1)
        else:
            c0 = np.zeros((c0_h, c0_w, 4), dtype=np.float32)
        print(f"colortex0: {c0_w}x{c0_h} fmt={c0_fmt} bytes={len(c0_bytes)}")
        gd_e, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
        gd_o, _ = dump_raw(vf, "rtgi_guide_odd_img", np.uint32)
        acc, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
        hist, _ = dump_raw(vf, "rtgi_history_img", np.float32)
        flt, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
        flt = flt.astype(np.float32)
        st_e, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
        st_o, _ = dump_raw(vf, "rtgi_stats_odd_img", np.float32)
    finally:
        vf.tool("control_ticks", action="resume")

    gh, gw = gd_e.shape[:2]
    cov_e = (gd_e[..., 3] & (1 << 13)) != 0
    cov_o = (gd_o[..., 3] & (1 << 13)) != 0
    a_lum = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
    h_lum = 0.2126 * hist[..., 0] + 0.7152 * hist[..., 1] + 0.0722 * hist[..., 2]
    f_lum = 0.2126 * flt[..., 0] + 0.7152 * flt[..., 1] + 0.0722 * flt[..., 2]
    c0_lum = 0.2126 * c0[..., 0] + 0.7152 * c0[..., 1] + 0.0722 * c0[..., 2]

    # 1. Even vs Odd bank consistency on same-geometry pixels
    same_eo = cov_e & cov_o & (gd_e[..., 2] == gd_o[..., 2]) & (
        np.abs(gd_e[..., 1].view(np.float32) - gd_o[..., 1].view(np.float32)) < 0.25
    ) & (a_lum > 0.02)
    diff_eo = np.abs(a_lum - h_lum) / np.maximum(0.5 * (a_lum + h_lum), 1e-4)
    print(
        f"Even/Odd bank parity (same_geom px={int(same_eo.sum())}): "
        f"rel_diff p50={np.percentile(diff_eo[same_eo],50)*100:.2f}% "
        f"p95={np.percentile(diff_eo[same_eo],95)*100:.2f}% "
        f"p99={np.percentile(diff_eo[same_eo],99)*100:.2f}% "
        f">25%={int((diff_eo[same_eo]>0.25).sum())}"
    )

    # 2. Sky-border analysis in half-res GI grid (terrain cells adjacent to sky cells!)
    sky_e = (gd_e[..., 3] & (1 << 13)) == 0
    adj_sky = np.zeros_like(cov_e)
    adj_sky[1:, :] |= sky_e[:-1, :]
    adj_sky[:-1, :] |= sky_e[1:, :]
    border_gi = cov_e & adj_sky
    print(f"Half-res GI terrain cells vertically adjacent to sky: {int(border_gi.sum())}")
    if border_gi.any():
        # Check filtered validity and age on sky-border GI cells
        flt_bad = border_gi & (flt[..., 3] < 0.0)
        low_age = border_gi & (st_e[..., 2] < 10.0)
        print(
            f"  GI sky-border: flt_invalid={int(flt_bad.sum())} low_age(<10)={int(low_age.sum())} "
            f"f_lum p50={np.percentile(f_lum[border_gi],50):.3f} p95={np.percentile(f_lum[border_gi],95):.3f}"
        )

    # 3. Full-res sky-border analysis (exact check for 2x2 anchor miss -> fallback!)
    if depth_full is not None:
        fh, fw = depth_full.shape
        # Vulkan Iris uses reverse-Z (sky == 0.0) while OpenGL uses forward-Z (sky == 1.0).
        is_sky = (depth_full <= 1e-7) if float(depth_full.max()) < 0.5 else (depth_full >= 0.999999)
        is_terr = ~is_sky
        terr_near_sky = np.zeros_like(is_terr)
        terr_near_sky[1:, :] |= is_terr[1:, :] & is_sky[:-1, :]
        terr_near_sky[:-1, :] |= is_terr[:-1, :] & is_sky[1:, :]
        ys, xs = np.where(terr_near_sky)
        # Map each full-res pixel to its rtgi_cell = ((pixel + 1) * gi_active - 1) // full_active
        gx = ((xs + 1) * gw - 1) // fw
        gy = ((ys + 1) * gh - 1) // fh
        own_cell_sky = ~cov_e[gy, gx]
        # Check if 3x3 GI neighborhood has ANY covered cell
        has_any_3x3 = np.zeros(len(xs), dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny = np.clip(gy + dy, 0, gh - 1)
                nx = np.clip(gx + dx, 0, gw - 1)
                has_any_3x3 |= cov_e[ny, nx]
        print(
            f"Full-res terrain pixels touching sky: {len(xs)} | "
            f"own GI cell is SKY: {int(own_cell_sky.sum())} ({100*own_cell_sky.mean():.1f}%) | "
            f"no covered GI in 3x3: {int((~has_any_3x3).sum())}"
        )
        # Check colortex0 bright spikes on terrain pixels touching sky vs 2px inside terrain!
        if len(xs) > 0:
            c0_border = c0_lum[ys, xs]
            # Compare to pixel 2 rows inward (toward terrain)
            y_in = np.where((ys > 2) & is_terr[np.clip(ys - 2, 0, fh - 1), xs], ys - 2, np.clip(ys + 2, 0, fh - 1))
            c0_in = c0_lum[y_in, xs]
            ratio = c0_border / np.maximum(c0_in, 0.01)
            bright_dots = (c0_border > c0_in * 2.0 + 0.05) & (c0_in < 0.25)
            print(
                f"  Full-res shadowed border bright dots (c0_border > 2*c0_in + 0.05, c0_in<0.25): "
                f"{int(bright_dots.sum())} / {int((c0_in < 0.25).sum())} "
                f"(of which own_cell_sky={int((bright_dots & own_cell_sky).sum())})"
            )
            if bright_dots.any():
                wn_e = _decode_oct_normal(gd_e[..., 2])
                idx = np.where(bright_dots)[0]
                order = idx[np.argsort(-ratio[idx])[:10]]
                for k in order:
                    y_sky = min(fh - 1, ys[k] + 1) if is_sky[min(fh - 1, ys[k] + 1), xs[k]] else max(0, ys[k] - 1)
                    ny_g = wn_e[gy[k], gx[k], 1]
                    ny_in = wn_e[max(0, gy[k] - 1), gx[k], 1]
                    print(
                        f"    dot full=({xs[k]:4d},{ys[k]:4d}) gi=({gx[k]:3d},{gy[k]:3d}) own_sky={int(own_cell_sky[k])} "
                        f"c0_b={c0_border[k]:.3f} c0_in={c0_in[k]:.3f} c0_sky={c0_lum[y_sky,xs[k]]:.3f} "
                        f"gi_flt={f_lum[gy[k],gx[k]]:.3f} gi_in={f_lum[max(0,gy[k]-1),gx[k]]:.3f} "
                        f"age={st_e[gy[k],gx[k],2]:4.1f} ny=({ny_g:.2f},{ny_in:.2f})"
                    )


def cmd_corner_diag(vf, args):
    """Inspect VISIBLE filtered blobs (sorted by f_rng), spatial blob size, and all W*pdf>1.5 corners."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_rtgi_bench import dump_raw

    vf.tool("control_ticks", action="freeze")
    time.sleep(0.15)
    try:
        acc_list, flt_list, st_list, b0_list = [], [], [], []
        gd0, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
        h, w = gd0.shape[:2]
        stride = h * w
        for i in range(args.frames):
            a, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
            f, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
            s, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
            sb = vf.tool("dump_ssbo", index=0)
            slots = np.frombuffer(pathlib.Path(sb["path"]).read_bytes(), dtype=np.uint32)
            acc_list.append(a)
            flt_list.append(f.astype(np.float32))
            st_list.append(s)
            b0_list.append(slots[: stride * 8].reshape(h, w, 8).copy())
            if i + 1 < args.frames:
                time.sleep(args.delay)
        gd1, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
    finally:
        vf.tool("control_ticks", action="resume")

    acc = np.stack(acc_list, axis=0)
    flt = np.stack(flt_list, axis=0)
    st = np.stack(st_list, axis=0)
    b0 = np.stack(b0_list, axis=0)

    a_lum = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
    f_lum = 0.2126 * flt[..., 0] + 0.7152 * flt[..., 1] + 0.0722 * flt[..., 2]
    depth = gd1[..., 1].view(np.float32)
    covered = ((gd0[..., 3] & (1 << 13)) != 0) & ((gd1[..., 3] & (1 << 13)) != 0)
    same_geom = covered & (gd0[..., 2] == gd1[..., 2]) & (np.abs(gd0[..., 1].view(np.float32) - depth) < 0.2)
    wn = _decode_oct_normal(gd1[..., 2])
    flt_ok = np.all(flt[..., 3] >= 0.0, axis=0) & same_geom

    # 1. Analyze ALL W*pdf > 1.5 pixels on last frame
    last = b0[-1]
    k_arr = (last[..., 4] >> 28) & 3
    W_arr = last[..., 5].view(np.float32)
    p_arr = last[..., 6].view(np.float32)
    nf_arr = (last[..., 7] >> 28) & 7
    wp_arr = np.where((k_arr > 0) & np.isfinite(W_arr) & np.isfinite(p_arr), W_arr * p_arr, 0.0)
    ex = covered & (wp_arr > 1.5)
    # Check how many k=1 extreme pixels have perpendicular hit normal (90-deg corner!)
    nf_vecs = np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1],[0,0,0],[0,0,0]], dtype=np.float32)
    hit_n = nf_vecs[nf_arr]
    perp_corner = ex & (k_arr == 1) & (np.abs(np.sum(wn * hit_n, axis=-1)) < 0.2)
    print(
        f"SSBO0 W*pdf > 1.5: total={int(ex.sum())} k1={int((ex & (k_arr==1)).sum())} "
        f"(90deg_corner={int(perp_corner.sum())}) k2={int((ex & (k_arr==2)).sum())}"
    )

    # 2. Visible blob spatial autocorrelation (deviation from per-pixel temporal mean!)
    m_int = flt_ok & (depth >= 8.0) & (depth < 55.0) & (f_lum.mean(axis=0) > 0.03)
    dev_f = (f_lum - f_lum.mean(axis=0, keepdims=True)) * m_int[None, :, :]
    dev_a = (a_lum - a_lum.mean(axis=0, keepdims=True)) * m_int[None, :, :]
    for lbl, dv in [("DEV_ACCUM(visible)", dev_a), ("DEV_FILTERED(visible)", dev_f)]:
        v = float(np.mean(dv * dv))
        cs = []
        for lag in (1, 2, 4, 6, 8, 12, 16):
            cx = float(np.mean(dv[:, :, :-lag] * dv[:, :, lag:]) / max(v, 1e-12))
            cy = float(np.mean(dv[:, :-lag, :] * dv[:, lag:, :]) / max(v, 1e-12))
            cs.append(f"{lag}:({cx:+.2f},{cy:+.2f})")
        # Temporal autocorr of visible deviation at dt=1,2,3,4
        ts = []
        for dt in (1, 2, 3, 4):
            if dt < args.frames:
                ct = float(np.mean(dv[:-dt] * dv[dt:]) / max(v, 1e-12))
                ts.append(f"dt{dt}={ct:+.2f}")
        print(f"  {lbl:22s} std={np.sqrt(v):.4f} | spatial: {' '.join(cs)}")
        print(f"  {'':22s} temporal autocorr: {' '.join(ts)}")

    # 3. Top 8 WORST VISIBLE (f_rng!) interior pixels in 8-50m (what user actually sees!)
    f_rng = f_lum.max(axis=0) - f_lum.min(axis=0)
    f_med = np.median(f_lum, axis=0)
    f_rr = f_rng / np.maximum(f_med, 1e-4)
    print(
        f"\nVisible f_rng (8-50m, px={int(m_int.sum())}): "
        f"p50={np.percentile(f_rng[m_int],50):.4f} p95={np.percentile(f_rng[m_int],95):.4f} "
        f"p99={np.percentile(f_rng[m_int],99):.4f} max={f_rng[m_int].max():.4f} | "
        f"f_rr p95={np.percentile(f_rr[m_int],95)*100:.1f}% p99={np.percentile(f_rr[m_int],99)*100:.1f}%"
    )
    score = np.where(m_int, f_rng, -1.0)
    flat_idx = np.argpartition(score.ravel(), -8)[-8:]
    flat_idx = flat_idx[np.argsort(-score.ravel()[flat_idx])]

    def dec(slot):
        pos = slot[:3].view(np.float32)
        rg = np.frombuffer(slot[3:4].tobytes(), dtype=np.float16).astype(np.float32)
        rb = np.frombuffer(np.array([slot[4] & 0xFFFF], dtype=np.uint16).tobytes(), dtype=np.float16).astype(np.float32)[0]
        cnt = int((slot[4] >> 16) & 63)
        k = int((slot[4] >> 28) & 3)
        W = float(slot[5:6].view(np.float32)[0])
        pdf = float(slot[6:7].view(np.float32)[0])
        nf = int((slot[7] >> 28) & 7)
        lum = 0.2126 * float(rg[0]) + 0.7152 * float(rg[1]) + 0.0722 * float(rb)
        cos_x = (pdf * np.pi / lum) if lum > 1e-5 else 0.0
        return k, cnt, nf, W, pdf, W * pdf, lum, cos_x, tuple(round(float(v), 2) for v in pos)

    print("=== TOP 8 WORST VISIBLE FILTERED BLOBS (sorted by f_rng, 8-50m) ===")
    for fi in flat_idx:
        y, x = divmod(int(fi), w)
        # Also check 3x3 neighbor f_mean to see if it's a localized blob vs patch-wide drift
        y0, y1 = max(0, y - 4), min(h, y + 5)
        x0, x1 = max(0, x - 4), min(w, x + 5)
        patch_f = f_lum[:, y0:y1, x0:x1].mean(axis=(1, 2))
        print(
            f"\nBLOB ({x:3d},{y:3d}) d={depth[y,x]:5.1f}m n=({wn[y,x,0]:+.2f},{wn[y,x,1]:+.2f},{wn[y,x,2]:+.2f}) "
            f"f_rng={f_rng[y,x]:.3f} (rr={f_rr[y,x]*100:.0f}%) 9x9_f={[round(float(v),3) for v in patch_f]}"
        )
        for t in range(args.frames):
            k0, c0, nf0, W0, p0, wp0, lum0, cx0, pos0 = dec(b0[t, y, x])
            patch_b = b0[t, y0:y1, x0:x1]
            same_9 = int(np.sum((patch_b[..., 0] == b0[t, y, x, 0]) & (patch_b[..., 1] == b0[t, y, x, 1]) & (patch_b[..., 2] == b0[t, y, x, 2])))
            print(
                f"  t={t:2d}: flt={f_lum[t,y,x]:.3f} acc={a_lum[t,y,x]:.3f} age={st[t,y,x,2]:4.1f} se={flt[t,y,x,3]:.4f} | "
                f"b0: k={k0} c={c0} W*p={wp0:5.2f} lum={lum0:.2f} cos={cx0:.2f} nf={nf0} cl9={same_9:2d}/81 pos={pos0}"
            )


def cmd_wall_diag(vf, _args):
    """Inspect vertical grazing wall pixels (e.g. bounce-lit vs dark gradient) across guide, accum, history, flt, SSBO0."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_rtgi_bench import dump_raw

    vf.tool("control_ticks", action="freeze")
    time.sleep(0.15)
    try:
        gd_e, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
        gd_o, _ = dump_raw(vf, "rtgi_guide_odd_img", np.uint32)
        acc, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
        hist, _ = dump_raw(vf, "rtgi_history_img", np.float32)
        flt, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
        flt = flt.astype(np.float32)
        st_e, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
        sb = vf.tool("dump_ssbo", index=0)
    finally:
        vf.tool("control_ticks", action="resume")

    h, w = gd_e.shape[:2]
    stride = h * w
    slots = np.frombuffer(pathlib.Path(sb["path"]).read_bytes(), dtype=np.uint32)
    b0 = slots[: stride * 8].reshape(h, w, 8)
    b1 = slots[stride * 8 : stride * 16].reshape(h, w, 8)

    depth_e = gd_e[..., 1].view(np.float32)
    depth_o = gd_o[..., 1].view(np.float32)
    wn_e = _decode_oct_normal(gd_e[..., 2])
    wn_o = _decode_oct_normal(gd_o[..., 2])
    a_lum = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
    h_lum = 0.2126 * hist[..., 0] + 0.7152 * hist[..., 1] + 0.0722 * hist[..., 2]
    f_lum = 0.2126 * flt[..., 0] + 0.7152 * flt[..., 1] + 0.0722 * flt[..., 2]

    def dec(s):
        pos = s[:3].view(np.float32)
        rg = np.frombuffer(s[3:4].tobytes(), dtype=np.float16).astype(np.float32)
        rb = np.frombuffer(np.array([s[4] & 0xFFFF], dtype=np.uint16).tobytes(), dtype=np.float16).astype(np.float32)[0]
        cnt = int((s[4] >> 16) & 63)
        tq = int((s[4] >> 22) & 63)
        k = int((s[4] >> 28) & 3)
        W = float(s[5:6].view(np.float32)[0])
        pdf = float(s[6:7].view(np.float32)[0])
        nf = int((s[7] >> 28) & 7)
        lum = 0.2126 * float(rg[0]) + 0.7152 * float(rg[1]) + 0.0722 * float(rb)
        return k, cnt, tq, nf, W, pdf, W * pdf, lum, tuple(round(float(v), 2) for v in pos)

    # Scan vertical faces (|ny| < 0.2) at 15..60m and compare bright vs dark clusters + SSBO0 k=0/k=1/k=2!
    cov = (gd_e[..., 3] & (1 << 13)) != 0
    vert = cov & (np.abs(wn_e[..., 1]) < 0.2) & (depth_e >= 15.0) & (depth_e < 60.0)
    b0_k = (b0[..., 4] >> 28) & 3
    b0_cnt = (b0[..., 4] >> 16) & 63
    print(
        f"Vertical faces 15-60m: px={int(vert.sum())} | "
        f"k0(empty)={int((vert & (b0_k==0)).sum())} k1(surf)={int((vert & (b0_k==1)).sum())} k2(env)={int((vert & (b0_k==2)).sum())}"
    )
    # Check dark vertical pixels (acc < 0.05) vs bright vertical pixels!
    dark = vert & (a_lum < 0.05)
    print(
        f"  Dark vert (acc<0.05): px={int(dark.sum())} | "
        f"k0={int((dark & (b0_k==0)).sum())} k1={int((dark & (b0_k==1)).sum())} k2={int((dark & (b0_k==2)).sum())} "
        f"cnt==0:{int((dark & (b0_cnt==0)).sum())} raw_invalid:{int((dark & ((gd_e[...,3] & (1<<14))==0)).sum())}"
    )
    # Print a horizontal scanline across y=183 (x=370..470, step 4) AND around (384,161), (464,183), (375,201)!
    for y_scan in (161, 183, 201):
        print(f"\n--- Horizontal scan y={y_scan} (x=360..476 step 6) ---")
        for x in range(360, 478, 6):
            k0, c0, tq0, nf0, W0, p0, wp0, lum0, pos0 = dec(b0[y_scan, x])
            raw_v = int((gd_e[y_scan, x, 3] >> 14) & 1)
            print(
                f"  ({x:3d},{y_scan}) d=({depth_e[y_scan,x]:5.1f},{depth_o[y_scan,x]:5.1f}) "
                f"n=({wn_e[y_scan,x,0]:+.1f},{wn_e[y_scan,x,1]:+.1f},{wn_e[y_scan,x,2]:+.1f}) rv={raw_v} "
                f"acc={a_lum[y_scan,x]:.3f} hist={h_lum[y_scan,x]:.3f} flt={f_lum[y_scan,x]:.3f} age={st_e[y_scan,x,2]:4.1f} | "
                f"b0: k={k0} c={c0} tq={tq0} nf={nf0} W*p={wp0:.3f} lum={lum0:.2f} pos={pos0}"
            )


def cmd_bounce_diag(vf, _args):
    """Bisect bounce-lit vertical faces across SSBO0, rtgi_accum, rtgi_filtered, and colortex0."""
    sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
    from vk_rtgi_bench import dump_raw

    vf.tool("control_ticks", action="freeze")
    time.sleep(0.15)
    try:
        gd, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
        acc, _ = dump_raw(vf, "rtgi_accum_img", np.float32)
        flt, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
        flt = flt.astype(np.float32)
        st, _ = dump_raw(vf, "rtgi_stats_even_img", np.float32)
        sb = vf.tool("dump_ssbo", index=0)
        c0_res = vf.tool("dump_texture", name="colortex0", format="raw")
    finally:
        vf.tool("control_ticks", action="resume")

    h, w = gd.shape[:2]
    stride = h * w
    slots = np.frombuffer(pathlib.Path(sb["path"]).read_bytes(), dtype=np.uint32)
    b0 = slots[: stride * 8].reshape(h, w, 8)
    b1 = slots[stride * 8 : stride * 16].reshape(h, w, 8)

    # Decode colortex0 RG11B10F and downsample 2x2 to match GI grid
    c0_w, c0_h = int(c0_res["width"]), int(c0_res["height"])
    u = np.frombuffer(pathlib.Path(c0_res["path"]).read_bytes(), dtype=np.uint32).reshape(c0_h, c0_w)
    def _uf(bits, mbits):
        e = (bits >> mbits) & 31
        m = bits & ((1 << mbits) - 1)
        return np.where(e == 0, (m / float(1 << mbits)) * (2.0 ** -14), (1.0 + m / float(1 << mbits)) * (2.0 ** (e.astype(np.float32) - 15.0)))
    c0_rgb = np.stack([_uf(u & 0x7FF, 6), _uf((u >> 11) & 0x7FF, 6), _uf((u >> 22) & 0x3FF, 5)], axis=-1)
    # Sample at rtgi_anchor = ((lo + hi) // 2)
    gy_idx = np.arange(h)
    gx_idx = np.arange(w)
    ay = ((gy_idx * c0_h // h) + ((gy_idx + 1) * c0_h // h)) // 2
    ax = ((gx_idx * c0_w // w) + ((gx_idx + 1) * c0_w // w)) // 2
    c0_gi = c0_rgb[np.ix_(ay, ax)]

    depth = gd[..., 1].view(np.float32)
    cov = (gd[..., 3] & (1 << 13)) != 0
    wn = _decode_oct_normal(gd[..., 2])
    a_lum = 0.2126 * acc[..., 0] + 0.7152 * acc[..., 1] + 0.0722 * acc[..., 2]
    f_lum = 0.2126 * flt[..., 0] + 0.7152 * flt[..., 1] + 0.0722 * flt[..., 2]
    c_lum = 0.2126 * c0_gi[..., 0] + 0.7152 * c0_gi[..., 1] + 0.0722 * c0_gi[..., 2]

    # Check warm bounce-lit vertical pixels (R > 1.15 * B) and compare acc vs flt vs c0!
    vert = cov & (np.abs(wn[..., 1]) < 0.2) & (depth >= 5.0) & (depth < 70.0)
    warm = vert & (acc[..., 0] > acc[..., 2] * 1.15) & (a_lum > 0.08)
    print(f"Vert 5-70m: {int(vert.sum())} | warm bounce-lit (R>1.15*B): {int(warm.sum())}")
    for lbl, d0, d1 in [("near 5-15m", 5, 15), ("mid 15-35m", 15, 35), ("far 35-70m", 35, 70)]:
        m = vert & (depth >= d0) & (depth < d1)
        if m.sum() < 50:
            continue
        rb_a = acc[m, 0] / np.maximum(acc[m, 2], 1e-4)
        rb_f = flt[m, 0] / np.maximum(flt[m, 2], 1e-4)
        diff_af = np.abs(a_lum[m] - f_lum[m]) / np.maximum(a_lum[m], 1e-3)
        b0_k = (b0[m, 4] >> 28) & 3
        print(
            f"  {lbl:10s} (px={int(m.sum()):6d}): acc_lum p50={np.percentile(a_lum[m],50):.3f} p90={np.percentile(a_lum[m],90):.3f} | "
            f"flt/acc diff p50={np.percentile(diff_af,50)*100:4.1f}% p95={np.percentile(diff_af,95)*100:5.1f}% | "
            f"R/B acc={np.percentile(rb_a,50):.2f} flt={np.percentile(rb_f,50):.2f} | "
            f"k0={100*(b0_k==0).mean():.1f}% k1={100*(b0_k==1).mean():.1f}% k2={100*(b0_k==2).mean():.1f}%"
        )

    # Check if there are vertical faces where acc and flt diverge strongly (>25%)!
    div = vert & (a_lum > 0.05) & (np.abs(f_lum - a_lum) > 0.25 * a_lum)
    print(f"Vert pixels with |flt - acc| > 25% of acc: {int(div.sum())} ({100*div.sum()/max(vert.sum(),1):.2f}%)")
    if div.any():
        # Check whether flt is DARKER or BRIGHTER than acc
        darker = div & (f_lum < a_lum)
        brighter = div & (f_lum > a_lum)
        print(f"  flt < acc (lost light in filter): {int(darker.sum())} | flt > acc: {int(brighter.sum())}")

    # Check center screen 200x200 vertical faces to see what user is currently looking at!
    cy, cx = h // 2, w // 2
    sub = vert[cy - 100 : cy + 100, cx - 100 : cx + 100]
    if sub.any():
        sy, sx = np.where(sub)
        sy += cy - 100
        sx += cx - 100
        print(
            f"Center 200x200 vert px={len(sx)}: depth=[{depth[sy,sx].min():.1f}..{depth[sy,sx].max():.1f}m] "
            f"acc=[{np.percentile(a_lum[sy,sx],10):.3f}..{np.percentile(a_lum[sy,sx],90):.3f}] "
            f"flt=[{np.percentile(f_lum[sy,sx],10):.3f}..{np.percentile(f_lum[sy,sx],90):.3f}] "
            f"c0=[{np.percentile(c_lum[sy,sx],10):.3f}..{np.percentile(c_lum[sy,sx],90):.3f}]"
        )
        # Print horizontal profile along the row with most center vert pixels
        vals, cnts = np.unique(sy, return_counts=True)
        best_y = int(vals[np.argmax(cnts)])
        xs = np.sort(sx[sy == best_y])
        step = max(1, len(xs) // 18)
        print(f"  Center vert row y={best_y} (n_px={len(xs)}, x={xs[0]}..{xs[-1]}):")
        for x in xs[::step]:
            k0 = int((b0[best_y, x, 4] >> 28) & 3)
            W0 = float(b0[best_y, x, 5:6].view(np.float32)[0])
            p0 = float(b0[best_y, x, 6:7].view(np.float32)[0])
            print(
                f"    x={x:3d} d={depth[best_y,x]:5.1f} n=({wn[best_y,x,0]:+.1f},{wn[best_y,x,1]:+.1f},{wn[best_y,x,2]:+.1f}) "
                f"acc={a_lum[best_y,x]:.3f}({acc[best_y,x,0]:.2f},{acc[best_y,x,2]:.2f}) "
                f"flt={f_lum[best_y,x]:.3f} c0={c_lum[best_y,x]:.3f} age={st[best_y,x,2]:4.1f} k={k0} W*p={W0*p0:.3f}"
            )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("energy_ab")
    sub.add_parser("contrast_ab")
    sub.add_parser("diagnose_live")
    sub.add_parser("inspect_spikes")
    sub.add_parser("horizon_diag")
    sub.add_parser("wall_diag")
    sub.add_parser("bounce_diag")
    sp_cd = sub.add_parser("corner_diag")
    sp_cd.add_argument("--frames", type=int, default=10)
    sp_cd.add_argument("--delay", type=float, default=0.08)
    sp_ob = sub.add_parser("oblique_diag")
    sp_ob.add_argument("--frames", type=int, default=8)
    sp_ob.add_argument("--delay", type=float, default=0.06)
    sp_bt = sub.add_parser("blob_trace")
    sp_bt.add_argument("--frames", type=int, default=10)
    sp_bt.add_argument("--delay", type=float, default=0.06)
    sp_i = sub.add_parser("inspect")
    sp_i.add_argument("names", nargs="+")
    sp_i.add_argument("--samples", type=int, default=4096)
    sp_s = sub.add_parser("ssbo")
    sp_s.add_argument("indices", nargs="+", type=int)
    sp_s.add_argument("--bytes", type=int, default=256)
    sp_s.add_argument("--offset", type=int, default=0)
    sp_s.add_argument("--scan", action="store_true")
    sp_t = sub.add_parser("temporal")
    sp_t.add_argument("name")
    sp_t.add_argument("--frames", type=int, default=8)
    sp_t.add_argument("--delay", type=float, default=0.15)
    sp_t.add_argument("--f16", action="store_true")

    args = p.parse_args()
    vf = Viewfinder()
    {
        "status": cmd_status,
        "energy_ab": cmd_energy_ab,
        "contrast_ab": cmd_contrast_ab,
        "diagnose_live": cmd_diagnose_live,
        "inspect_spikes": cmd_inspect_spikes,
        "horizon_diag": cmd_horizon_diag,
        "wall_diag": cmd_wall_diag,
        "bounce_diag": cmd_bounce_diag,
        "corner_diag": cmd_corner_diag,
        "oblique_diag": cmd_oblique_diag,
        "blob_trace": cmd_blob_trace,
        "inspect": cmd_inspect,
        "ssbo": cmd_ssbo,
        "temporal": cmd_temporal_diff,
    }[args.cmd](vf, args)


if __name__ == "__main__":
    main()

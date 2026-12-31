#!/usr/bin/env python3
"""Scan the live wall(s) to measure ReSTIR GI 2nd-bounce noise, blobs, and reservoir stats."""

import argparse
import pathlib
import sys
import time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "vulkan"))
from viewfinder_benchmark import Viewfinder
from vk_rtgi_bench import dump_raw


def decode_oct_normal(packed_u32):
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


def rec2020_lum(rgb):
    return 0.2627 * rgb[..., 0] + 0.6780 * rgb[..., 1] + 0.0593 * rgb[..., 2]


def decode_ssbo0_bank(slots_u32, h, w):
    """Decode one bank (H, W, 8 uint32) of RestirGiSlot."""
    pos = np.ascontiguousarray(slots_u32[..., :3]).view(np.float32)
    # w0.w = packHalf2x16(rad.rg)
    rg = np.ascontiguousarray(slots_u32[..., 3]).view(np.float16).reshape(h, w, 2).astype(np.float32)
    # w1.x low 16b = rad.b
    rb_u16 = np.ascontiguousarray((slots_u32[..., 4] & 0xFFFF).astype(np.uint16))
    rb = rb_u16.view(np.float16).astype(np.float32)
    rad = np.stack([rg[..., 0], rg[..., 1], rb], axis=-1)
    cnt = ((slots_u32[..., 4] >> 16) & 63).astype(np.int32)
    tq = ((slots_u32[..., 4] >> 22) & 63).astype(np.int32)
    kind = ((slots_u32[..., 4] >> 28) & 3).astype(np.int32)
    tinted = ((slots_u32[..., 4] >> 30) & 1).astype(np.int32)
    W = np.ascontiguousarray(slots_u32[..., 5]).view(np.float32)
    pdf = np.ascontiguousarray(slots_u32[..., 6]).view(np.float32)
    nface = ((slots_u32[..., 7] >> 28) & 7).astype(np.int32)
    has_em = ((slots_u32[..., 7] >> 31) & 1).astype(np.int32)
    em_x = (slots_u32[..., 7] & 1023).astype(np.int32)
    em_y = ((slots_u32[..., 7] >> 10) & 255).astype(np.int32)
    em_z = ((slots_u32[..., 7] >> 18) & 1023).astype(np.int32)
    return {
        "pos": pos, "rad": rad, "rad_lum": rec2020_lum(rad),
        "cnt": cnt, "tq": tq, "kind": kind, "tinted": tinted,
        "W": W, "pdf": pdf, "nface": nface, "has_em": has_em,
        "em_cell": np.stack([em_x, em_y, em_z], axis=-1),
    }


def decode_colortex0(res):
    w, h = int(res["width"]), int(res["height"])
    raw = pathlib.Path(res["path"]).read_bytes()
    fmt = str(res.get("format", "")).upper()
    if len(raw) == w * h * 8:
        arr = np.frombuffer(raw, dtype=np.float16).reshape(h, w, 4).astype(np.float32)[..., :3]
    elif len(raw) == w * h * 4 and ("11" in fmt or "B10G11R11" in fmt or "R11" in fmt):
        u = np.frombuffer(raw, dtype=np.uint32).reshape(h, w)
        def _uf(bits, mbits):
            e = (bits >> mbits) & 31
            m = bits & ((1 << mbits) - 1)
            return np.where(
                e == 0,
                (m / float(1 << mbits)) * (2.0 ** -14),
                (1.0 + m / float(1 << mbits)) * (2.0 ** (e.astype(np.float32) - 15.0)),
            )
        arr = np.stack([_uf(u & 0x7FF, 6), _uf((u >> 11) & 0x7FF, 6), _uf((u >> 22) & 0x3FF, 5)], axis=-1)
    else:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4).astype(np.float32)[..., :3] / 255.0
    return arr


def box_mean_2d(img, mask, r):
    """Fast masked box mean of radius r via integral image."""
    h, w = img.shape
    val = np.where(mask, img, 0.0).astype(np.float64)
    wt = mask.astype(np.float64)
    iv = np.pad(val, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    iw = np.pad(wt, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - r, 0, h)
    y1 = np.clip(ys + r + 1, 0, h)
    x0 = np.clip(xs - r, 0, w)
    x1 = np.clip(xs + r + 1, 0, w)
    s_val = iv[np.ix_(y1, x1)] - iv[np.ix_(y0, x1)] - iv[np.ix_(y1, x0)] + iv[np.ix_(y0, x0)]
    s_wt = iw[np.ix_(y1, x1)] - iw[np.ix_(y0, x1)] - iw[np.ix_(y1, x0)] + iw[np.ix_(y0, x0)]
    return np.where(s_wt > 0, s_val / np.maximum(s_wt, 1.0), 0.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--delay", type=float, default=0.06)
    args = ap.parse_args()

    vf = Viewfinder()
    rs = vf.tool("get_render_settings")
    fov_deg = float(rs.get("settings", {}).get("fov", 70.0))

    vf.tool("control_ticks", action="freeze")
    time.sleep(0.15)
    try:
        gd_e, _ = dump_raw(vf, "rtgi_guide_even_img", np.uint32)
        h, w = gd_e.shape[:2]
        stride = h * w
        acc_list, flt_list, st_list, b0_list = [], [], [], []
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
        c0_res = vf.tool("dump_texture", name="colortex0", format="raw")
        c0_rgb = decode_colortex0(c0_res)
    finally:
        vf.tool("control_ticks", action="resume")

    acc = np.stack(acc_list, axis=0)
    flt = np.stack(flt_list, axis=0)
    st = np.stack(st_list, axis=0)
    b0 = np.stack(b0_list, axis=0)

    depth = gd_e[..., 1].view(np.float32)
    cov = (gd_e[..., 3] & (1 << 13)) != 0
    wn = decode_oct_normal(gd_e[..., 2])
    mat = (gd_e[..., 3] & 0xFF).astype(np.int32)

    a_lum = rec2020_lum(acc[..., :3])
    f_lum = rec2020_lum(flt[..., :3])

    # Classify faces by dominant axis normal (-X,+X,-Y,+Y,-Z,+Z)
    face_names = ["-X", "+X", "-Y(ceil)", "+Y(floor)", "-Z", "+Z"]
    dom_axis = np.argmax(np.abs(wn), axis=-1)
    dom_sign = np.take_along_axis(wn, dom_axis[..., None], axis=-1)[..., 0] >= 0
    face_id = dom_axis * 2 + dom_sign.astype(np.int32)

    tan_half = np.tan(np.radians(fov_deg * 0.5))
    # Approximate GI texel size in world blocks at depth d
    px_per_block_est = float(h) / (2.0 * np.maximum(depth, 0.1) * tan_half)

    print(f"=== SCENE GEOMETRY SUMMARY ({w}x{h} GI grid, fov={fov_deg:.0f} deg, {args.frames} frames) ===")
    for fid, fname in enumerate(face_names):
        m = cov & (face_id == fid)
        n_px = int(m.sum())
        if n_px < 500:
            continue
        ys, xs = np.where(m)
        d_med = float(np.median(depth[m]))
        ppb = float(np.median(px_per_block_est[m]))
        fm = f_lum.mean(axis=0)[m]
        fs = f_lum.std(axis=0)[m]
        am = a_lum.mean(axis=0)[m]
        as_ = a_lum.std(axis=0)[m]
        fr = (f_lum.max(axis=0) - f_lum.min(axis=0))[m]
        f_rstd = fs / np.maximum(fm, 1e-4)
        a_rstd = as_ / np.maximum(am, 1e-4)
        f_rr = fr / np.maximum(fm, 1e-4)
        # Spatial blobiness on a SINGLE frame vs 25-px smooth local mean (approx 1/3..1 block)
        loc_r = max(4, min(24, int(round(ppb * 0.35))))
        f_last = f_lum[-1]
        a_last = a_lum[-1]
        f_loc = box_mean_2d(f_last, m, loc_r)
        a_loc = box_mean_2d(a_last, m, loc_r)
        # Spatial relative deviation from local mean (blob contrast!)
        f_sdev = np.abs(f_last - f_loc) / np.maximum(f_loc, 1e-4)
        a_sdev = np.abs(a_last - a_loc) / np.maximum(a_loc, 1e-4)
        # Also temporal-mean spatial deviation (shows true geometry shading gradient vs noise!)
        f_tmean = f_lum.mean(axis=0)
        f_tmean_loc = box_mean_2d(f_tmean, m, loc_r)
        tmean_sdev = np.abs(f_tmean - f_tmean_loc) / np.maximum(f_tmean_loc, 1e-4)
        # Residual spatial blob = (f_last - f_tmean) — pure dynamic blob on static camera!
        dyn_f = f_last - f_tmean
        dyn_rel = np.abs(dyn_f) / np.maximum(f_tmean, 1e-4)
        print(
            f"  Face {fname:9s}: px={n_px:6d} y=[{ys.min():3d}..{ys.max():3d}] x=[{xs.min():3d}..{xs.max():3d}] "
            f"d_med={d_med:4.1f}m (~{ppb:5.1f} GIpx/blk, 1/5blk={ppb/5:4.1f} GIpx)"
        )
        print(
            f"    lum: flt p10={np.percentile(fm,10):.4f} p50={np.percentile(fm,50):.4f} p90={np.percentile(fm,90):.4f} | "
            f"age p10={np.percentile(st[-1,...,2][m],10):4.1f} p50={np.percentile(st[-1,...,2][m],50):4.1f}"
        )
        print(
            f"    TEMPORAL: acc_rstd p50={np.percentile(a_rstd,50)*100:5.2f}% p95={np.percentile(a_rstd,95)*100:5.2f}% | "
            f"flt_rstd p50={np.percentile(f_rstd,50)*100:5.2f}% p95={np.percentile(f_rstd,95)*100:5.2f}% p99={np.percentile(f_rstd,99)*100:5.2f}% | "
            f"flt_rr p50={np.percentile(f_rr,50)*100:5.1f}% p95={np.percentile(f_rr,95)*100:5.1f}% p99={np.percentile(f_rr,99)*100:5.1f}%"
        )
        print(
            f"    SPATIAL(r={loc_r:2d}): single_flt_dev p50={np.percentile(f_sdev[m],50)*100:5.2f}% p95={np.percentile(f_sdev[m],95)*100:5.2f}% | "
            f"tmean_dev p50={np.percentile(tmean_sdev[m],50)*100:5.2f}% p95={np.percentile(tmean_sdev[m],95)*100:5.2f}% | "
            f"dyn_blob p50={np.percentile(dyn_rel[m],50)*100:5.2f}% p95={np.percentile(dyn_rel[m],95)*100:5.2f}% p99={np.percentile(dyn_rel[m],99)*100:5.2f}%"
        )

    # Pick the largest VERTICAL face (the wall!) for deep scan
    best_fid = -1
    best_cnt = 0
    for fid in (0, 1, 4, 5):
        c = int((cov & (face_id == fid)).sum())
        if c > best_cnt:
            best_cnt = c
            best_fid = fid
    if best_fid < 0:
        print("No vertical wall found!")
        return

    wall = cov & (face_id == best_fid)
    # Erode wall by 8 GI px so we measure pure interior wall without corners/edges
    wall_int = wall.copy()
    wall_int[:8, :] = False; wall_int[-8:, :] = False
    wall_int[:, :8] = False; wall_int[:, -8:] = False
    for dy in (-6, 6):
        wall_int &= np.roll(wall, dy, axis=0)
    for dx in (-6, 6):
        wall_int &= np.roll(wall, dx, axis=1)

    d_wall = float(np.median(depth[wall_int]))
    ppb_wall = float(np.median(px_per_block_est[wall_int]))
    print(f"\n=== DEEP WALL SCAN: Face {face_names[best_fid]} (interior px={int(wall_int.sum())}, d={d_wall:.2f}m, {ppb_wall:.1f} GIpx/blk, 1/5 blk = {ppb_wall/5:.1f} GIpx) ===")

    # 1. Spatial autocorrelation of dynamic deviation (f_t - f_mean) AND (a_t - a_mean) on the wall!
    f_dev = (f_lum - f_lum.mean(axis=0, keepdims=True)) * wall_int[None, :, :]
    a_dev = (a_lum - a_lum.mean(axis=0, keepdims=True)) * wall_int[None, :, :]
    # Also spatial autocorrelation of SINGLE-FRAME residual from large smooth mean (catches STATIC/SLOW blobs too!)
    f_tmean = f_lum.mean(axis=0)
    r_big = max(12, min(48, int(round(ppb_wall * 0.6))))
    f_smooth = box_mean_2d(f_tmean, wall, r_big)
    f_static_dev = (f_tmean - f_smooth) * wall_int
    a_tmean = a_lum.mean(axis=0)
    a_smooth = box_mean_2d(a_tmean, wall, r_big)
    a_static_dev = (a_tmean - a_smooth) * wall_int

    for lbl, arr, is_3d in [
        ("ACCUM  dyn(t - tmean)", a_dev, True),
        ("FILTER dyn(t - tmean)", f_dev, True),
        (f"ACCUM  static(tmean - box{r_big})", a_static_dev, False),
        (f"FILTER static(tmean - box{r_big})", f_static_dev, False),
    ]:
        if is_3d:
            v = float(np.mean(arr[:, wall_int] ** 2))
            vals = []
            for lag in (1, 2, 4, 6, 8, 12, 16, 24, 32):
                mx = wall_int[:, :-lag] & wall_int[:, lag:]
                my = wall_int[:-lag, :] & wall_int[lag:, :]
                cx = float(np.mean(arr[:, :, :-lag][:, mx] * arr[:, :, lag:][:, mx]) / max(v, 1e-12)) if mx.any() else 0.0
                cy = float(np.mean(arr[:, :-lag, :][:, my] * arr[:, lag:, :][:, my]) / max(v, 1e-12)) if my.any() else 0.0
                vals.append(f"{lag}({lag/ppb_wall:.2f}b):{0.5*(cx+cy):+.2f}")
            # Temporal autocorr
            tvals = []
            for dt in (1, 2, 3, 5, 8):
                if dt < args.frames:
                    ct = float(np.mean(arr[:-dt][:, wall_int] * arr[dt:][:, wall_int]) / max(v, 1e-12))
                    tvals.append(f"dt{dt}={ct:+.2f}")
            print(f"  {lbl:32s} rms={np.sqrt(v):.5f} | " + " ".join(vals))
            print(f"    temporal autocorr: {' '.join(tvals)}")
        else:
            v = float(np.mean(arr[wall_int] ** 2))
            vals = []
            for lag in (1, 2, 4, 6, 8, 12, 16, 24, 32):
                mx = wall_int[:, :-lag] & wall_int[:, lag:]
                my = wall_int[:-lag, :] & wall_int[lag:, :]
                cx = float(np.mean(arr[:, :-lag][mx] * arr[:, lag:][mx]) / max(v, 1e-12)) if mx.any() else 0.0
                cy = float(np.mean(arr[:-lag, :][my] * arr[lag:, :][my]) / max(v, 1e-12)) if my.any() else 0.0
                vals.append(f"{lag}({lag/ppb_wall:.2f}b):{0.5*(cx+cy):+.2f}")
            print(f"  {lbl:32s} rms={np.sqrt(v):.5f} | " + " ".join(vals))

    # 2. Deep SSBO0 reservoir distribution on the wall!
    print("\n=== SSBO0 (ReSTIR GI bank0 temporal reservoir) ON THE WALL ===")
    dec_last = decode_ssbo0_bank(b0[-1], h, w)
    wm = wall_int
    k_w = dec_last["kind"][wm]
    W_w = dec_last["W"][wm]
    pdf_w = dec_last["pdf"][wm]
    rad_y = dec_last["rad_lum"][wm]
    cnt_w = dec_last["cnt"][wm]
    wp_w = np.where((k_w > 0) & np.isfinite(W_w) & np.isfinite(pdf_w), W_w * pdf_w, 0.0)
    # Effective single-reservoir contribution = (rad_lum / pi) * cos_x * W = W * pdf (since pdf = rad_lum * cos_x / pi!)
    # Wait: verify! restir_gi_shade = radiance * trans * (cos_x / pi * W), and target_pdf = lum * cos_x / pi,
    # so lum(restir_gi_shade) == trans * W * target_pdf EXACTLY!
    tq_w = dec_last["tq"][wm] / 63.0
    contrib_w = wp_w * np.where(dec_last["tinted"][wm] > 0, 1.0, tq_w)
    valid_w = (k_w > 0) & np.isfinite(contrib_w) & (contrib_w > 0)
    print(
        f"  Wall reservoirs: total={len(k_w)} valid={int(valid_w.sum())} empty={int((k_w==0).sum())} "
        f"surf={int((k_w==1).sum())} env={int((k_w==2).sum())} has_em={int(dec_last['has_em'][wm].sum())}"
    )
    print(
        f"  count: p10={np.percentile(cnt_w,10):.0f} p50={np.percentile(cnt_w,50):.0f} p90={np.percentile(cnt_w,90):.0f} max={cnt_w.max()}"
    )
    print(
        f"  rad_lum (sample L_o): p10={np.percentile(rad_y[valid_w],10):.4f} p50={np.percentile(rad_y[valid_w],50):.4f} "
        f"p90={np.percentile(rad_y[valid_w],90):.4f} p95={np.percentile(rad_y[valid_w],95):.4f} "
        f"p99={np.percentile(rad_y[valid_w],99):.4f} p99.9={np.percentile(rad_y[valid_w],99.9):.4f} max={rad_y[valid_w].max():.3f}"
    )
    print(
        f"  W: p10={np.percentile(W_w[valid_w],10):.3f} p50={np.percentile(W_w[valid_w],50):.3f} "
        f"p90={np.percentile(W_w[valid_w],90):.3f} p95={np.percentile(W_w[valid_w],95):.3f} "
        f"p99={np.percentile(W_w[valid_w],99):.3f} max={W_w[valid_w].max():.2f}"
    )
    print(
        f"  contrib (=W*pdf*trans, wall mean={a_lum[-1][wm].mean():.4f}): "
        f"mean={contrib_w.mean():.4f} std={contrib_w.std():.4f} (CV={contrib_w.std()/max(contrib_w.mean(),1e-5):.2f}x) | "
        f"p50={np.percentile(contrib_w,50):.4f} p90={np.percentile(contrib_w,90):.4f} "
        f"p95={np.percentile(contrib_w,95):.4f} p99={np.percentile(contrib_w,99):.4f} "
        f"p99.9={np.percentile(contrib_w,99.9):.4f} max={contrib_w.max():.3f}"
    )

    # Breakdown by rad_lum buckets: how much energy comes from dim hits vs bright hits!
    total_energy = float(contrib_w.sum())
    print("  Energy breakdown by sample L_o (rad_lum) bucket:")
    edges = [0.0, 0.05, 0.15, 0.5, 1.5, 5.0, 15.0, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        bm = valid_w & (rad_y >= lo) & (rad_y < hi)
        if not bm.any():
            continue
        efrac = float(contrib_w[bm].sum()) / max(total_energy, 1e-6)
        vfrac = float(np.sum((contrib_w[bm] - contrib_w.mean()) ** 2)) / max(float(np.sum((contrib_w - contrib_w.mean()) ** 2)), 1e-6)
        print(
            f"    rad_lum [{lo:5.2f}, {hi:6.2f}): px={int(bm.sum()):6d} ({100*bm.mean():5.2f}%) | "
            f"energy={100*efrac:5.1f}% | var_share={100*vfrac:5.1f}% | "
            f"mean_W={W_w[bm].mean():6.2f} mean_contrib={contrib_w[bm].mean():6.4f} max_contrib={contrib_w[bm].max():6.3f}"
        )

    # Breakdown by hit face normal!
    print("  Energy breakdown by hit normal_face (what surfaces is the wall seeing?):")
    nf_w = dec_last["nface"][wm]
    pos_w = dec_last["pos"][wm]
    for nf in range(6):
        bm = valid_w & (nf_w == nf)
        if not bm.any():
            continue
        efrac = float(contrib_w[bm].sum()) / max(total_energy, 1e-6)
        p_med = np.median(pos_w[bm], axis=0)
        print(
            f"    hit_face {face_names[nf]:9s}: px={int(bm.sum()):6d} ({100*bm.mean():5.1f}%) | "
            f"energy={100*efrac:5.1f}% | rad_lum p50={np.percentile(rad_y[bm],50):.3f} p95={np.percentile(rad_y[bm],95):.3f} max={rad_y[bm].max():.2f} | "
            f"pos_med=({p_med[0]:.1f},{p_med[1]:.1f},{p_med[2]:.1f})"
        )

    # Check how long a bright reservoir persists in SSBO0 across the N frames!
    b0_rad_lum = np.zeros((args.frames, h, w), dtype=np.float32)
    b0_pos0 = b0[..., 0]
    b0_contrib = np.zeros((args.frames, h, w), dtype=np.float32)
    for t in range(args.frames):
        dt_dec = decode_ssbo0_bank(b0[t], h, w)
        b0_rad_lum[t] = dt_dec["rad_lum"]
        wp = np.where((dt_dec["kind"] > 0) & np.isfinite(dt_dec["W"]) & np.isfinite(dt_dec["pdf"]),
                      dt_dec["W"] * dt_dec["pdf"], 0.0)
        b0_contrib[t] = wp
    same_next = (b0_pos0[1:] == b0_pos0[:-1])[:, wm]
    print(f"\n  Temporal reservoir persistence (exact same pos between consecutive dumps, delay={args.delay}s): {100*same_next.mean():.1f}%")
    # Check if bright spikes (contrib > 1.0) cluster spatially on the wall!
    bright_mask = wall_int & (b0_contrib[-1] > 1.0)
    print(f"  Wall pixels with bank0 contrib > 1.0 on last frame: {int(bright_mask.sum())} ({100*bright_mask[wm].mean():.3f}%)")

    # Inspect the top 6 worst BLOB centers on the wall (max |f_t - f_tmean| / f_tmean)
    f_rr_wall = (f_lum.max(axis=0) - f_lum.min(axis=0)) / np.maximum(f_lum.mean(axis=0), 1e-4)
    score = np.where(wall_int, f_rr_wall, -1.0)
    # Pick spatially separated top 6 blobs
    ys_b, xs_b = [], []
    sc_copy = score.copy()
    for _ in range(6):
        fi = int(np.argmax(sc_copy))
        if sc_copy.ravel()[fi] <= 0:
            break
        y, x = divmod(fi, w)
        ys_b.append(y); xs_b.append(x)
        sc_copy[max(0, y - 20):min(h, y + 21), max(0, x - 20):min(w, x + 21)] = -1.0

    print("\n=== TOP 6 SEPARATED WALL BLOBS (max filtered rel_range across frames) ===")
    for y, x in zip(ys_b, xs_b):
        # Measure blob half-width in filtered deviation on peak frame
        peak_t = int(np.argmax(np.abs(f_lum[:, y, x] - f_tmean[y, x])))
        print(
            f"\n  BLOB ({x:3d},{y:3d}) d={depth[y,x]:.2f}m flt_mean={f_tmean[y,x]:.4f} "
            f"flt_rr={f_rr_wall[y,x]*100:.1f}% (min={f_lum[:,y,x].min():.4f} max={f_lum[:,y,x].max():.4f}) "
            f"age={[round(float(v),0) for v in st[:,y,x,2]]}"
        )
        print(f"    acc_lum: {[round(float(v),4) for v in a_lum[:,y,x]]}")
        print(f"    flt_lum: {[round(float(v),4) for v in f_lum[:,y,x]]}")
        print(f"    b0_ctr : {[round(float(v),3) for v in b0_contrib[:,y,x]]}")
        print(f"    b0_radY: {[round(float(v),2) for v in b0_rad_lum[:,y,x]]}")
        # Check 15x15 neighborhood in b0 on peak_t: how many bright (>0.5) contrib pixels exist around it?
        y0, y1 = max(0, y - 7), min(h, y + 8)
        x0, x1 = max(0, x - 7), min(w, x + 8)
        nb_c = b0_contrib[peak_t, y0:y1, x0:x1]
        nb_r = b0_rad_lum[peak_t, y0:y1, x0:x1]
        print(
            f"    15x15 patch at peak_t={peak_t}: b0_contrib mean={nb_c.mean():.3f} max={nb_c.max():.2f} "
            f"(>0.5: {int((nb_c>0.5).sum())}/225, >1.5: {int((nb_c>1.5).sum())}/225) | "
            f"b0_radY >1.0: {int((nb_r>1.0).sum())}/225"
        )
        # Also print horizontal slice of f_lum[peak_t] - f_tmean from x-16..x+16 step 2
        sl = [round(float((f_lum[peak_t, y, xx] - f_tmean[y, xx]) / max(f_tmean[y, xx], 1e-4) * 100), 1)
              for xx in range(max(0, x - 16), min(w, x + 17), 2)]
        print(f"    horiz rel_dev% (x-16..x+16 step 2): {sl}")

    # Also check colortex0 on the wall!
    c0_h, c0_w = c0_rgb.shape[:2]
    c0_lum = rec2020_lum(c0_rgb)
    # Downsample 2x2 to GI grid
    gy_idx = np.arange(h)
    gx_idx = np.arange(w)
    ay = ((gy_idx * c0_h // h) + ((gy_idx + 1) * c0_h // h)) // 2
    ax = ((gx_idx * c0_w // w) + ((gx_idx + 1) * c0_w // w)) // 2
    c0_gi = c0_lum[np.ix_(ay, ax)]
    print(f"\n=== FINAL colortex0 ON WALL ===")
    print(
        f"  c0_lum on wall_int: p10={np.percentile(c0_gi[wm],10):.4f} p50={np.percentile(c0_gi[wm],50):.4f} "
        f"p90={np.percentile(c0_gi[wm],90):.4f} | ratio flt/c0 p50={np.median(f_tmean[wm]/np.maximum(c0_gi[wm],1e-5)):.2f}"
    )


if __name__ == "__main__":
    main()

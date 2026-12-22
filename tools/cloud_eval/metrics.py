"""Oracle metrics for Photon cloud evaluation:
  Oracle 1: Lighting & color accuracy vs volumetric PT reference (CIELAB dE, SSIM, log-L1, contrast, chroma)
  Oracle 2: Raymarching fidelity vs 256-step reference (RMSE, p99, high-frequency residual energy)
  Oracle 3: Spectral (FFT 1/f^beta) sharpness + 3D column geometry (ceiling clip, height spread, anisotropy, rain uniformity)
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# Color space utilities (sRGB <-> Linear Rec.709 <-> CIE XYZ <-> CIELAB D65)
# ---------------------------------------------------------------------------

def srgb_to_linear(rgb):
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def srgb_to_lab(rgb):
    """Convert sRGB [0,1] array (..., 3) to CIE L*a*b* (D65)."""
    lin = srgb_to_linear(rgb)
    # Rec.709 -> XYZ (D65)
    x = 0.4124564 * lin[..., 0] + 0.3575761 * lin[..., 1] + 0.1804375 * lin[..., 2]
    y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    z = 0.0193339 * lin[..., 0] + 0.1191920 * lin[..., 1] + 0.9503041 * lin[..., 2]

    # Normalize by D65 white point
    x /= 0.95047
    y /= 1.00000
    z /= 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f(t):
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def srgb_luma(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def eval_base_texture(image):
    """Separate high-frequency shading inside opaque clouds from silhouette detail."""
    y = srgb_luma(image).astype(np.float64)
    opaque = image[..., 3] > 0.985
    report = {}
    for radius in (1, 4, 10):
        if min(y.shape) <= 2 * radius:
            continue
        core = slice(radius, -radius)
        lo, hi = slice(None, -2 * radius), slice(2 * radius, None)
        valid = (opaque[core, core] & opaque[lo, core] & opaque[hi, core]
                 & opaque[core, lo] & opaque[core, hi])
        detail = y[core, core] - 0.25 * (y[lo, core] + y[hi, core] + y[core, lo] + y[core, hi])
        if valid.sum() < 64:
            continue
        report[f"contrast_{radius}px"] = float(np.abs(detail[valid]).mean())
        if radius == 1:
            # The STBN tile is 64 pixels wide. Avoid wraparound and ignore
            # constant fields where correlation would be undefined.
            for axis, label in enumerate(("y", "x")):
                d, mask = detail.swapaxes(0, axis), valid.swapaxes(0, axis)
                pairs = mask[:-64] & mask[64:]
                if pairs.sum() < 64:
                    continue
                a, b = d[:-64][pairs], d[64:][pairs]
                if min(a.std(), b.std()) > 1e-8:
                    report[f"repeat_64px_{label}"] = float(np.corrcoef(a, b)[0, 1])
    return report


def _gaussian_kernel_1d(sigma=1.5, radius=5):
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur2d(img, k):
    pad = len(k) // 2
    tmp = np.pad(img, ((0, 0), (pad, pad)), mode="reflect")
    out_x = np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 1, tmp)
    tmp2 = np.pad(out_x, ((pad, pad), (0, 0)), mode="reflect")
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 0, tmp2)


def compute_ssim(img1, img2, mask=None):
    """Luminance SSIM over image or masked cloud region."""
    y1 = srgb_luma(img1).astype(np.float64)
    y2 = srgb_luma(img2).astype(np.float64)
    k = _gaussian_kernel_1d(1.5, 4)
    mu1 = _blur2d(y1, k)
    mu2 = _blur2d(y2, k)
    s1 = np.maximum(_blur2d(y1 * y1, k) - mu1 * mu1, 0.0)
    s2 = np.maximum(_blur2d(y2 * y2, k) - mu2 * mu2, 0.0)
    s12 = _blur2d(y1 * y2, k) - mu1 * mu2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)) / (
        (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
    )
    if mask is not None and mask.sum() > 25:
        return float(ssim_map[mask].mean())
    return float(ssim_map.mean())


# ---------------------------------------------------------------------------
# Oracle 1: Comparison against Volumetric Path Tracer reference
# ---------------------------------------------------------------------------

def eval_vs_path_tracer(rt_srgb, rt_lin, pt_srgb, pt_lin):
    """Compare realtime output against PT reference on cloud-covered pixels."""
    # Cloud mask: pixels with meaningful cloud opacity in PT or RT
    mask = np.maximum(pt_srgb[..., 3], rt_srgb[..., 3]) > 0.15
    solid_mask = np.minimum(pt_srgb[..., 3], rt_srgb[..., 3]) > 0.50
    if mask.sum() < 20:
        mask = np.ones(rt_srgb.shape[:2], dtype=bool)
    if solid_mask.sum() < 20:
        solid_mask = mask

    lab_rt = srgb_to_lab(rt_srgb[..., :3])
    lab_pt = srgb_to_lab(pt_srgb[..., :3])
    de_map = np.linalg.norm(lab_rt - lab_pt, axis=-1)

    de_mean = float(de_map[mask].mean())
    de_p90 = float(np.percentile(de_map[mask], 90))
    ssim = compute_ssim(rt_srgb[..., :3], pt_srgb[..., :3], mask=mask)

    # Linear HDR log-L1 error (scale-aware across dark rain/night and bright day)
    lin_rt = np.maximum(rt_lin[..., :3], 0.0)
    lin_pt = np.maximum(pt_lin[..., :3], 0.0)
    log_l1 = float(np.abs(np.log1p(lin_rt[mask]) - np.log1p(lin_pt[mask])).mean())

    # 3D Contrast ratio (shadow p15 / lit p90) and shadow/base chroma (a*, b*)
    y_rt = srgb_luma(rt_srgb[..., :3])[solid_mask]
    y_pt = srgb_luma(pt_srgb[..., :3])[solid_mask]
    lit_rt = float(np.percentile(y_rt, 92))
    sh_rt = float(np.percentile(y_rt, 18))
    lit_pt = float(np.percentile(y_pt, 92))
    sh_pt = float(np.percentile(y_pt, 18))
    contrast_rt = sh_rt / max(lit_rt, 1e-4)
    contrast_pt = sh_pt / max(lit_pt, 1e-4)
    contrast_err = abs(contrast_rt - contrast_pt)

    # Shadow chromaticity check (bottom 35% of cloud luminance -> catches blue clay & beige base!)
    sh_idx_pt = y_pt <= np.percentile(y_pt, 35)
    sh_idx_rt = y_rt <= np.percentile(y_rt, 35)
    ab_rt = lab_rt[solid_mask][sh_idx_rt, 1:3].mean(axis=0)
    ab_pt = lab_pt[solid_mask][sh_idx_pt, 1:3].mean(axis=0)
    shadow_chroma_err = float(np.linalg.norm(ab_rt - ab_pt))

    return {
        "cloud_coverage_frac": float(mask.mean()),
        "delta_e_mean": de_mean,
        "delta_e_p90": de_p90,
        "ssim": ssim,
        "log_l1": log_l1,
        "lit_luma_rt": lit_rt,
        "shadow_luma_rt": sh_rt,
        "lit_luma_pt": lit_pt,
        "shadow_luma_pt": sh_pt,
        "contrast_ratio_rt": contrast_rt,
        "contrast_ratio_pt": contrast_pt,
        "contrast_err": float(contrast_err),
        "shadow_ab_rt": [float(ab_rt[0]), float(ab_rt[1])],
        "shadow_ab_pt": [float(ab_pt[0]), float(ab_pt[1])],
        "shadow_chroma_err": shadow_chroma_err,
    }


def eval_base_chroma(reports):
    """Compare shadowed cloud bases across the three fixed daytime views.

    The darkest 35% of solid clouds are a proxy for the underside. Negative
    signed differences indicate a shift towards blue relative to clear_near.
    """
    names = ("clear_near", "clear_mid", "clear_horizon")
    b = {name: reports[name]["pt"]["shadow_ab_rt"][1] for name in names}
    shifts = {name: b[name] - b["clear_near"] for name in names[1:]}
    return {"shadow_b": b, "delta_b_from_near": shifts,
            "max_abs_delta_b": max(map(abs, shifts.values()))}


def eval_horizon(img, scene):
    """Coverage just above the geometric horizon, excluding below-ground rays."""
    h, w = img.shape[:2]
    pitch = math.radians(scene["camera"][4])
    half_width = math.tan(math.radians(scene["fov"] * 0.5))
    slope = (h - 2 * np.arange(h) - 1) * half_width / w
    elevation = np.degrees(np.arctan(slope) - pitch)
    band = img[(elevation >= 0) & (elevation < 3)]
    if not band.size:
        raise ValueError("Horizon is outside this view")
    return {"opacity_mean": float(band[..., 3].mean()),
            "open_fraction": float((band[..., 3] < 0.70).mean()),
            "luma_p99": float(np.percentile(srgb_luma(band), 99))}


def fft_penalty(beta):
    excess = max(0.0, beta - 2.5, 2.1 - beta)
    return 1.5 * excess ** 2 + 0.4 * excess


# ---------------------------------------------------------------------------
# Oracle 2: Comparison against 256-step Raymarching Reference
# ---------------------------------------------------------------------------

def eval_vs_high_steps(rt_srgb, ref256_srgb):
    """Measure primary/light raymarching discretization error (rings, bands, radial smears)."""
    mask = np.maximum(ref256_srgb[..., 3], rt_srgb[..., 3]) > 0.08
    if mask.sum() < 20:
        mask = np.ones(rt_srgb.shape[:2], dtype=bool)
    diff = rt_srgb[..., :3] - ref256_srgb[..., :3]
    abs_err = np.linalg.norm(diff, axis=-1) / math.sqrt(3.0)
    rmse = float(np.sqrt(np.mean((diff[mask]) ** 2)))
    p99 = float(np.percentile(abs_err[mask], 99))

    # High-frequency energy of difference image (2D discrete Laplacian catches rings/stepping)
    dy = srgb_luma(rt_srgb[..., :3]) - srgb_luma(ref256_srgb[..., :3])
    lap = (
        -4.0 * dy[1:-1, 1:-1]
        + dy[:-2, 1:-1] + dy[2:, 1:-1] + dy[1:-1, :-2] + dy[1:-1, 2:]
    )
    inner_mask = mask[1:-1, 1:-1]
    hf_ring_rms = float(np.sqrt(np.mean(lap[inner_mask] ** 2))) if inner_mask.sum() > 20 else 0.0

    # Opacity mismatch at edges
    alpha_rmse = float(np.sqrt(np.mean((rt_srgb[mask, 3] - ref256_srgb[mask, 3]) ** 2)))
    return {
        "rmse_step": rmse,
        "p99_step": p99,
        "hf_ring_rms": hf_ring_rms,
        "alpha_rmse": alpha_rmse,
    }


# ---------------------------------------------------------------------------
# Oracle 3a: Close-up Spectral Sharpness (FFT 1/f^beta) & Rain Uniformity
# ---------------------------------------------------------------------------

def eval_fft_sharpness(srgb_img):
    """Compute radially averaged 2D power spectrum slope beta (P(f) ~ f^-beta)
    and high/mid-frequency energy ratio on cloud-bearing pixels.
    Target for the fixed close-up view: [2.1, 2.5].
    """
    h, w, _ = srgb_img.shape
    luma = srgb_luma(srgb_img[..., :3]).astype(np.float64)
    alpha = srgb_img[..., 3].astype(np.float64)

    # Weight signal by cloud alpha so clear-sky gradient does not bias beta
    cloud_mask = alpha > 0.25
    if cloud_mask.sum() < 200:
        return {"fft_beta": 0.0, "hf_mf_ratio": 0.0, "valid": False}

    mean_c = luma[cloud_mask].mean()
    # Smoothly mask signal onto clouds and apply 2D Hann window to avoid boundary ringing
    centered = (luma - mean_c) * np.clip((alpha - 0.10) / 0.40, 0.0, 1.0)
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    win = centered * (wy * wx)

    fft2 = np.fft.fftshift(np.fft.fft2(win))
    psd = np.abs(fft2) ** 2

    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    fy_g, fx_g = np.meshgrid(fy, fx, indexing="ij")
    fr = np.sqrt(fx_g ** 2 + fy_g ** 2)

    # Radial bins from f_min (skipping macro DC/silhouette) to 0.35 Nyquist
    f_min = max(4.0 / min(h, w), 0.03)
    f_max = 0.36
    bins = np.geomspace(f_min, f_max, 24)
    freqs = []
    powers = []
    for i in range(len(bins) - 1):
        sel = (fr >= bins[i]) & (fr < bins[i + 1])
        if sel.sum() >= 6:
            p = float(psd[sel].mean())
            if p > 1e-18:
                freqs.append(math.sqrt(bins[i] * bins[i + 1]))
                powers.append(p)

    if len(freqs) < 6:
        return {"fft_beta": 0.0, "hf_mf_ratio": 0.0, "valid": False}

    log_f = np.log(np.array(freqs))
    log_p = np.log(np.array(powers))
    slope, _ = np.polyfit(log_f, log_p, 1)
    beta = float(-slope)

    mf_sel = (fr >= 0.04) & (fr < 0.12)
    hf_sel = (fr >= 0.14) & (fr < 0.34)
    mf_e = float(psd[mf_sel].mean()) if mf_sel.any() else 1e-12
    hf_e = float(psd[hf_sel].mean()) if hf_sel.any() else 0.0
    hf_mf_ratio = hf_e / max(mf_e, 1e-12)

    return {
        "fft_beta": beta,
        "hf_mf_ratio": float(hf_mf_ratio),
        "valid": True,
    }


def eval_rain_uniformity(srgb_img):
    """Detect bright isolated 'spotlight holes' / patchy cow pattern in rain decks."""
    luma = srgb_luma(srgb_img[..., :3])
    alpha = srgb_img[..., 3]
    mask = alpha > 0.35
    if mask.sum() < 50:
        mask = np.ones_like(alpha, dtype=bool)
    vals = luma[mask]
    p50 = float(np.percentile(vals, 50))
    p90 = float(np.percentile(vals, 90))
    p98 = float(np.percentile(vals, 98))
    p10 = float(np.percentile(vals, 10))
    hole_frac = float((alpha < 0.70).mean())
    return {
        "rain_p10": p10,
        "rain_p50": p50,
        "rain_p90": p90,
        "rain_p98": p98,
        "rain_p98_minus_p50": p98 - p50,
        "rain_hole_frac": hole_frac,
    }


# ---------------------------------------------------------------------------
# Oracle 3b: 3D Column Geometry Analysis (20x20 km grid)
# ---------------------------------------------------------------------------

def eval_geometry_grid(grid):
    """Analyze 128x128 3D column probe: (z_base_norm, z_top_norm, max_density, coverage)."""
    z_base = grid[..., 0]
    z_top = grid[..., 1]
    cov = grid[..., 3]

    occ = z_base >= 0.0
    occ_frac = float(occ.mean())
    if occ.sum() < 32:
        return {
            "occupied_frac": occ_frac,
            "ceiling_clip_frac": 0.0,
            "std_z_top": 0.0,
            "std_z_base": 0.0,
            "top_base_spread_ratio": 0.0,
            "anisotropy": 1.0,
        }

    zb = z_base[occ]
    zt = z_top[occ]
    # Note: z_top is normalized by troposphere_max_depth(). Also check clustering near
    # the 95th percentile (flat tabletop loaf even below max_depth!).
    ceiling_clip_frac = float((zt > 0.94).mean())
    std_top = float(np.std(zt))
    std_base = float(np.std(zb))
    spread_ratio = std_top / max(std_base, 0.008)

    # Check tabletop clustering: fraction of upper-half clouds tightly packed within 0.04 of p95
    p95 = float(np.percentile(zt, 95))
    upper = zt[zt > float(np.percentile(zt, 50))]
    tabletop_frac = float((np.abs(upper - p95) < 0.045).mean()) if len(upper) > 10 else 0.0

    # 2D coverage anisotropy via gradient structure tensor (catches long straight sausages)
    gy, gx = np.gradient(cov.astype(np.float64))
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    tr = jxx + jyy
    det_term = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    lam1 = 0.5 * (tr + det_term)
    lam2 = max(0.5 * (tr - det_term), 1e-12)
    anisotropy = math.sqrt(lam1 / lam2) if tr > 1e-10 else 1.0

    return {
        "occupied_frac": occ_frac,
        "ceiling_clip_frac": ceiling_clip_frac,
        "tabletop_frac": tabletop_frac,
        "z_top_p50": float(np.percentile(zt, 50)),
        "z_top_p95": p95,
        "std_z_top": std_top,
        "std_z_base": std_base,
        "top_base_spread_ratio": float(spread_ratio),
        "anisotropy": float(anisotropy),
    }


# ---------------------------------------------------------------------------
# Combined Multi-Oracle Loss
# ---------------------------------------------------------------------------

def compute_total_loss(scene_reports, geom_clear):
    """Aggregate all 3 oracles into a scalar loss (lower is better) plus breakdown."""
    # Oracle 1: PT lighting & color match across all scenes
    de_list = [r["pt"]["delta_e_mean"] for r in scene_reports.values()]
    de90_list = [r["pt"]["delta_e_p90"] for r in scene_reports.values()]
    ssim_list = [r["pt"]["ssim"] for r in scene_reports.values()]
    logl1_list = [r["pt"]["log_l1"] for r in scene_reports.values()]
    contrast_errs = [r["pt"]["contrast_err"] for r in scene_reports.values()]
    chroma_errs = [r["pt"]["shadow_chroma_err"] for r in scene_reports.values()]

    loss_pt_de = float(np.mean(de_list)) / 10.0 + 0.35 * float(np.mean(de90_list)) / 15.0
    loss_pt_ssim = 3.0 * (1.0 - float(np.mean(ssim_list)))
    loss_pt_log = 2.0 * float(np.mean(logl1_list))
    loss_pt_contrast = 4.0 * float(np.mean(contrast_errs))
    loss_pt_chroma = 0.08 * float(np.mean(chroma_errs))
    loss_oracle1 = loss_pt_de + loss_pt_ssim + loss_pt_log + loss_pt_contrast + loss_pt_chroma

    # Oracle 2: 256-step raymarching fidelity (heavier weight on clear_near & rain_up)
    step_terms = []
    for name, r in scene_reports.items():
        w = 2.0 if name in ("clear_near", "rain_up") else 0.7
        hs = r["high_steps"]
        step_terms.append(w * (25.0 * hs["rmse_step"] + 6.0 * hs["p99_step"] + 18.0 * hs["hf_ring_rms"]))
    loss_oracle2 = float(np.mean(step_terms))

    # Oracle 3: Close-up FFT beta in [2.1, 2.5] + Geometry + Rain uniformity
    loss_fft = 0.0
    if "clear_near" in scene_reports and scene_reports["clear_near"]["fft"]["valid"]:
        beta = scene_reports["clear_near"]["fft"]["fft_beta"]
        loss_fft = fft_penalty(beta)

    loss_geom = 0.0
    if geom_clear is not None:
        clip_excess = max(0.0, geom_clear["ceiling_clip_frac"] - 0.08)
        spread_short = max(0.0, 2.5 - geom_clear["top_base_spread_ratio"])
        aniso_excess = max(0.0, geom_clear["anisotropy"] - 1.35)
        tabletop_excess = max(0.0, geom_clear.get("tabletop_frac", 0.0) - 0.30)
        loss_geom = (
            6.0 * clip_excess
            + 0.35 * spread_short
            + 0.8 * aniso_excess
            + 1.5 * tabletop_excess
        )

    loss_rain = 0.0
    if "rain_up" in scene_reports and "rain_uniformity" in scene_reports["rain_up"]:
        ru = scene_reports["rain_up"]["rain_uniformity"]
        spread_excess = max(0.0, ru["rain_p98_minus_p50"] - 0.18)
        hole_excess = max(0.0, ru["rain_hole_frac"] - 0.05)
        loss_rain = 6.0 * spread_excess + 3.0 * hole_excess

    loss_oracle3 = loss_fft + loss_geom + loss_rain
    total = loss_oracle1 + loss_oracle2 + loss_oracle3

    return {
        "total": float(total),
        "oracle1_pt": float(loss_oracle1),
        "oracle2_steps": float(loss_oracle2),
        "oracle3_fft_geom": float(loss_oracle3),
        "detail": {
            "pt_de_mean": float(np.mean(de_list)),
            "pt_de_p90": float(np.mean(de90_list)),
            "pt_ssim_mean": float(np.mean(ssim_list)),
            "pt_log_l1_mean": float(np.mean(logl1_list)),
            "pt_contrast_err_mean": float(np.mean(contrast_errs)),
            "pt_chroma_err_mean": float(np.mean(chroma_errs)),
            "step_rmse_mean": float(np.mean([r["high_steps"]["rmse_step"] for r in scene_reports.values()])),
            "step_rain_rmse": float(scene_reports["rain_up"]["high_steps"]["rmse_step"]) if "rain_up" in scene_reports else 0.0,
            "fft_beta": float(scene_reports["clear_near"]["fft"]["fft_beta"]) if "clear_near" in scene_reports else 0.0,
            "loss_fft": float(loss_fft),
            "loss_geom": float(loss_geom),
            "loss_rain": float(loss_rain),
        },
    }

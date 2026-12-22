"""Automated multi-oracle cloud parameter optimizer for Photon PT/RT.

Compiles a single parameterized GPU compute shader (zero GLSL recompile per
iteration!) and minimizes the 3-oracle objective across all eight canonical scenes:
  - Group C: Close-up detail/sharpness & extinction -> FFT beta in [2.1, 2.5] + 3D geometry
  - Group A: Multi-scattering, ambient, ground bounce, sunset, rain -> Path Tracer GT
  - Group B: Adaptive raymarching & light-march curve -> 256-step reference

Usage:
  PHOTON_GPU=1 "$HOME/.cache/photon-offline/bin/python" tools/cloud_eval/optimize.py --phase all
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "offline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import clouds as clouds_suite
from runtime import Renderer
from scenes import EVAL_SCENES
from eval import EVAL_DEFINES, load_or_render_pt, render_mode_all
from metrics import (
    eval_vs_path_tracer,
    eval_base_chroma,
    fft_penalty,
    eval_vs_high_steps,
    eval_fft_sharpness,
    eval_rain_uniformity,
    eval_geometry_grid,
    compute_total_loss,
)

EVAL_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Parameter specifications: (uniform_name, default, low, high, group)
# ---------------------------------------------------------------------------

PARAM_SPECS = [
    # Group A: Lighting & Color -> fit to Path Tracer GT
    ("opt_wren_a",          0.36,  0.34, 0.68, "A"),
    ("opt_wren_b",          0.7,  0.40, 0.72, "A"),
    ("opt_ms_w",            0.44,  0.40, 1.45, "A"),
    ("opt_diff_w",          1.05,  0.60, 2.80, "A"),
    ("opt_diff_k",          0.055, 0.05, 0.24, "A"),
    ("opt_rain_albedo",     0.996, 0.960, 0.9995, "A"),
    ("opt_powder_str",      0.28,  0.00, 0.35, "A"),
    ("opt_sunset_handoff",  0.16,  0.14, 0.65, "A"),
    ("opt_sunset_fill",     0.14,  0.10, 0.85, "A"),
    ("opt_sky_scale_clear", 0.9,  0.50, 1.45, "A"),
    ("opt_sky_scale_rain",  1.55,  0.50, 1.75, "A"),
    ("opt_sky_top_sat",     0.72,  0.25, 0.72, "A"),
    ("opt_sky_bot_sat",     0.54,  0.35, 0.58, "A"),
    ("opt_inter_cloud",     0.012, 0.00, 0.09, "A"),
    ("opt_gnd_sun",         0.07, 0.02, 0.075, "A"),
    ("opt_base_dark_rain",  0.8,  0.42, 1.00, "A"),

    # Group B: Raymarching & light-march distribution -> fit to 256-step Ref
    ("opt_target_fine_base", 15.0,  8.5, 18.0, "B"),
    ("opt_fine_grow_skin",   1.055, 1.02, 1.09, "B"),
    ("opt_fine_grow_deep",   1.24,  1.06, 1.26, "B"),
    ("opt_light_span_clear", 0.133,  0.05, 0.18, "B"),
    ("opt_light_span_rain",  0.13,  0.08, 0.26, "B"),
    ("opt_light_growth",     2.2,  1.90, 3.40, "B"),
    ("opt_overhead_rem_w",   0.26,  0.08, 0.50, "B"),

    # Group C: Close-up detail, dome crispness & optical extinction -> FFT beta + Geom
    ("opt_ext_clear",        0.055, 0.048, 0.064, "C"),
    ("opt_ext_rain",         0.050, 0.044, 0.062, "C"),
    ("opt_fine_w",           0.56,  0.35, 0.85, "C"),
    ("opt_hf_w",             0.74,  0.30, 0.95, "C"),
    ("opt_billow_dome",      0.58,  0.35, 0.85, "C"),
    ("opt_dome_ramp",        0.12,  0.06, 0.28, "C"),
    ("opt_base_ramp_mul",    1.00,  0.70, 1.35, "C"),
]

DEFAULTS = {name: default for name, default, _, _, _ in PARAM_SPECS}
BOUNDS = {name: (lo, hi) for name, _, lo, hi, _ in PARAM_SPECS}
GROUPS = {g: [name for name, _, _, _, grp in PARAM_SPECS if grp == g] for g in ("A", "B", "C")}


def _sub_once(src, pattern, repl, label):
    out, n = re.subn(pattern, repl, src, count=1)
    if n != 1:
        raise RuntimeError(f"Parameterized patch failed for {label} (matched {n})")
    return out


def _sub_all(src, pattern, repl, label, expected=2):
    out, n = re.subn(pattern, repl, src)
    if n != expected:
        raise RuntimeError(f"Parameterized patch failed for {label} (matched {n}, expected {expected})")
    return out


def patch_clouds_for_opt(clouds_src):
    """Inject uniform float opt_* overrides into resolved clouds.glsl in memory."""
    # Match names, never last run's numerical values.
    s = clouds_src
    for name in GROUPS["A"] + GROUPS["B"]:
        symbol = "cloud_" + name.removeprefix("opt_")
        decl = rf"const float {symbol} = [0-9.e+-]+;"
        if not re.search(decl, s):
            raise RuntimeError(f"Missing GLSL parameter {symbol}")
        s = re.sub(decl, f"uniform float {name};", s)
        s = re.sub(rf"\b{symbol}\b", name, s)
    s = "".join(f"uniform float {k};\n" for k in GROUPS["C"]) + s

    # --- Group C: detail, dome crispness, extinction ---
    s = _sub_once(s, r"float extinction = clouds_params\.optics\.x;",
                  "float extinction = clouds_params.optics.x * (mix(opt_ext_clear, opt_ext_rain, clouds_params.low_shape.z) / mix(0.055, 0.050, clouds_params.low_shape.z));",
                  "opt_ext")
    s = _sub_once(s, r"billow_n = mix\(billow_n, mix\(billow_n, fine_n, 0\.56\), detail_weight\);",
                  "billow_n = mix(billow_n, mix(billow_n, fine_n, opt_fine_w), detail_weight);", "opt_fine_w")
    s = _sub_once(s, r"billow_n = mix\(billow_n, mix\(billow_n, hf_n, 0\.74\), close_w\);",
                  "billow_n = mix(billow_n, mix(billow_n, hf_n, opt_hf_w), close_w);", "opt_hf_w")
    s = _sub_all(s, r"billow_n \* mix\(0\.38, 0\.58, dome_crisp\)",
                 "billow_n * mix(0.38, opt_billow_dome, dome_crisp)", "opt_billow_dome", expected=2)
    s = _sub_all(s, r"float edge_ramp = mix\(mix\(0\.26, 0\.48, edge_soft\), 0\.12, dome_crisp\);",
                 "float edge_ramp = mix(mix(0.26, 0.48, edge_soft) * opt_base_ramp_mul, opt_dome_ramp, dome_crisp);",
                 "opt_dome_ramp", expected=2)

    return s


# ---------------------------------------------------------------------------
# Fast Coordinate Pattern + Adaptive Nelder-Mead / Random-Restart Optimizer
# ---------------------------------------------------------------------------

def clamp_params(params):
    out = dict(params)
    for k, (lo, hi) in BOUNDS.items():
        if k in out:
            out[k] = float(np.clip(out[k], lo, hi))
    # Enforce energy conservation a <= b
    if out["opt_wren_a"] > out["opt_wren_b"]:
        out["opt_wren_a"] = out["opt_wren_b"]
    return out


def optimize_subset(eval_fn, base_params, active_keys, budget, rng, label=""):
    """Derivative-free black-box optimizer (LHS warm exploration + adaptive
    coordinate-pattern search with golden-section shrink). Deterministic,
    no scipy required, handles box constraints cleanly."""
    best_p = clamp_params(base_params)
    best_loss, best_info = eval_fn(best_p)
    history = [(0, best_loss, dict(best_p))]
    evals = 1
    print(f"[OPT-{label}] init loss={best_loss:.4f} ({best_info})", flush=True)

    # 1. Perturbed exploration around current point + broad Latin-style probes
    n_explore = max(8, min(budget // 4, len(active_keys) * 3))
    for k in range(n_explore):
        if evals >= budget:
            break
        cand = dict(best_p)
        # Alternate local gaussian perturbations and wider box exploration
        scale = 0.25 if (k % 2 == 0) else 0.45
        for key in active_keys:
            lo, hi = BOUNDS[key]
            span = hi - lo
            if k % 3 == 2:
                cand[key] = lo + rng.random() * span
            else:
                cand[key] = best_p[key] + rng.normal(0.0, scale * span)
        cand = clamp_params(cand)
        loss, info = eval_fn(cand)
        evals += 1
        if loss < best_loss:
            best_loss, best_p, best_info = loss, cand, info
            history.append((evals, best_loss, dict(best_p)))
            print(f"[OPT-{label}] eval {evals:3d} (explore) -> NEW BEST loss={best_loss:.4f} ({info})", flush=True)

    # 2. Adaptive coordinate-pattern search + joint momentum steps
    step_frac = {k: 0.24 for k in active_keys}
    min_frac = 0.015
    while evals < budget:
        improved_round = False
        prev_best = dict(best_p)
        order = list(active_keys)
        rng.shuffle(order)

        for key in order:
            if evals >= budget:
                break
            lo, hi = BOUNDS[key]
            delta = (hi - lo) * step_frac[key]
            if delta < 1e-6:
                continue

            improved_axis = False
            for sign in (+1.0, -1.0):
                if evals >= budget:
                    break
                cand = dict(best_p)
                cand[key] = best_p[key] + sign * delta
                cand = clamp_params(cand)
                if abs(cand[key] - best_p[key]) < 1e-7:
                    continue
                loss, info = eval_fn(cand)
                evals += 1
                if loss < best_loss - 1e-5:
                    best_loss, best_p, best_info = loss, cand, info
                    improved_axis = True
                    improved_round = True
                    history.append((evals, best_loss, dict(best_p)))
                    print(f"[OPT-{label}] eval {evals:3d} ({key}={best_p[key]:.4f}) -> NEW BEST loss={best_loss:.4f} ({info})", flush=True)
                    # Opportunistic momentum step along the winning direction
                    if evals < budget:
                        cand2 = dict(best_p)
                        cand2[key] = best_p[key] + sign * delta * 1.25
                        cand2 = clamp_params(cand2)
                        if abs(cand2[key] - best_p[key]) > 1e-7:
                            l2, i2 = eval_fn(cand2)
                            evals += 1
                            if l2 < best_loss - 1e-5:
                                best_loss, best_p, best_info = l2, cand2, i2
                                history.append((evals, best_loss, dict(best_p)))
                                print(f"[OPT-{label}] eval {evals:3d} ({key}={best_p[key]:.4f} accel) -> NEW BEST loss={best_loss:.4f} ({i2})", flush=True)
                    break
            if not improved_axis:
                step_frac[key] *= 0.58

        # Pattern move along combined round displacement (Hooke-Jeeves)
        if improved_round and evals < budget:
            cand = dict(best_p)
            moved = False
            for key in active_keys:
                d = best_p[key] - prev_best[key]
                if abs(d) > 1e-7:
                    cand[key] = best_p[key] + 0.85 * d
                    moved = True
            if moved:
                cand = clamp_params(cand)
                loss, info = eval_fn(cand)
                evals += 1
                if loss < best_loss - 1e-5:
                    best_loss, best_p, best_info = loss, cand, info
                    history.append((evals, best_loss, dict(best_p)))
                    print(f"[OPT-{label}] eval {evals:3d} (pattern) -> NEW BEST loss={best_loss:.4f} ({info})", flush=True)

        if max(step_frac.values()) < min_frac:
            break

    print(f"[OPT-{label}] finished after {evals} evals, best loss={best_loss:.4f} ({best_info})", flush=True)
    return best_p, best_loss, history


# ---------------------------------------------------------------------------
# Persistent GPU Evaluator (compiles shader ONCE!)
# ---------------------------------------------------------------------------

class FastEvaluator:
    def __init__(self, size=(320, 180), rt_spp=8, pt_data=None, hs_data=None):
        self.size = list(size)
        self.rt_spp = rt_spp
        self.pt_data = pt_data
        self.hs_data = hs_data
        src = clouds_suite.source(EVAL_DEFINES, mode="realtime", clouds_patch=patch_clouds_for_opt)
        self.renderer = Renderer(src)
        self.driver = clouds_suite.Suite(self.renderer)
        self.scenes = [dict(s, size=self.size, samples=rt_spp) for s in EVAL_SCENES]

    def close(self):
        self.renderer.close()

    def eval_group_c(self, params):
        """Fast eval of Group C (detail/sharpness/extinction) on clear_near + rain_up + 3D geom."""
        # Render clear_near, clear_mid, rain_up
        near_sc = self.scenes[0]
        mid_sc = self.scenes[1]
        rain_sc = self.scenes[4]
        near_srgb, _ = self.driver.render(near_sc, mode="realtime", return_linear=True, extra_uniforms=params)
        rain_srgb, _ = self.driver.render(rain_sc, mode="realtime", return_linear=True, extra_uniforms=params)
        geom_grid = self.driver.sample_geometry_grid(mid_sc, grid_size=96, extent_m=20000.0, extra_uniforms=params)

        fft_near = eval_fft_sharpness(near_srgb)
        ru = eval_rain_uniformity(rain_srgb)
        gm = eval_geometry_grid(geom_grid)

        beta = fft_near["fft_beta"]
        loss_fft = fft_penalty(beta)

        # Keep close-up cloud opacity healthy (don't erode away the cloud!)
        op = float(near_srgb[..., 3].mean())
        loss_op = 8.0 * max(0.0, 0.42 - op) ** 2 + 8.0 * max(0.0, op - 0.65) ** 2

        # Keep extinction in realistic physical cumulus/rain range & preserve geometry
        loss_geom = (
            6.0 * max(0.0, gm["ceiling_clip_frac"] - 0.08)
            + 0.35 * max(0.0, 2.5 - gm["top_base_spread_ratio"])
            + 1.5 * max(0.0, gm.get("tabletop_frac", 0.0) - 0.30)
        )
        loss_rain = 6.0 * max(0.0, ru["rain_p98_minus_p50"] - 0.18) + 3.0 * max(0.0, ru["rain_hole_frac"] - 0.05)
        total = loss_fft + loss_op + loss_geom + loss_rain
        info = f"beta={beta:.2f} op={op:.2f} spread={gm['top_base_spread_ratio']:.2f} rain_u={ru['rain_p98_minus_p50']:.3f}"
        return float(total), info

    def eval_group_a(self, params):
        """Evaluate lighting & color across all scenes against locked PT GT."""
        scene_reports = {}
        for s in self.scenes:
            name = s["name"]
            rt_srgb, rt_lin = self.driver.render(s, mode="realtime", return_linear=True, extra_uniforms=params)
            pt_srgb, pt_lin = self.pt_data[name]
            pt_m = eval_vs_path_tracer(rt_srgb, rt_lin, pt_srgb, pt_lin)
            scene_reports[name] = {
                "pt": pt_m,
                "high_steps": {"rmse_step": 0.0, "p99_step": 0.0, "hf_ring_rms": 0.0},
                "fft": {"fft_beta": 2.1, "valid": False},
            }
        loss_d = compute_total_loss(scene_reports, None)
        d = loss_d["detail"]
        # Compare all three daytime views with a common exposure.
        cm = scene_reports["clear_mid"]["pt"]
        cn = scene_reports["clear_near"]["pt"]
        ru_pt = scene_reports["rain_up"]["pt"]
        chroma = eval_base_chroma(scene_reports)
        beige_pen = 0.15 * max(0.0, cn["shadow_ab_rt"][1])
        blue_pen = 0.045 * max(0.0, chroma["max_abs_delta_b"] - 3.0)
        total = loss_d["oracle1_pt"] + beige_pen + blue_pen
        info = (
            f"dE={d['pt_de_mean']:.2f} SSIM={d['pt_ssim_mean']:.3f} "
            f"cont={cm['contrast_ratio_rt']:.2f}/{cm['contrast_ratio_pt']:.2f} "
            f"rain_dE={ru_pt['delta_e_mean']:.1f} b*={cn['shadow_ab_rt'][1]:.1f}"
        )
        return float(total), info

    def eval_group_b(self, params):
        """Evaluate raymarching & light-march fidelity vs 256-step Ref across all scenes."""
        step_terms = []
        rmses = {}
        for s in self.scenes:
            name = s["name"]
            rt_srgb, _ = self.driver.render(s, mode="realtime", return_linear=True, extra_uniforms=params)
            hs_srgb, _ = self.hs_data[name]
            hs_m = eval_vs_high_steps(rt_srgb, hs_srgb)
            w = 2.0 if name in ("clear_near", "rain_up") else 0.8
            step_terms.append(w * (25.0 * hs_m["rmse_step"] + 6.0 * hs_m["p99_step"] + 18.0 * hs_m["hf_ring_rms"]))
            rmses[name] = hs_m["rmse_step"]
        total = float(np.mean(step_terms))
        info = f"mean={np.mean(list(rmses.values())):.4f} near={rmses['clear_near']:.4f} rain={rmses['rain_up']:.4f} sun={rmses['sunset']:.4f}"
        return total, info


def main():
    os.environ["PHOTON_GPU"] = "1"
    os.environ.setdefault("NO_INJECT", "shadowtex0")

    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["C", "AB", "all"], default="AB")
    p.add_argument("--size", type=int, nargs=2, default=[320, 180])
    p.add_argument("--pt-spp", type=int, default=384)
    p.add_argument("--rt-spp", type=int, default=8)
    p.add_argument("--budget-a", type=int, default=160)
    p.add_argument("--budget-b", type=int, default=65)
    p.add_argument("--budget-polish", type=int, default=35)
    p.add_argument("--budget-c", type=int, default=55)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    params_path = EVAL_DIR / "best_params.json"
    params = dict(DEFAULTS)
    if params_path.is_file() and args.phase == "AB":
        saved = json.loads(params_path.read_text())
        params.update({k: v for k, v in saved.items() if k in params})

    if args.phase in ("C", "all"):
        print("=== PHASE C: Optimizing close-up detail, dome crispness & extinction ===", flush=True)
        ev = FastEvaluator(size=args.size, rt_spp=args.rt_spp)
        try:
            params, loss_c, hist_c = optimize_subset(
                ev.eval_group_c, params, GROUPS["C"], args.budget_c, rng, label="C"
            )
        finally:
            ev.close()
        params_path.write_text(json.dumps(params, indent=2) + "\n")
        print("Saved Group C params to", params_path, flush=True)
        if args.phase == "C":
            return

    # Phase AB: Load/render PT GT (using current GLSL geometry!) and optimize Group A & Group B
    t0 = time.perf_counter()
    pt_data, cache_key = load_or_render_pt(EVAL_SCENES, tuple(args.size), args.pt_spp, force=False)
    print(f"=== PHASE A: Optimizing lighting & color vs Path Tracer GT ({args.budget_a} evals) ===", flush=True)
    ev = FastEvaluator(size=args.size, rt_spp=args.rt_spp, pt_data=pt_data)
    try:
        params, loss_a, hist_a = optimize_subset(
            ev.eval_group_a, params, GROUPS["A"], args.budget_a, rng, label="A"
        )
    finally:
        ev.close()

    # Now render 256-step Reference with the winning Group A lighting params so Group B isolates pure raymarch error!
    print(f"=== Rendering 256-step Ref with optimized lighting for Phase B ===", flush=True)
    hs_data, _ = render_mode_all(
        EVAL_SCENES, tuple(args.size), samples=4, mode="high-steps",
        clouds_patch=patch_clouds_for_opt, extra_uniforms=params, sample_geom=False
    )

    print(f"=== PHASE B: Optimizing adaptive raymarch & light-march vs 256-step Ref ({args.budget_b} evals) ===", flush=True)
    ev_b = FastEvaluator(size=args.size, rt_spp=args.rt_spp, pt_data=pt_data, hs_data=hs_data)
    try:
        params, loss_b, hist_b = optimize_subset(
            ev_b.eval_group_b, params, GROUPS["B"], args.budget_b, rng, label="B"
        )
        # Quick polish pass on Group A with new Group B march steps
        print(f"=== PHASE A-POLISH: Re-polishing lighting with new march steps ({args.budget_polish} evals) ===", flush=True)
        params, loss_a2, hist_a2 = optimize_subset(
            ev_b.eval_group_a, params, GROUPS["A"], args.budget_polish, rng, label="A2"
        )
    finally:
        ev_b.close()

    dt = time.perf_counter() - t0
    params_path.write_text(json.dumps(params, indent=2) + "\n")
    summary = {
        "elapsed_s": dt,
        "budgets": [args.budget_a, args.budget_b, args.budget_polish],
        "pt_cache_key": cache_key,
        "loss_a": loss_a,
        "loss_b": loss_b,
        "loss_a_polish": loss_a2,
        "best_params": params,
    }
    (EVAL_DIR / "optimize_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nOptimization finished in {dt:.1f}s! Best params saved to {params_path}", flush=True)
    for k, v in params.items():
        if abs(v - DEFAULTS[k]) > 1e-5:
            print(f"  {k:22s}: {DEFAULTS[k]:.4f} -> {v:.4f}")


if __name__ == "__main__":
    main()

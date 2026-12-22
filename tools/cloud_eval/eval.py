"""3-Oracle Cloud Evaluation Harness for Photon PT/RT.

Usage:
  PHOTON_GPU=1 "$HOME/.cache/photon-offline/bin/python" tools/cloud_eval/eval.py \
      --tag baseline --size 320 180 --pt-spp 256
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "offline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import clouds as clouds_suite
from runtime import Renderer, SHADERS, write_png
from scenes import EVAL_SCENES
from metrics import (
    eval_vs_path_tracer,
    eval_base_chroma,
    eval_base_texture,
    eval_horizon,
    eval_vs_high_steps,
    eval_fft_sharpness,
    eval_rain_uniformity,
    eval_geometry_grid,
    compute_total_loss,
)
from contact_sheet import save_contact_sheet

EVAL_DIR = Path(__file__).resolve().parent
CACHE_DIR = EVAL_DIR / "cache_pt"

# Disable cirrus/altocumulus during volumetric cloud evaluation so PT, 256-step,
# and realtime compare the exact same tropospheric volumetric cloud layer.
EVAL_DEFINES = ["!CLOUDS_CIRRUS", "!CLOUDS_NOCTILUCENT"]


def geometry_cache_key(size, pt_spp, scenes):
    """Hash resolved PT code, inputs and textures, excluding RT-only tuning."""
    h = hashlib.sha256()
    src = clouds_suite.source(EVAL_DEFINES, mode="pt-reference")
    # Only these named lighting/march constants are varied during AB polish.
    common = (SHADERS / "include/sky/clouds/common.glsl").read_text()
    for decl in re.findall(r"const float cloud_\w+ = [0-9.e+-]+;", common):
        src = src.replace(decl, decl.split("=")[0])
    h.update(src.encode())
    h.update((ROOT / "tools/offline/clouds.py").read_bytes())
    for name in ("noise.png", "cloud_shape.dat", "cloud_detail.dat", "atmosphere/scattering.dat"):
        h.update((SHADERS / "image" / name).read_bytes())
    h.update(json.dumps({"size": list(size), "pt_spp": pt_spp, "scenes": scenes}, sort_keys=True).encode())
    return h.hexdigest()[:16]


def load_or_render_pt(scenes, size, pt_spp, force=False):
    """Return dict[scene_name] -> (srgb HxWx4, linear HxWx4) from cache or GPU PT."""
    key = geometry_cache_key(size, pt_spp, scenes)
    cdir = CACHE_DIR / key
    cdir.mkdir(parents=True, exist_ok=True)
    results = {}
    missing = [
        s for s in scenes
        if force or not (cdir / f"{s['name']}.npz").is_file()
    ]
    if missing:
        print(f"[PT] Rendering {len(missing)}/{len(scenes)} scenes at {size[0]}x{size[1]} @ {pt_spp} SPP (cache={key})...", flush=True)
        src = clouds_suite.source(EVAL_DEFINES, mode="pt-reference")
        renderer = Renderer(src)
        print(f"[PT] Renderer: {renderer.name}", flush=True)
        try:
            driver = clouds_suite.Suite(renderer)
            for s in missing:
                t0 = time.perf_counter()
                scene_spp = max(pt_spp, 512) if s["name"] in ("rain_up", "rain_horizon") else pt_spp
                sc = dict(s, size=list(size), samples=scene_spp)
                srgb, lin = driver.render(sc, mode="pt-reference", return_linear=True, batch_spp=4)
                dt = time.perf_counter() - t0
                np.savez_compressed(
                    cdir / f"{s['name']}.npz",
                    srgb=srgb.astype(np.float32),
                    linear=lin.astype(np.float32),
                )
                rgb_u8 = np.rint(srgb[..., :3].clip(0, 1) * 255).astype(np.uint8)
                write_png(cdir / f"{s['name']}.png", rgb_u8)
                print(f"[PT]   {s['name']:14s} done in {dt:.2f}s (opacity={srgb[...,3].mean():.3f})", flush=True)
        finally:
            renderer.close()
    else:
        print(f"[PT] Loaded cached Path Tracer references ({key})", flush=True)

    for s in scenes:
        d = np.load(cdir / f"{s['name']}.npz")
        results[s["name"]] = (d["srgb"], d["linear"])
    return results, key


def render_mode_all(scenes, size, samples, mode="realtime", clouds_patch=None, extra_uniforms=None, sample_geom=False):
    src = clouds_suite.source(EVAL_DEFINES, mode=mode, clouds_patch=clouds_patch)
    renderer = Renderer(src)
    out = {}
    geom = None
    try:
        driver = clouds_suite.Suite(renderer)
        for s in scenes:
            if s["name"] == "fly_at_base":
                clouds_suite.set_camera(renderer, s)
                clouds_suite.set_weather(renderer, s)
                shell, _, scale, _ = renderer.dispatch(1, stage_id=8)[0]
                if abs((shell - s["camera"][1]) * scale - 40.0) > 0.5:
                    raise ValueError("Update fly_at_base for the current weather and cloud scale")

            sc = dict(s, size=list(size), samples=samples)
            srgb, lin = driver.render(sc, mode=mode, return_linear=True, extra_uniforms=extra_uniforms)
            out[s["name"]] = (srgb, lin)
        if sample_geom:
            clear_sc = next(s for s in scenes if s["name"] == "clear_mid")
            geom = driver.sample_geometry_grid(
                dict(clear_sc, size=list(size), samples=1),
                grid_size=128,
                extent_m=20000.0,
                extra_uniforms=extra_uniforms,
            )
    finally:
        renderer.close()
    return out, geom


def run_eval(tag="current", size=(320, 180), pt_spp=256, rt_spp=16, hs_spp=4, force_pt=False):
    os.environ["PHOTON_GPU"] = "1"
    os.environ.setdefault("NO_INJECT", "shadowtex0")

    pt_data, cache_key = load_or_render_pt(EVAL_SCENES, size, pt_spp, force=force_pt)

    t0 = time.perf_counter()
    hs_data, _ = render_mode_all(EVAL_SCENES, size, hs_spp, mode="high-steps", sample_geom=False)
    t_hs = time.perf_counter() - t0
    print(f"[256-step] Rendered {len(EVAL_SCENES)} scenes in {t_hs:.2f}s", flush=True)

    t0 = time.perf_counter()
    rt_data, geom_grid = render_mode_all(EVAL_SCENES, size, rt_spp, mode="realtime", sample_geom=True)
    t_rt = time.perf_counter() - t0
    print(f"[Realtime] Rendered {len(EVAL_SCENES)} scenes + 3D geometry grid in {t_rt:.2f}s", flush=True)

    geom_metrics = eval_geometry_grid(geom_grid)
    scene_reports = {}
    sheet_rows = []
    for s in EVAL_SCENES:
        name = s["name"]
        pt_srgb, pt_lin = pt_data[name]
        hs_srgb, _ = hs_data[name]
        rt_srgb, rt_lin = rt_data[name]

        pt_m = eval_vs_path_tracer(rt_srgb, rt_lin, pt_srgb, pt_lin)
        hs_m = eval_vs_high_steps(rt_srgb, hs_srgb)
        fft_m = eval_fft_sharpness(rt_srgb)
        rep = {"pt": pt_m, "high_steps": hs_m, "fft": fft_m}
        rep["base_texture"] = eval_base_texture(rt_srgb)
        if name == "rain_up":
            rep["rain_uniformity"] = eval_rain_uniformity(rt_srgb)
        if name == "rain_horizon":
            rep["horizon"] = eval_horizon(rt_srgb, s)
        rep["pt_spp"] = max(pt_spp, 512) if name in ("rain_up", "rain_horizon") else pt_spp
        scene_reports[name] = rep

        extra = f"BETA={fft_m['fft_beta']:.2f}" if name == "clear_near" else (
            f"P98-50={rep['rain_uniformity']['rain_p98_minus_p50']:.2f}" if name == "rain_up"
            else f"CONT={pt_m['contrast_ratio_rt']:.2f}/{pt_m['contrast_ratio_pt']:.2f}"
        )
        label = (
            f"{name} | DE={pt_m['delta_e_mean']:.2f} SSIM={pt_m['ssim']:.3f} "
            f"STEP={hs_m['rmse_step']:.4f} {extra}"
        )
        sheet_rows.append({
            "name": name,
            "pt_rgb": pt_srgb[..., :3],
            "hs_rgb": hs_srgb[..., :3],
            "rt_rgb": rt_srgb[..., :3],
            "label": label,
        })

    loss = compute_total_loss(scene_reports, geom_metrics)
    report = {
        "tag": tag,
        "size": list(size),
        "pt_spp": pt_spp,
        "rt_spp": rt_spp,
        "hs_spp": hs_spp,
        "pt_cache_key": cache_key,
        "loss": loss,
        "geometry_clear": geom_metrics,
        "base_chroma": eval_base_chroma(scene_reports),
        "scenes": scene_reports,
    }

    metrics_path = EVAL_DIR / f"{tag}_metrics.json"
    sheet_path = EVAL_DIR / f"{tag}_contact_sheet.png"
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    save_contact_sheet(
        sheet_path,
        sheet_rows,
        header_text=f"TAG={tag} LOSS={loss['total']:.3f} PT={loss['oracle1_pt']:.3f} STEP={loss['oracle2_steps']:.3f} GEOM={loss['oracle3_fft_geom']:.3f}",
    )
    # Also refresh canonical contact_sheet.png
    save_contact_sheet(
        EVAL_DIR / "contact_sheet.png",
        sheet_rows,
        header_text=f"TAG={tag} LOSS={loss['total']:.3f} PT={loss['oracle1_pt']:.3f} STEP={loss['oracle2_steps']:.3f} GEOM={loss['oracle3_fft_geom']:.3f}",
    )

    print("\n=== SUMMARY (" + tag + ") ===")
    print(f"Total Loss: {loss['total']:.4f}  (Oracle1 PT: {loss['oracle1_pt']:.4f}, Oracle2 Steps: {loss['oracle2_steps']:.4f}, Oracle3 FFT+Geom: {loss['oracle3_fft_geom']:.4f})")
    print(f"  PT Mean dE={loss['detail']['pt_de_mean']:.2f}, p90 dE={loss['detail']['pt_de_p90']:.2f}, SSIM={loss['detail']['pt_ssim_mean']:.4f}, logL1={loss['detail']['pt_log_l1_mean']:.4f}")
    print(f"  Contrast err={loss['detail']['pt_contrast_err_mean']:.3f}, Shadow chroma err={loss['detail']['pt_chroma_err_mean']:.2f}")
    print(f"  256-step RMSE mean={loss['detail']['step_rmse_mean']:.4f}, rain_up={loss['detail']['step_rain_rmse']:.4f}")
    print(f"  Close-up FFT beta={loss['detail']['fft_beta']:.3f} (target 2.1..2.5)")
    print(f"  3D Geom: ceiling_clip={geom_metrics['ceiling_clip_frac']*100:.1f}% (<8%), tabletop={geom_metrics['tabletop_frac']*100:.1f}%, spread_ratio={geom_metrics['top_base_spread_ratio']:.2f} (>2.5), aniso={geom_metrics['anisotropy']:.2f}")
    if "rain_up" in scene_reports:
        ru = scene_reports["rain_up"]["rain_uniformity"]
        print(f"  Rain uniformity: p98-p50={ru['rain_p98_minus_p50']:.3f} (<0.18), holes={ru['rain_hole_frac']*100:.1f}%")
    print(f"Saved: {metrics_path} and {sheet_path}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="baseline")
    p.add_argument("--size", type=int, nargs=2, default=[320, 180])
    p.add_argument("--pt-spp", type=int, default=256)
    p.add_argument("--rt-spp", type=int, default=16)
    p.add_argument("--hs-spp", type=int, default=4)
    p.add_argument("--force-pt", action="store_true")
    args = p.parse_args()
    run_eval(
        tag=args.tag,
        size=tuple(args.size),
        pt_spp=args.pt_spp,
        rt_spp=args.rt_spp,
        hs_spp=args.hs_spp,
        force_pt=args.force_pt,
    )


if __name__ == "__main__":
    main()

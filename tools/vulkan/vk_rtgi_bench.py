#!/usr/bin/env python3
"""Controlled live Vulkan A/B benchmark for RTGI (ReSTIR GI vs STBN multi-ray)."""

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time
from statistics import median

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))
from viewfinder_benchmark import Viewfinder  # noqa: E402
from vk_bench_profiles import load_profiles  # noqa: E402
from vk_diag import gpu_telemetry  # noqa: E402
from vk_stats import count_spirv_hazards, ensure_radv_stats, parse_radv_stats  # noqa: E402


def dump_raw(vf: Viewfinder, name: str, dtype, channels: int = 4):
    res = vf.tool("dump_texture", name=name, format="raw")
    path = pathlib.Path(res["path"])
    w = int(res["width"])
    h = int(res["height"])
    arr = np.frombuffer(path.read_bytes(), dtype=dtype).reshape(h, w, channels)
    return arr, res


def aco_stats(vf: Viewfinder, radv_bin: pathlib.Path, prog: str = "deferred1_a"):
    tmp_dir = pathlib.Path(tempfile.gettempdir()) / "photon_vk_spv"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    res = vf.tool("dump_program_binary", name=prog, stage="compute")
    spv_path = pathlib.Path(res["path"])
    opt_spv = tmp_dir / f"{prog}_opt.spv"
    subprocess.run(["spirv-opt", "-O", str(spv_path), "-o", str(opt_spv)], check=True)
    out = subprocess.run(
        [str(radv_bin), "--compute", str(opt_spv)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    st = parse_radv_stats(out)
    farr, uphi = count_spirv_hazards(opt_spv)
    return {
        "vgpr": int(st.get("VGPRs", 0)),
        "waves": int(st.get("Max Waves", 0)),
        "scratch": int(st.get("Scratch size", 0)),
        "spv": int(st.get("Spilled VGPRs", 0)),
        "sps": int(st.get("Spilled SGPRs", 0)),
        "uphi": uphi,
        "farr": farr,
    }


def pass_avg_ms(passes: dict, name: str) -> float:
    p = passes.get(name)
    if not p or not p.get("samples"):
        return 0.0
    s = p["samples"]
    return sum(s) / len(s) / 1e6


def measure_temporal_stability(vf: Viewfinder, n_frames: int = 8, delay: float = 0.06):
    frames = []
    for i in range(n_frames):
        arr, _ = dump_raw(vf, "rtgi_filtered_img", np.float16)
        frames.append(arr.astype(np.float32))
        if i + 1 < n_frames:
            time.sleep(delay)

    stack = np.stack(frames, axis=0)  # (N, H, W, 4)
    rgb = stack[..., :3]
    se = stack[..., 3]
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    # Valid pixels where filter output is valid (alpha >= 0) across all frames and non-black
    all_valid = np.all(se >= 0.0, axis=0)
    mean_lum = np.mean(lum, axis=0)
    bright_valid = all_valid & (mean_lum > 0.02)
    std_lum = np.std(lum, axis=0)
    rng_lum = np.max(lum, axis=0) - np.min(lum, axis=0)

    rel_std = np.where(bright_valid, std_lum / np.maximum(mean_lum, 1e-4), 0.0)
    rel_rng = np.where(bright_valid, rng_lum / np.maximum(mean_lum, 1e-4), 0.0)

    # Spatial autocorrelation of frame-to-frame luminance delta (measures blob coherence!)
    delta = (lum[1:] - lum[:-1]) * bright_valid[None, :, :]
    d_var = float(np.mean(delta * delta))
    ac = {}
    if d_var > 1e-12:
        for lag in (1, 2, 4, 8, 16):
            cx = float(np.mean(delta[:, :, :-lag] * delta[:, :, lag:]) / d_var)
            cy = float(np.mean(delta[:, :-lag, :] * delta[:, lag:, :]) / d_var)
            ac[lag] = 0.5 * (cx + cy)
    else:
        for lag in (1, 2, 4, 8, 16):
            ac[lag] = 0.0

    # Also check dark-flicker pixels: valid in some frames, drops to near-zero (<15% of max) in others
    max_lum = np.max(lum, axis=0)
    min_lum = np.min(lum, axis=0)
    flicker_drop = all_valid & (max_lum > 0.15) & (min_lum < 0.25 * max_lum)

    vr = rel_std[bright_valid]
    vg = rel_rng[bright_valid]
    vm = mean_lum[bright_valid]
    return {
        "valid_px": int(bright_valid.sum()),
        "mean_lum": float(vm.mean()) if vm.size else 0.0,
        "rel_std_p50": float(np.percentile(vr, 50)) if vr.size else 0.0,
        "rel_std_p90": float(np.percentile(vr, 90)) if vr.size else 0.0,
        "rel_std_p99": float(np.percentile(vr, 99)) if vr.size else 0.0,
        "rel_rng_p99": float(np.percentile(vg, 99)) if vg.size else 0.0,
        "rel_rng_max": float(vg.max()) if vg.size else 0.0,
        "ac1": ac[1],
        "ac2": ac[2],
        "ac4": ac[4],
        "ac8": ac[8],
        "ac16": ac[16],
        "flicker_drop_pct": 100.0 * float(flicker_drop.sum()) / max(int(all_valid.sum()), 1),
    }


def read_shader_txt(path: pathlib.Path) -> dict:
    opts = {}
    if not path.exists():
        return opts
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if v == "true":
            opts[k] = True
        elif v == "false":
            opts[k] = False
        else:
            opts[k] = v
    return opts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=45)
    ap.add_argument("--warmup", type=int, default=70)
    ap.add_argument("--settle", type=float, default=1.2)
    ap.add_argument("--cases", nargs="*", default=None)
    args = ap.parse_args()

    all_profiles = load_profiles(ROOT / "shaders" / "shaders.properties")
    ultra_base = dict(all_profiles["ultra"])

    cases = [
        ("A_ultra_restir", {}),
        ("B_1r_b2", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "1", "PT_BOUNCES": "2"}),
        ("C_2r_b2_wc1", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "2", "PT_BOUNCES": "2", "INFO": "2"}),
        ("D_2r_b2_all", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "2", "PT_BOUNCES": "2", "INFO": "3"}),
        ("E_4r_b2_wc1", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "4", "PT_BOUNCES": "2", "INFO": "2"}),
        ("F_4r_b2_all", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "4", "PT_BOUNCES": "2", "INFO": "3"}),
        ("G_4r_b3_wc1", {"RTGI_RESTIR_GI": False, "RTGI_RAY_COUNT": "4", "PT_BOUNCES": "3", "INFO": "2"}),
        ("H_nat_1r_b2", {"RTGI_RESTIR_GI": False, "RTGI_RESOLUTION": "2", "RTGI_RAY_COUNT": "1", "PT_BOUNCES": "2", "INFO": "3"}),
        ("I_nat_2r_wc1", {"RTGI_RESTIR_GI": False, "RTGI_RESOLUTION": "2", "RTGI_RAY_COUNT": "2", "PT_BOUNCES": "2", "INFO": "2"}),
        ("J_pure_nowc", {"RTGI_RESTIR_GI": False, "RTGI_RESTIR_DI": False, "RTGI_WORLD_CACHE": False, "RTGI_RAY_COUNT": "1", "PT_BOUNCES": "2", "INFO": "3"}),
    ]
    if args.cases:
        want = set(args.cases)
        cases = [c for c in cases if c[0] in want]

    vf = Viewfinder()
    radv_bin = ensure_radv_stats()
    diag = vf.tool("get_diagnostics", compact=True, sections=["environment", "shaderpack"])
    pack_path = pathlib.Path(diag["shaderpack"]["path"])
    saved_txt = pack_path.with_suffix(".txt")
    orig_opts = read_shader_txt(saved_txt)

    vf.tool("control_ticks", action="freeze")
    results = []
    try:
        for name, override in cases:
            opts = dict(ultra_base)
            opts.update(override)
            r = vf.tool("set_shader_options", reset=True, options=opts)
            errs = int(r.get("errorCount", 0))
            if args.settle > 0:
                time.sleep(args.settle)
            # Flush history and warm up fixed number of frames for apples-to-apples convergence!
            vf.tool("flush_history")
            vf.tool("profile_frames", frames=args.warmup, maxSeconds=60, includeSamples=False)

            t0 = time.perf_counter()
            prof = vf.tool("profile_frames", frames=args.frames, maxSeconds=60, includeSamples=True)
            dt = time.perf_counter() - t0
            n = max(prof.get("framesCaptured", args.frames), 1)
            wall_ms = (dt / n) * 1000.0
            passes = prof.get("passes", {})
            d1a = pass_avg_ms(passes, "deferred1_a")
            d1b = pass_avg_ms(passes, "deferred1_b")
            d1c = pass_avg_ms(passes, "deferred1_c")
            d1d = pass_avg_ms(passes, "deferred1_d")
            d1e = pass_avg_ms(passes, "deferred1_e")
            d1f = pass_avg_ms(passes, "deferred1_f")
            d2a = pass_avg_ms(passes, "deferred2_a")
            d3 = sum(pass_avg_ms(passes, f"deferred3_{s}") for s in "abcd")
            rtgi_ms = d1a + d1b + d1c + d1d + d1e + d1f + d2a + d3

            aco = aco_stats(vf, radv_bin, "deferred1_a")
            stab = measure_temporal_stability(vf, n_frames=8, delay=0.05)
            pw, sclk = gpu_telemetry()

            row = {
                "name": name,
                "wall_ms": wall_ms,
                "fps": 1000.0 / wall_ms if wall_ms > 0 else 0.0,
                "rtgi_ms": rtgi_ms,
                "d1a": d1a,
                "d1be": d1b + d1e,
                "d1cd": d1c + d1d,
                "d2a": d2a,
                "d3": d3,
                "aco": aco,
                "stab": stab,
                "errs": errs,
                "pw": pw,
                "sclk": sclk,
            }
            results.append(row)
            print(
                f"{name:15s} | wall={wall_ms:6.2f}ms ({row['fps']:5.1f}fps) "
                f"| rtgi={rtgi_ms:5.2f} (1a={d1a:4.2f} gi={d1b+d1e:4.2f} di={d1c+d1d:4.2f} t={d2a:4.2f} f={d3:4.2f}) "
                f"| VGPR={aco['vgpr']:3d}/{aco['waves']}W Scr={aco['scratch']}B SpV={aco['spv']} "
                f"| lum={stab['mean_lum']:.3f} rstd p50={stab['rel_std_p50']*100:4.2f}% p90={stab['rel_std_p90']*100:4.2f}% p99={stab['rel_std_p99']*100:5.2f}% "
                f"| ac(1,2,4,8)=({stab['ac1']:+.2f},{stab['ac2']:+.2f},{stab['ac4']:+.2f},{stab['ac8']:+.2f}) "
                f"| drop={stab['flicker_drop_pct']:.2f}% | {pw}W {sclk}",
                flush=True,
            )
    finally:
        vf.tool("control_ticks", action="resume")
        if orig_opts:
            vf.tool("set_shader_options", reset=True, options=orig_opts)
            print("Restored original photon.txt options.", flush=True)

    out_path = pathlib.Path("/tmp/rtgi_bench_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved detailed results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

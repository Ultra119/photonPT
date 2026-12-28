#!/usr/bin/env python3
"""Live Vulkan cloud benchmark, NaN check, and Viewfinder frame capture helper."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))

from viewfinder_benchmark import Viewfinder  # noqa: E402
from vk_diag import gpu_telemetry  # noqa: E402

CLOUD_PASSES = (
    "prepare1_a", "prepare1_b", "prepare1_c", "prepare1_d", "prepare1_e",
    "prepare1_f", "prepare1_g", "prepare1_h", "prepare1_i", "prepare1_j",
    "prepare1_k", "prepare1_l", "prepare1_m",
    "deferred2_b", "deferred2_c",
)


def measure_passes(vf: Viewfinder, frames: int, warmup: int) -> dict:
    if warmup > 0:
        vf.tool("profile_frames", frames=warmup, maxSeconds=60, includeSamples=False)

    windows = []
    for _ in range(2):
        t0 = time.perf_counter()
        res = vf.tool("profile_frames", frames=frames, maxSeconds=60, includeSamples=True)
        dt = time.perf_counter() - t0
        n = max(res.get("framesCaptured", frames), 1)
        wall = (dt / n) * 1000.0
        passes_ms = {}
        for name, data in res.get("passes", {}).items():
            s = data.get("samples") or []
            if s:
                passes_ms[name] = sum(s) / len(s) / 1e6
        rec = sum(passes_ms.values())
        windows.append({"wall": wall, "rec": rec, "unrec": wall - rec, "passes": passes_ms})

    pw, sclk = gpu_telemetry()
    wall_m = median(w["wall"] for w in windows)
    rec_m = median(w["rec"] for w in windows)
    unrec_m = median(w["unrec"] for w in windows)
    spread = abs(windows[1]["wall"] - windows[0]["wall"]) * 0.5
    p_med = {}
    for p in CLOUD_PASSES:
        vals = [w["passes"].get(p, 0.0) for w in windows]
        p_med[p] = median(vals)

    scatter_ms = sum(p_med[f"prepare1_{c}"] for c in "abcdefghijklm")
    d2c_ms = p_med["deferred2_c"]
    d2b_ms = p_med["deferred2_b"]
    return {
        "wall_ms": wall_m,
        "wall_spread_ms": spread,
        "rec_ms": rec_m,
        "unrec_ms": unrec_m,
        "scatter_ms": scatter_ms,
        "deferred2_b_ms": d2b_ms,
        "deferred2_c_ms": d2c_ms,
        "power_w": pw,
        "sclk": sclk,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reload", action="store_true", help="Reload active shaderpack first")
    ap.add_argument("--nan", action="store_true", help="Run find_nan_source scan")
    ap.add_argument("--c8-stats", action="store_true", help="Print colortex8.zw coverage/dome_top telemetry")
    ap.add_argument("--bench", action="store_true", help="Run 2x50-frame cloud pass timing benchmark")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--capture-dir", type=Path, default=None, help="Directory to save live captures")
    ap.add_argument("--prefix", default="shot", help="Filename prefix for captures")
    ap.add_argument("--capture-frames", type=int, default=45, help="Accumulation frames before capture")
    ap.add_argument("--day-shots", default="", help="Comma list of name:day:time:yaw:pitch")
    args = ap.parse_args()

    vf = Viewfinder()
    if args.reload:
        r = vf.tool("reload_shaders")
        errs = r.get("errors") or []
        if errs:
            print(f"RELOAD ERRORS ({len(errs)}):", flush=True)
            for e in errs[:10]:
                print(" ", e, flush=True)
            return 1
        print("Reload OK (0 errors)", flush=True)

    diag = vf.tool("get_diagnostics", compact=True)
    sp = diag.get("shaderpack", {})
    errs = diag.get("errors") or []
    print(f"Pack: {sp.get('name')} | errors={len(errs)}", flush=True)
    if errs:
        for e in errs[:10]:
            print(" ", e, flush=True)
        return 1

    if args.nan:
        nan = vf.tool("find_nan_source")
        bad = nan.get("badTextures") or nan.get("texturesWithIssues") or []
        scanned = nan.get("scannedCount", nan.get("texturesScanned", "?"))
        print(f"NaN scan: scanned={scanned}, issues={len(bad)} | {nan.get('summary', '')}", flush=True)
        if bad:
            print("  BAD:", json.dumps(bad, indent=2), flush=True)

    if args.c8_stats:
        res = vf.tool("inspect_texture", name="colortex8", samples=256)
        ch = res.get("channels") or res.get("stats") or res
        print("colortex8:", json.dumps(ch), flush=True)

    if args.bench:
        vf.tool("control_ticks", action="freeze")
        m = measure_passes(vf, args.frames, args.warmup)
        print(
            f"BENCH | wall={m['wall_ms']:.3f}±{m['wall_spread_ms']:.3f} ms "
            f"| rec={m['rec_ms']:.3f} unrec={m['unrec_ms']:.3f} "
            f"| scatter={m['scatter_ms']:.3f} d2_b={m['deferred2_b_ms']:.3f} d2_c={m['deferred2_c_ms']:.3f} "
            f"| {m['power_w']}W {m['sclk']}",
            flush=True,
        )

    if args.capture_dir and args.day_shots:
        args.capture_dir.mkdir(parents=True, exist_ok=True)
        vf.tool("control_ticks", action="freeze")
        for spec in args.day_shots.split(","):
            spec = spec.strip()
            if not spec:
                continue
            name, day_s, tick_s, yaw_s, pitch_s = spec.split(":")
            abs_time = int(day_s) * 24000 + int(tick_s)
            vf.tool("set_scene", time=abs_time, weather="clear", yaw=float(yaw_s), pitch=float(pitch_s))
            time.sleep(0.15)
            shot = vf.tool("capture_frame", frames=args.capture_frames)
            dst = args.capture_dir / f"{args.prefix}_{name}.png"
            shutil.copyfile(shot["path"], dst)
            print(f"Captured {dst.name} (day={day_s} tick={tick_s} yaw={yaw_s} pitch={pitch_s})", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

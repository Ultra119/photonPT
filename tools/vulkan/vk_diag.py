"""Live Iris Vulkan diagnostics & per-pass profiler using Viewfinder JSON-RPC."""

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder


def gpu_telemetry():
    power_w = None
    for p in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_average"):
        try:
            power_w = int(Path(p).read_text().strip()) / 1e6
            break
        except OSError:
            pass
    sclk = None
    for p in glob.glob("/sys/class/drm/card*/device/pp_dpm_sclk"):
        try:
            for line in Path(p).read_text().splitlines():
                if "*" in line:
                    sclk = line.strip()
                    break
            if sclk:
                break
        except OSError:
            pass
    return power_w, sclk


def cmd_info(vf: Viewfinder):
    diag = vf.tool(
        "get_diagnostics",
        compact=False,
        sections=["environment", "shaderpack", "render", "errors", "metrics"],
    )
    print("=== ENVIRONMENT ===")
    print(json.dumps(diag.get("environment", {}), indent=2))
    print("=== SHADERPACK ===")
    sp = diag.get("shaderpack", {})
    print(json.dumps({k: v for k, v in sp.items() if k != "options"}, indent=2))
    print("=== RENDER ===")
    print(json.dumps(diag.get("render", {}), indent=2))
    errs = diag.get("errors", [])
    print(f"=== ERRORS ({len(errs)}) ===")
    for e in errs[:10]:
        print(" ", e)


def cmd_profile(vf: Viewfinder, frames: int, windows: int, warmup: int, freeze: bool, nan: bool):
    if freeze:
        try:
            vf.tool("control_ticks", action="freeze")
        except Exception as e:
            print(f"freeze note: {e}")

    if warmup > 0:
        vf.tool("profile_frames", frames=warmup, maxSeconds=45, includeSamples=False)

    win_results = []
    for w in range(windows):
        t0 = time.perf_counter()
        res = vf.tool("profile_frames", frames=frames, maxSeconds=60, includeSamples=True)
        dt = time.perf_counter() - t0
        p1, s1 = gpu_telemetry()
        wall_ms = (dt / max(res.get("framesCaptured", frames), 1)) * 1000.0
        passes = res.get("passes", {})
        pass_med = {}
        pass_mean = {}
        for name, info in passes.items():
            samples = info.get("samples")
            if samples:
                vals = [s / 1e6 for s in samples]
                pass_med[name] = median(vals)
                pass_mean[name] = sum(vals) / len(vals)
            else:
                m = info.get("medianMs", info.get("meanMs", 0.0))
                pass_med[name] = m
                pass_mean[name] = info.get("meanMs", m)
        win_results.append({
            "wall_ms": wall_ms,
            "frames": res.get("framesCaptured", 0),
            "passes_med": pass_med,
            "passes_mean": pass_mean,
            "power_w": p1,
            "sclk": s1,
        })
        print(
            f"Window {w+1}: frames={int(res.get('framesCaptured', 0))} wall={wall_ms:.3f} ms "
            f"({1000.0/wall_ms:.1f} FPS) power={p1}W sclk={s1}"
        )

    all_names = sorted(
        set().union(*(w["passes_med"].keys() for w in win_results)),
        key=lambda n: -median([w["passes_med"].get(n, 0.0) for w in win_results]),
    )
    print(f"\n=== PASS BREAKDOWN ({len(all_names)} passes) ===")
    sum_all = 0.0
    for name in all_names:
        meds = [w["passes_med"].get(name, 0.0) for w in win_results]
        means = [w["passes_mean"].get(name, 0.0) for w in win_results]
        m = median(meds)
        mn = sum(means) / len(means)
        delta = max(meds) - min(meds) if len(meds) > 1 else 0.0
        sum_all += mn
        print(f"  {name:34s} med={m:7.3f} ms  mean={mn:7.3f} ms  Δ={delta:5.3f}")

    wall_med = median([w["wall_ms"] for w in win_results])
    print(
        f"\nSUMMARY: wall_med={wall_med:.3f} ms ({1000.0/wall_med:.1f} FPS), "
        f"sum_mean={sum_all:.3f} ms, unrec={wall_med - sum_all:.3f} ms"
    )

    if nan:
        nan_res = vf.tool("find_nan_source")
        print(f"\nFIND_NAN_SOURCE: {nan_res.get('message')} (affected={nan_res.get('affectedCount')})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["info", "profile"])
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--no-freeze", action="store_true")
    ap.add_argument("--nan", action="store_true")
    args = ap.parse_args()
    vf = Viewfinder()
    if args.cmd == "info":
        cmd_info(vf)
    else:
        cmd_profile(vf, args.frames, args.windows, args.warmup, not args.no_freeze, args.nan)


if __name__ == "__main__":
    main()

"""Locked-clock, frozen-tick benchmark for PT Reflections passes on Iris Vulkan."""

import argparse
import sys
import time
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))
from viewfinder_benchmark import Viewfinder
from vk_diag import gpu_telemetry

REFL_PASSES = [
    "deferred4_a",
    "deferred4_b",
    "deferred4_c",
    "deferred4_d",
    "deferred_a",
    "composite1_a",
]


def run_bench(label: str, frames: int, warmup: int, windows: int, unfreeze: bool):
    vf = Viewfinder()
    froze = False
    try:
        vf.tool("control_ticks", action="freeze")
        froze = True
    except Exception:
        pass
    time.sleep(0.3)
    if warmup > 0:
        vf.tool("profile_frames", frames=warmup, maxSeconds=45, includeSamples=False)

    walls, recs, unrecs = [], [], []
    pass_meds = {k: [] for k in REFL_PASSES}
    for w in range(windows):
        t0 = time.perf_counter()
        res = vf.tool("profile_frames", frames=frames, maxSeconds=45, includeSamples=True)
        dt = time.perf_counter() - t0
        n = max(res.get("framesCaptured", frames), 1)
        wall = (dt / n) * 1000.0
        passes = res["passes"]
        rec = sum(
            sum(p["samples"]) / len(p["samples"]) / 1e6
            for p in passes.values()
            if p.get("samples")
        )
        walls.append(wall)
        recs.append(rec)
        unrecs.append(wall - rec)
        parts = []
        for k in REFL_PASSES:
            if k in passes and passes[k].get("samples"):
                val = median(passes[k]["samples"]) / 1e6
                pass_meds[k].append(val)
                parts.append(f"{k}={val:.3f}")
        pw, sclk = gpu_telemetry()
        print(
            f"{label} W{w+1}: wall={wall:.3f} ms ({1000/wall:.1f} FPS) "
            f"rec={rec:.3f} unrec={wall-rec:.3f} | {'  '.join(parts)} | {pw}W {sclk}"
        )

    if unfreeze and froze:
        try:
            vf.tool("control_ticks", action="unfreeze")
        except Exception:
            pass

    wm = median(walls)
    dw = abs(walls[-1] - walls[0]) * 0.5 if len(walls) >= 2 else 0.0
    summary = "  ".join(
        f"{k}={median(v):.3f}" for k, v in pass_meds.items() if v
    )
    print(
        f"{label} MED: wall={wm:.3f}±{dw:.3f} ms ({1000/wm:.1f} FPS) "
        f"rec={median(recs):.3f} unrec={median(unrecs):.3f} | {summary}"
    )


def main():
    ap = argparse.ArgumentParser(description="Benchmark PT Reflection passes (frozen ticks).")
    ap.add_argument("label", nargs="?", default="RUN")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--unfreeze", action="store_true")
    args = ap.parse_args()
    run_bench(args.label, args.frames, args.warmup, args.windows, args.unfreeze)


if __name__ == "__main__":
    main()

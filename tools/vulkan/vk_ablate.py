"""Locked-clock A-B-A shader option ablation on live Iris Vulkan via Viewfinder."""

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


def parse_val(raw: str):
    lo = raw.lower()
    if lo == "true":
        return True
    if lo == "false":
        return False
    return raw


def measure(vf: Viewfinder, label: str, frames: int, warmup: int, settle: float):
    if settle > 0:
        time.sleep(settle)
    if warmup > 0:
        vf.tool("profile_frames", frames=warmup, maxSeconds=45, includeSamples=False)
    walls, recs, unrecs = [], [], []
    for _ in range(2):
        t0 = time.perf_counter()
        res = vf.tool("profile_frames", frames=frames, maxSeconds=45, includeSamples=True)
        dt = time.perf_counter() - t0
        n = max(res.get("framesCaptured", frames), 1)
        wall = (dt / n) * 1000.0
        rec = sum(sum(p["samples"]) / len(p["samples"]) / 1e6 for p in res["passes"].values() if p.get("samples"))
        walls.append(wall)
        recs.append(rec)
        unrecs.append(wall - rec)
    pw, sclk = gpu_telemetry()
    wm, rm, um = median(walls), median(recs), median(unrecs)
    print(f"{label:20s}: wall={wm:7.3f} ms ({1000/wm:5.1f} FPS, ±{abs(walls[1]-walls[0])/2:.3f})  rec={rm:6.3f}  unrec={um:6.3f}  {pw}W {sclk}")
    return wm, rm, um


def main():
    ap = argparse.ArgumentParser(description="Run A-B-A option ablation (e.g. BLOOM=false --restore BLOOM=true).")
    ap.add_argument("toggle", nargs="+", help="KEY=VAL pairs for condition B")
    ap.add_argument("--restore", nargs="+", required=True, help="KEY=VAL pairs to restore after B")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--settle", type=float, default=2.0, help="Seconds to wait after reload for async pipeline compilation")
    args = ap.parse_args()

    opts_b = dict((kv.split("=", 1)[0], parse_val(kv.split("=", 1)[1])) for kv in args.toggle)
    opts_a = dict((kv.split("=", 1)[0], parse_val(kv.split("=", 1)[1])) for kv in args.restore)

    vf = Viewfinder()
    vf.tool("control_ticks", action="freeze")
    a1 = measure(vf, "BASE (A1)", args.frames, args.warmup, 0.0)
    try:
        vf.tool("set_shader_options", options=opts_b)
        b = measure(vf, "TEST (B)", args.frames, args.warmup, args.settle)
    finally:
        vf.tool("set_shader_options", options=opts_a)
    a2 = measure(vf, "BASE (A2)", args.frames, args.warmup, args.settle)
    base_w = 0.5 * (a1[0] + a2[0])
    base_r = 0.5 * (a1[1] + a2[1])
    base_u = 0.5 * (a1[2] + a2[2])
    print(f"\nDELTA (B - A): Δwall={b[0]-base_w:+.3f} ms, Δrec={b[1]-base_r:+.3f} ms, Δunrec={b[2]-base_u:+.3f} ms")


if __name__ == "__main__":
    main()

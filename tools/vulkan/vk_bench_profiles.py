"""Benchmark all Photon PT quality profiles on live Iris Vulkan via Viewfinder."""

import argparse
import re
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


def load_profiles(props_path: Path) -> dict[str, dict]:
    profiles = {}
    for line in props_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^\s*profile\.(\w+)\s*=\s*(.+)$", line)
        if not m:
            continue
        name = m.group(1)
        opts = {}
        for tok in m.group(2).split():
            if tok.startswith("!"):
                opts[tok[1:]] = False
            elif "=" in tok:
                k, v = tok.split("=", 1)
                opts[k] = v
            else:
                opts[tok] = True
        profiles[name] = opts
    return profiles


def measure_profile(vf: Viewfinder, name: str, opts: dict, frames: int, warmup: int, settle: float):
    r = vf.tool("set_shader_options", reset=True, options=opts)
    errs = int(r.get("errorCount", 0))
    if settle > 0:
        time.sleep(settle)
    if warmup > 0:
        vf.tool("profile_frames", frames=warmup, maxSeconds=60, includeSamples=False)

    walls, recs, unrecs = [], [], []
    for _ in range(2):
        t0 = time.perf_counter()
        res = vf.tool("profile_frames", frames=frames, maxSeconds=60, includeSamples=True)
        dt = time.perf_counter() - t0
        n = max(res.get("framesCaptured", frames), 1)
        wall = (dt / n) * 1000.0
        rec = sum(
            sum(p["samples"]) / len(p["samples"]) / 1e6
            for p in res.get("passes", {}).values()
            if p.get("samples")
        )
        walls.append(wall)
        recs.append(rec)
        unrecs.append(wall - rec)

    pw, sclk = gpu_telemetry()
    wm, rm, um = median(walls), median(recs), median(unrecs)
    fps = 1000.0 / wm if wm > 0 else 0.0
    print(
        f"{name:12s} | wall={wm:7.3f} ms ({fps:5.1f} FPS, ±{abs(walls[1]-walls[0])/2:.3f}) "
        f"| rec={rm:6.3f} | unrec={um:6.3f} | err={errs} | {pw}W {sclk}",
        flush=True,
    )
    return {"name": name, "wall_ms": wm, "fps": fps, "rec_ms": rm, "unrec_ms": um, "errors": errs}


def main():
    ap = argparse.ArgumentParser(description="Benchmark Photon PT profiles on live Iris Vulkan.")
    ap.add_argument("profiles", nargs="*", default=["low", "medium", "high", "ultra"])
    ap.add_argument("--restore", default="ultra", help="Profile to restore at the end")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--settle", type=float, default=2.5)
    args = ap.parse_args()

    all_profiles = load_profiles(ROOT / "shaders" / "shaders.properties")
    vf = Viewfinder()
    vf.tool("control_ticks", action="freeze")

    try:
        for name in args.profiles:
            if name not in all_profiles:
                print(f"Unknown profile: {name}")
                continue
            f = 12 if name == "screenshot" else args.frames
            w = 6 if name == "screenshot" else args.warmup
            measure_profile(vf, name, all_profiles[name], f, w, args.settle)
    finally:
        if args.restore in all_profiles:
            vf.tool("set_shader_options", reset=True, options=all_profiles[args.restore])
            print(f"Restored profile.{args.restore}", flush=True)


if __name__ == "__main__":
    main()

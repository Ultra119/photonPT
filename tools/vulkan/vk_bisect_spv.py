"""Bisect which spirv-opt pass increases RADV VGPRs/Scratch on a live Iris compute shader."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))
from viewfinder_benchmark import Viewfinder
from vk_stats import ensure_radv_stats, parse_radv_stats

PASSES = [
    "--wrap-opkill",
    "--eliminate-dead-branches",
    "--merge-return",
    "--inline-entry-points-exhaustive",
    "--eliminate-dead-functions",
    "--eliminate-dead-code-aggressive",
    "--private-to-local",
    "--fix-storage-class",
    "--scalar-replacement=100",
    "--convert-local-access-chains",
    "--ssa-rewrite",
    "--ccp",
    "--redundancy-elimination",
    "--combine-access-chains",
    "--simplify-instructions",
    "--vector-dce",
    "--if-conversion",
    "--copy-propagate-arrays",
    "--reduce-load-size",
    "--loop-unroll",
    "--loop-peeling",
    "--loop-invariant-code-motion",
    "--merge-blocks",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program", help="Iris compute program name (e.g. deferred1_b)")
    args = ap.parse_args()

    radv_bin = ensure_radv_stats()
    vf = Viewfinder()
    d = vf.tool("dump_program_binary", name=args.program, stage="compute")
    raw = Path(d["path"])
    tmp_dir = Path(tempfile.gettempdir()) / "photon_vk_bisect"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def stats(spv: Path):
        r = subprocess.run([str(radv_bin), str(spv)], check=True, capture_output=True, text=True)
        return parse_radv_stats(r.stdout)

    cur = raw
    prev = stats(cur)
    print(f"{'RAW':36s}: VGPR={prev.get('VGPRs')} Pre={prev.get('Pre-Sched VGPRs')} SpV={prev.get('Spilled VGPRs')} W/S={prev.get('Subgroups per SIMD')} Scr={prev.get('Scratch size')}")
    for i, p in enumerate(PASSES):
        nxt = tmp_dir / f"bisect_{i}.spv"
        res = subprocess.run(["spirv-opt", p, str(cur), "-o", str(nxt)], capture_output=True, text=True)
        if res.returncode != 0:
            continue
        cur = nxt
        v = stats(cur)
        jump = " <--- JUMP!" if int(v.get("VGPRs", 0)) > int(prev.get("VGPRs", 0)) else ""
        if v.get("VGPRs") != prev.get("VGPRs") or abs(int(v.get("Pre-Sched VGPRs", 0)) - int(prev.get("Pre-Sched VGPRs", 0))) >= 8:
            print(f"{p:36s}: VGPR={v.get('VGPRs')} Pre={v.get('Pre-Sched VGPRs')} SpV={v.get('Spilled VGPRs')} W/S={v.get('Subgroups per SIMD')} Scr={v.get('Scratch size')}{jump}")
        prev = v


if __name__ == "__main__":
    main()

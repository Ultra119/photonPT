"""Dump live Iris Vulkan SPIR-V and report RADV ACO stats + SPIR-V hazard counts."""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from viewfinder_benchmark import Viewfinder

DEFAULT_COMPUTE = [
    "deferred4_a", "deferred2_c", "deferred1_a", "deferred1_e", "deferred1_c",
    "deferred3_e", "deferred1_b", "deferred1_d", "prepare1_m", "prepare1_a",
    "deferred2_a", "deferred3_a", "deferred4_b", "deferred4_c", "deferred_b",
]


def ensure_radv_stats() -> Path:
    bin_path = HERE / "radv_stats"
    src_path = HERE / "radv_stats.c"
    if not bin_path.exists() or bin_path.stat().st_mtime < src_path.stat().st_mtime:
        subprocess.run(["gcc", "-O2", str(src_path), "-o", str(bin_path), "-lvulkan"], check=True)
    return bin_path


def parse_radv_stats(out: str):
    res = {}
    for line in out.splitlines():
        if "subgroupSize=" in line:
            m = re.search(r"subgroupSize=(\d+)", line)
            if m:
                res["wave"] = int(m.group(1))
        m = re.match(r"\s+([^:]+?)\s*:\s*(\S+)", line)
        if m:
            res[m.group(1).strip()] = m.group(2).strip()
    return res


def count_spirv_hazards(opt_spv: Path):
    dis = subprocess.run(["spirv-dis", str(opt_spv)], check=True, capture_output=True, text=True).stdout
    func_arrs = len(re.findall(r"OpVariable %_ptr_Function__arr_", dis))
    undefs = set(re.findall(r"(%[0-9]+) = OpUndef ", dis))
    max_uphi = max(
        (
            sum(1 for l in b.splitlines() if "OpPhi " in l and any(u in l.split() for u in undefs))
            for b in dis.split(" = OpLabel")[1:]
        ),
        default=0,
    )
    return func_arrs, max_uphi


def main():
    ap = argparse.ArgumentParser(description="Measure RADV ACO stats on live Iris Vulkan shaders.")
    ap.add_argument("programs", nargs="*", help="Program names (defaults to hot Photon compute passes)")
    ap.add_argument("--stage", default="compute", choices=["compute", "fragment", "vertex"])
    ap.add_argument("--raw", action="store_true", help="Also compare unoptimized (-O0) vs spirv-opt -O")
    args = ap.parse_args()

    targets = args.programs or DEFAULT_COMPUTE
    radv_bin = ensure_radv_stats() if args.stage == "compute" else None
    vf = Viewfinder()
    tmp_dir = Path(tempfile.gettempdir()) / "photon_vk_spv"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "compute":
        print(
            f"{'Pass':14s} {'Mode':5s} {'W':>2s} {'VGPR':>4s} {'PreV':>4s} {'SGPR':>4s} "
            f"{'SpS':>3s} {'SpV':>3s} {'W/S':>3s} {'Scratch':>7s} {'LDS':>5s} {'CodeKB':>6s} {'FArr':>4s} {'UPhi':>4s}"
        )
        print("-" * 92)
    else:
        print(f"{'Pass':24s} {'Stage':8s} {'Words':>7s} {'FArr':>4s} {'UPhi':>4s}")
        print("-" * 55)

    for name in targets:
        try:
            d = vf.tool("dump_program_binary", name=name, stage=args.stage)
            raw_spv = Path(d["path"])
            opt_spv = tmp_dir / f"{name}_{args.stage}.opt.spv"
            subprocess.run(["spirv-opt", "-O", str(raw_spv), "-o", str(opt_spv)], check=True, capture_output=True)
            if args.stage != "compute":
                farr, uphi = count_spirv_hazards(opt_spv)
                print(f"{name:24s} {args.stage:8s} {int(d['spirv']['wordCount']):7d} {farr:4d} {uphi:4d}")
                continue
            modes = [("RAW", raw_spv), ("OPT", opt_spv)] if args.raw else [("OPT", opt_spv)]
            for tag, spv in modes:
                r = subprocess.run([str(radv_bin), str(spv)], check=True, capture_output=True, text=True)
                st = parse_radv_stats(r.stdout)
                farr, uphi = count_spirv_hazards(spv)
                code_kb = int(st.get("Code size", 0)) / 1024.0
                print(
                    f"{name:14s} {tag:5s} {st.get('wave', 0):2d} "
                    f"{st.get('VGPRs', '?'):>4s} {st.get('Pre-Sched VGPRs', '?'):>4s} "
                    f"{st.get('SGPRs', '?'):>4s} {st.get('Spilled SGPRs', '?'):>3s} {st.get('Spilled VGPRs', '?'):>3s} "
                    f"{st.get('Subgroups per SIMD', '?'):>3s} {st.get('Scratch size', '?'):>7s} "
                    f"{st.get('LDS size', '?'):>5s} {code_kb:6.1f} {farr:4d} {uphi:4d}"
                )
        except Exception as e:
            print(f"{name:14s} ERROR: {e}")


if __name__ == "__main__":
    main()

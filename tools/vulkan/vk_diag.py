"""Live Iris Vulkan diagnostics, per-pass profiler, dark-cardinal detector, and 1-reload multiplexed bisector."""

import argparse
import glob
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(HERE))
from viewfinder_benchmark import Viewfinder
from vk_stats import count_spirv_hazards, ensure_radv_stats, parse_radv_stats

FULLSCREEN_PASS_RE = re.compile(r"^(prepare\d*|deferred\d*|composite\d*|final|centerDepth)$")
BLOOM_FBO_RE = re.compile(r"^composite([5-9]|1[0-8])$")

BLOOM_FS_FILES = [
    "shaders/program/c5_c10_bloom_downsample.fsh",
    "shaders/program/c11_bloom_merge_buffers.fsh",
    "shaders/program/c12_bloom_gaussian_0.fsh",
    "shaders/program/c13_bloom_gaussian_1.fsh",
    "shaders/program/c14_c18_bloom_upsample.fsh",
]

UNREC_SLOTS = [
    ("BASE_A1", []),
    ("prepare", ["shaders/program/p0_clouds_prep.fsh"]),
    ("prepare1", ["shaders/program/p1_cloud_shadows.fsh"]),
    ("prepare2", ["shaders/program/p2_cloud_shadow_filter.fsh"]),
    ("deferred", ["shaders/program/d0_sky_map.fsh"]),
    ("deferred2", ["shaders/program/d2_clouds_upscaling.fsh"]),
    ("deferred3", ["shaders/program/d3_ao.fsh"]),
    ("deferred4", ["shaders/program/d4_deferred_shading.fsh"]),
    ("composite1", ["shaders/program/c1_blend_layers.fsh"]),
    ("composite4", ["shaders/program/c4_taa_exposure.fsh"]),
    ("bloom_14x", BLOOM_FS_FILES),
    ("composite19", ["shaders/program/c19_color_grading.fsh"]),
    ("final", ["shaders/program/final.fsh"]),
    ("BASE_A2", []),
]

SHADOW_SLOTS = [
    "BASE_A1",
    "shadow_no_voxel",
    "shadow_no_face_cache",
    "shadow_no_shape_aabb",
    "shadow_no_albedo_tex",
    "shadow_no_vtx_anim",
    "BASE_A2",
]

BLOCKLIGHT_SLOTS = [
    "BASE_A1",
    "no_entity_trace",
    "ent_dda_only",
    "no_voxel_dda",
    "no_cardinal",
    "max_1_emitter",
    "no_temporal",
    "BASE_A2",
]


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


def sclk_mhz(sclk_str):
    if not sclk_str:
        return None
    m = re.search(r"(\d+)\s*Mhz", sclk_str, re.IGNORECASE)
    return int(m.group(1)) if m else None


def measure_windows(vf: Viewfinder, frames: int, windows: int, warmup: int, settle: float = 0.0):
    if settle > 0:
        time.sleep(settle)
    if warmup > 0:
        vf.tool("profile_frames", frames=warmup, maxSeconds=45, includeSamples=False)

    win_results = []
    for _ in range(windows):
        t0 = time.perf_counter()
        res = vf.tool("profile_frames", frames=frames, maxSeconds=60, includeSamples=True)
        dt = time.perf_counter() - t0
        p1, s1 = gpu_telemetry()
        n = max(res.get("framesCaptured", frames), 1)
        wall_ms = (dt / n) * 1000.0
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
        rec_mean = sum(pass_mean.values())
        win_results.append({
            "wall_ms": wall_ms,
            "rec_ms": rec_mean,
            "unrec_ms": wall_ms - rec_mean,
            "frames": res.get("framesCaptured", 0),
            "passes_med": pass_med,
            "passes_mean": pass_mean,
            "power_w": p1,
            "sclk": s1,
        })
    return win_results


def summarize_windows(win_results):
    wall_med = median([w["wall_ms"] for w in win_results])
    rec_med = median([w["rec_ms"] for w in win_results])
    unrec_med = median([w["unrec_ms"] for w in win_results])
    wall_jit = (max(w["wall_ms"] for w in win_results) - min(w["wall_ms"] for w in win_results)) * 0.5
    pass_med = {}
    all_names = set().union(*(w["passes_med"].keys() for w in win_results))
    for n in all_names:
        pass_med[n] = median([w["passes_med"].get(n, 0.0) for w in win_results])
    return {
        "wall_ms": wall_med,
        "rec_ms": rec_med,
        "unrec_ms": unrec_med,
        "wall_jit": wall_jit,
        "pass_med": pass_med,
        "power_w": win_results[-1]["power_w"],
        "sclk": win_results[-1]["sclk"],
    }


def measure_settled(vf: Viewfinder, frames: int, windows: int, warmup: int, settle: float = 0.0, max_jit: float = 0.06, max_tries: int = 4):
    """Measure windows, retrying briefly if post-reload async pipeline compilation causes jitter."""
    if settle > 0:
        time.sleep(settle)
    last = None
    for attempt in range(max_tries):
        w = measure_windows(vf, frames, windows, warmup if attempt == 0 else max(20, warmup // 2), settle=0.0)
        st = summarize_windows(w)
        last = st
        if st["wall_jit"] <= max_jit:
            return st
        time.sleep(1.5)
    return last


def dump_and_stat_program(vf: Viewfinder, radv_bin: Path, tmp_dir: Path, name: str, stage: str):
    d = vf.tool("dump_program_binary", name=name, stage=stage)
    raw_spv = Path(d["path"])
    opt_spv = tmp_dir / f"{name}_{stage}.opt.spv"
    subprocess.run(["spirv-opt", "-O", str(raw_spv), "-o", str(opt_spv)], check=True, capture_output=True)
    if stage == "compute":
        r = subprocess.run([str(radv_bin), str(opt_spv)], check=True, capture_output=True, text=True)
        st = parse_radv_stats(r.stdout)
    else:
        other = "vertex" if stage == "fragment" else "fragment"
        d2 = vf.tool("dump_program_binary", name=name, stage=other)
        opt2 = tmp_dir / f"{name}_{other}.opt.spv"
        subprocess.run(["spirv-opt", "-O", str(d2["path"]), "-o", str(opt2)], check=True, capture_output=True)
        v_spv, f_spv = (opt2, opt_spv) if stage == "fragment" else (opt_spv, opt2)
        want_bit = 0x10 if stage == "fragment" else 0x01
        r = subprocess.run([str(radv_bin), "--gfx", str(v_spv), str(f_spv)], check=True, capture_output=True, text=True)
        st = parse_radv_stats(r.stdout, want_stage_bit=want_bit)
    farr, uphi = count_spirv_hazards(opt_spv)
    return {
        "name": name,
        "stage": stage,
        "wave": int(st.get("wave", 0)),
        "vgpr": int(st.get("VGPRs", 0)),
        "prev": int(st.get("Pre-Sched VGPRs", 0)),
        "sgpr": int(st.get("SGPRs", 0)),
        "sps": int(st.get("Spilled SGPRs", 0)),
        "spv": int(st.get("Spilled VGPRs", 0)),
        "ws": int(st.get("Subgroups per SIMD", 0)),
        "scratch": int(st.get("Scratch size", 0)),
        "lds": int(st.get("LDS size", 0)),
        "code_kb": int(st.get("Code size", 0)) / 1024.0,
        "farr": farr,
        "uphi": uphi,
    }


def cardinal_flags(row, is_untimed_fs: bool):
    flags = []
    if row["scratch"] > 0:
        flags.append(f"SCRATCH={row['scratch']}B")
    if row["spv"] > 0:
        flags.append(f"SpV={row['spv']}")
    if row["sps"] > 0:
        flags.append(f"SpS={row['sps']}")
    if row["farr"] > 0:
        flags.append(f"FArr={row['farr']}")
    if row["uphi"] > 0:
        flags.append(f"UPhi={row['uphi']}")
    if is_untimed_fs and row["wave"] == 64 and row["vgpr"] >= 96:
        flags.append(f"W64_REG({row['vgpr']}/{row['ws']}W)")
    if row["code_kb"] >= 40.0 and is_untimed_fs:
        flags.append(f"ICache={row['code_kb']:.0f}KB")
    if row["wave"] == 32 and row["vgpr"] >= 96 and (row["vgpr"] - row["prev"]) <= 2:
        flags.append(f"CLIFF({row['prev']}/{row['vgpr']})")
    return flags


def detect_dark_cardinals(vf: Viewfinder, recorded_passes: dict, unrec_ms: float):
    """Detect active untimed fullscreen passes hiding in unrec + compiler/SPIR-V hazards (zero reload)."""
    progs = vf.tool("list_programs").get("programs", [])
    fs_active = []
    seen = set()
    bloom_passes = []
    for p in progs:
        if p.get("compute"):
            continue
        name = p["name"]
        if FULLSCREEN_PASS_RE.match(name) and name not in seen:
            seen.add(name)
            if BLOOM_FBO_RE.match(name):
                bloom_passes.append(name)
            else:
                fs_active.append(name)

    radv_bin = ensure_radv_stats()
    tmp_dir = Path(tempfile.gettempdir()) / "photon_vk_spv"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    audit_fs = list(fs_active)
    if bloom_passes:
        audit_fs.append(bloom_passes[0])

    print(
        f"\n=== DARK CARDINALS: UNTIMED FULLSCREEN PASSES ({len(fs_active) + len(bloom_passes)} active, "
        f"unrec={unrec_ms:.3f} ms) ==="
    )
    print(
        f"  {'Pass':22s} {'W':>2s} {'VGPR':>4s} {'PreV':>4s} {'SpS':>3s} {'SpV':>3s} "
        f"{'W/S':>3s} {'Scr':>5s} {'CodeKB':>6s} {'FArr':>4s} {'UPhi':>4s}  Flags"
    )
    print("  " + "-" * 96)

    fs_cardinals = []
    for name in audit_fs:
        try:
            row = dump_and_stat_program(vf, radv_bin, tmp_dir, name, "fragment")
            flags = cardinal_flags(row, is_untimed_fs=True)
            label = f"{name} (+{len(bloom_passes)-1} bloom)" if (bloom_passes and name == bloom_passes[0] and len(bloom_passes) > 1) else name
            tag = ", ".join(flags) if flags else "-"
            if flags:
                fs_cardinals.append((label, flags, row))
            print(
                f"  {label:22s} {row['wave']:2d} {row['vgpr']:4d} {row['prev']:4d} "
                f"{row['sps']:3d} {row['spv']:3d} {row['ws']:3d} {row['scratch']:5d} "
                f"{row['code_kb']:6.1f} {row['farr']:4d} {row['uphi']:4d}  {tag}"
            )
        except Exception as e:
            print(f"  {name:22s} ERROR: {e}")

    compute_names = {p["name"] for p in progs if p.get("compute")}
    top_cs = [
        n for n, _ in sorted(recorded_passes.items(), key=lambda kv: -kv[1])
        if n in compute_names
    ][:10]
    shadow_vs = ["shadow_sodium_terrain_solid"] if any(p["name"] == "shadow_sodium_terrain_solid" for p in progs) else []

    print(f"\n=== TIMED HOTSPOT HAZARDS (top {len(top_cs)} compute + shadow VS) ===")
    print(
        f"  {'Pass':28s} {'ms':>6s} {'W':>2s} {'VGPR':>4s} {'PreV':>4s} {'SpS':>3s} "
        f"{'W/S':>3s} {'Scr':>5s} {'CodeKB':>6s} {'FArr':>4s} {'UPhi':>4s}  Flags"
    )
    print("  " + "-" * 102)

    hot_hazards = []
    for name in shadow_vs + top_cs:
        stage = "vertex" if name == "shadow_sodium_terrain_solid" else "compute"
        ms_val = recorded_passes.get("Shadow Terrain solid" if stage == "vertex" else name, 0.0)
        try:
            row = dump_and_stat_program(vf, radv_bin, tmp_dir, name, stage)
            flags = cardinal_flags(row, is_untimed_fs=False)
            if stage == "vertex" and ms_val >= 0.8:
                flags.insert(0, "TOP_PASS_VS_ATOMICS")
            tag = ", ".join(flags) if flags else "-"
            if flags:
                hot_hazards.append((name, ms_val, flags))
            print(
                f"  {name:28s} {ms_val:6.3f} {row['wave']:2d} {row['vgpr']:4d} {row['prev']:4d} "
                f"{row['sps']:3d} {row['ws']:3d} {row['scratch']:5d} {row['code_kb']:6.1f} "
                f"{row['farr']:4d} {row['uphi']:4d}  {tag}"
            )
        except Exception as e:
            print(f"  {name:28s} {ms_val:6.3f} ERROR: {e}")

    print("\nDARK CARDINAL VERDICT:")
    if fs_cardinals:
        print("  Untimed FS suspects: " + "; ".join(f"{n} [{', '.join(fl)}]" for n, fl, _ in fs_cardinals))
    if hot_hazards:
        print("  Timed pass hazards : " + "; ".join(f"{n} ({m:.3f}ms) [{', '.join(fl)}]" for n, m, fl in hot_hazards))
    if unrec_ms >= 1.0:
        print("  Tip: run 'python3 tools/vulkan/vk_diag.py bisect --suite unrec' (1-reload fast bisect, ~25s) for exact ms.")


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


def cmd_profile(vf: Viewfinder, frames: int, windows: int, warmup: int, freeze: bool, nan: bool, cardinals: bool, do_reload: bool = False, settle: float = 2.0):
    if do_reload:
        _reload_and_verify(vf, "profile")
        if settle > 0:
            time.sleep(settle)
    if freeze:
        try:
            vf.tool("control_ticks", action="freeze")
        except Exception as e:
            print(f"freeze note: {e}")

    win_results = measure_windows(vf, frames, windows, warmup)
    for w_idx, w in enumerate(win_results):
        print(
            f"Window {w_idx+1}: frames={int(w['frames'])} wall={w['wall_ms']:.3f} ms "
            f"({1000.0/w['wall_ms']:.1f} FPS) power={w['power_w']}W sclk={w['sclk']}"
        )

    all_names = sorted(
        set().union(*(w["passes_med"].keys() for w in win_results)),
        key=lambda n: -median([w["passes_med"].get(n, 0.0) for w in win_results]),
    )
    print(f"\n=== PASS BREAKDOWN ({len(all_names)} passes) ===")
    sum_all = 0.0
    med_map = {}
    for name in all_names:
        meds = [w["passes_med"].get(name, 0.0) for w in win_results]
        means = [w["passes_mean"].get(name, 0.0) for w in win_results]
        m = median(meds)
        mn = sum(means) / len(means)
        delta = max(meds) - min(meds) if len(meds) > 1 else 0.0
        sum_all += mn
        med_map[name] = m
        print(f"  {name:34s} med={m:7.3f} ms  mean={mn:7.3f} ms  Δ={delta:5.3f}")

    wall_med = median([w["wall_ms"] for w in win_results])
    unrec_ms = wall_med - sum_all
    print(
        f"\nSUMMARY: wall_med={wall_med:.3f} ms ({1000.0/wall_med:.1f} FPS), "
        f"sum_mean={sum_all:.3f} ms, unrec={unrec_ms:.3f} ms"
    )

    if cardinals:
        detect_dark_cardinals(vf, med_map, unrec_ms)

    if nan:
        nan_res = vf.tool("find_nan_source")
        print(f"\nFIND_NAN_SOURCE: {nan_res.get('message')} (affected={nan_res.get('affectedCount')})")


# ---------------------------------------------------------------------------
# 1-Reload Time-Multiplexed Bisection Engine (unrec / shadow / cinema)
# ---------------------------------------------------------------------------

def _reload_and_verify(vf: Viewfinder, label: str):
    res = vf.tool("reload_shaders")
    errs = res.get("errors") or []
    if errs:
        raise RuntimeError(f"Iris reload errors during {label}: {errs[:3]}")


def _get_moon_w_offset(vf: Viewfinder) -> int:
    info = vf.tool("inspect_program", name="deferred2_b", includeUniforms=False, includeBlocks=True, includeBufferVariables=True)
    for bv in info.get("bufferVariables", []):
        if bv.get("name") == "cloud_d1_moon":
            return int(bv["offset"]) + 12
    raise RuntimeError("Could not locate cloud_d1_moon in deferred2_b SSBO")


def _read_fc(vf: Viewfinder, offset: int) -> int:
    res = vf.tool("inspect_ssbo", index=5, offset=offset, bytes=4)
    return int(res["preview"]["uint32"][0])


def _wait_frames(vf: Viewfinder, n: int):
    if n > 0:
        vf.tool("run_actions", actions=[{"type": "wait_frames", "frames": int(n)}])


def _inject_slot_guard(src: str, slot_len: int, n_slots: int, slot_id: int) -> str:
    m = re.search(r"void\s+main\s*\(\s*\)\s*\{", src)
    if not m:
        raise RuntimeError("Could not find 'void main() {'")
    prefix = "" if "uniform int frameCounter;" in src else "uniform int frameCounter;\n"
    idx, end = m.start(), m.end()
    guard = f"\n    if (((frameCounter / {slot_len}) % {n_slots}) == {slot_id}) return;\n"
    return src[:idx] + prefix + src[idx:end] + guard + src[end:]


def _inject_fc_probe_setup(src: str) -> str:
    target = "cloud_d1_moon           = vec4(moon_color, 0.0);"
    if target not in src:
        raise RuntimeError("cloud_d1_moon anchor not found in d1_clouds_setup.csh")
    return src.replace(target, "cloud_d1_moon           = vec4(moon_color, uintBitsToFloat(uint(frameCounter)));", 1)


def _sweep_multiplexed_slots(vf: Viewfinder, n_slots: int, slot_len: int, slot_names: list, frames: int, windows: int, warmup: int, settle: float):
    """After a single reload, wait once for pipeline settle, then capture every slot cleanly."""
    moon_w_off = _get_moon_w_offset(vf)
    # Wait once for Iris async Vulkan pipeline compilation to finish
    if settle > 0:
        time.sleep(settle)
    _wait_frames(vf, 60)

    needed_frames = warmup + frames * windows + 12
    if needed_frames >= slot_len:
        raise RuntimeError(f"slot_len={slot_len} too small for warmup({warmup}) + {windows}x{frames}")

    captured = {}
    max_iters = n_slots * 2 + 4
    for _ in range(max_iters):
        if len(captured) == n_slots:
            break
        fc = _read_fc(vf, moon_w_off)
        slot = (fc // slot_len) % n_slots
        pos = fc % slot_len
        rem = slot_len - pos
        if slot in captured or rem < needed_frames:
            _wait_frames(vf, rem + 4)
            continue
        w = measure_windows(vf, frames, windows, warmup, settle=0.0)
        fc_after = _read_fc(vf, moon_w_off)
        slot_after = (fc_after // slot_len) % n_slots
        if slot_after != slot:
            # Crossed slot boundary (rare jitter); retry on next cycle
            continue
        st = summarize_windows(w)
        captured[slot] = st
        print(
            f"  [slot {slot:2d}/{n_slots-1}] {slot_names[slot]:20s}: "
            f"wall={st['wall_ms']:6.3f} (±{st['wall_jit']:.3f}) rec={st['rec_ms']:6.3f} "
            f"unrec={st['unrec_ms']:6.3f} sh={st['pass_med'].get('Shadow Terrain solid', 0.0):5.3f} {st['sclk']}",
            flush=True,
        )
    return captured


def run_bisect_unrec(vf: Viewfinder, frames: int, windows: int, warmup: int, settle: float):
    n_slots = len(UNREC_SLOTS)
    slot_len = warmup + frames * windows + 45
    slot_names = [s[0] for s in UNREC_SLOTS]

    # Collect original bytes of all touched files
    touched = ["shaders/program/d1_clouds_setup.csh"]
    for _, files in UNREC_SLOTS:
        for f in files:
            if f not in touched:
                touched.append(f)
    originals = {f: (ROOT / f).read_bytes() for f in touched}

    print(f"\n[unrec] 1-reload multiplexed sweep: {n_slots} slots x {slot_len} frames (~{n_slots*slot_len/90:.0f}s) ...", flush=True)
    try:
        # Patch d1_clouds_setup.csh to expose frameCounter in unused cloud_d1_moon.w
        setup_path = ROOT / "shaders/program/d1_clouds_setup.csh"
        setup_path.write_text(_inject_fc_probe_setup(originals["shaders/program/d1_clouds_setup.csh"].decode("utf-8")), encoding="utf-8")

        # Patch each fullscreen FS pass with its slot ID
        for slot_id, (_, files) in enumerate(UNREC_SLOTS):
            for rel in files:
                p = ROOT / rel
                patched = _inject_slot_guard(originals[rel].decode("utf-8"), slot_len, n_slots, slot_id)
                p.write_text(patched, encoding="utf-8")

        _reload_and_verify(vf, "unrec_mux")
        captured = _sweep_multiplexed_slots(vf, n_slots, slot_len, slot_names, frames, windows, warmup, settle)
    finally:
        for rel, data in originals.items():
            (ROOT / rel).write_bytes(data)
        _reload_and_verify(vf, "unrec_restore")

    a1 = captured[0]
    a2 = captured[n_slots - 1]
    base_w = 0.5 * (a1["wall_ms"] + a2["wall_ms"])
    base_r = 0.5 * (a1["rec_ms"] + a2["rec_ms"])
    base_u = 0.5 * (a1["unrec_ms"] + a2["unrec_ms"])
    anchor_d = abs(a2["wall_ms"] - a1["wall_ms"])

    print(f"\n=== UNREC 1-RELOAD BISECTION ATTRIBUTION (base wall={base_w:.3f} ms, rec={base_r:.3f}, unrec={base_u:.3f}, anchor Δ={anchor_d:.3f} ms) ===")
    print(f"  {'Pass':16s} {'Cost(-Δunr)':>11s} {'%unrec':>7s} {'unrec':>7s} {'±jit':>6s} {'Δwall':>8s} {'Δrec':>8s}  Note")
    print("  " + "-" * 86)

    sum_fs = 0.0
    for slot_id in range(1, n_slots - 1):
        name = slot_names[slot_id]
        st = captured.get(slot_id)
        if not st:
            print(f"  {name:16s} MISSED")
            continue
        dw = st["wall_ms"] - base_w
        dr = st["rec_ms"] - base_r
        du = st["unrec_ms"] - base_u
        cost = -du
        pct = (cost / base_u * 100.0) if base_u > 0 else 0.0
        sum_fs += max(0.0, cost)
        note = f"side_effect Δrec={dr:+.3f}" if abs(dr) > 0.03 else ""
        print(f"  {name:16s} {cost:10.3f}m {pct:6.1f}% {st['unrec_ms']:7.3f} {st['wall_jit']:6.3f} {dw:+8.3f} {dr:+8.3f}  {note}")

    resid = base_u - sum_fs
    print("  " + "-" * 86)
    print(f"  {'SUM(FS passes)':16s} {sum_fs:10.3f}m {sum_fs/base_u*100:6.1f}%")
    print(f"  {'RESIDUAL(infra)':16s} {resid:10.3f}m {resid/base_u*100:6.1f}%  (Vulkan barriers, present, mipmaps, HUD, CPU submit)")


def run_bisect_shadow(vf: Viewfinder, frames: int, windows: int, warmup: int, settle: float):
    n_slots = len(SHADOW_SLOTS)
    slot_len = warmup + frames * windows + 45
    slot_expr = f"((frameCounter / {slot_len}) % {n_slots})"

    touched = [
        "shaders/program/d1_clouds_setup.csh",
        "shaders/program/shadow.vsh",
        "shaders/include/lighting/voxel/voxel_update.glsl",
    ]
    originals = {f: (ROOT / f).read_bytes() for f in touched}

    print(f"\n[shadow] 1-reload multiplexed sweep: {n_slots} slots x {slot_len} frames (~{n_slots*slot_len/90:.0f}s) ...", flush=True)
    try:
        (ROOT / touched[0]).write_text(_inject_fc_probe_setup(originals[touched[0]].decode("utf-8")), encoding="utf-8")

        sh_src = originals[touched[1]].decode("utf-8")
        sh_src = sh_src.replace(
            "    update_rt_voxel_grid(",
            f"    if ({slot_expr} != 1) update_rt_voxel_grid(",
            1,
        )
        sh_src = sh_src.replace(
            "    if (has_vertex_animation) {",
            f"    if (has_vertex_animation && {slot_expr} != 5) {{",
            1,
        )
        (ROOT / touched[1]).write_text(sh_src, encoding="utf-8")

        vu_src = originals[touched[2]].decode("utf-8")
        vu_src = vu_src.replace(
            "&& (((cell.x + cell.y + cell.z + frameCounter) & 7) == 0)",
            f"&& (((cell.x + cell.y + cell.z + frameCounter) & 7) == 0) && ({slot_expr} != 2)",
        )
        vu_src = vu_src.replace(
            "    if (is_fixed_shape && (gl_VertexID & 3) != 0) {",
            f"#ifdef PROGRAM_SHADOW\n    if ({slot_expr} == 3) is_fixed_shape = true;\n#endif\n    if (is_fixed_shape && (gl_VertexID & 3) != 0) {{",
            1,
        )
        vu_src = vu_src.replace(
            "    if (existing_voxel < header_bits) {",
            f"#ifdef PROGRAM_SHADOW\n    if (existing_voxel < header_bits && {slot_expr} != 4) {{\n#else\n    if (existing_voxel < header_bits) {{\n#endif",
            1,
        )
        (ROOT / touched[2]).write_text(vu_src, encoding="utf-8")

        _reload_and_verify(vf, "shadow_mux")
        captured = _sweep_multiplexed_slots(vf, n_slots, slot_len, SHADOW_SLOTS, frames, windows, warmup, settle)
    finally:
        for rel, data in originals.items():
            (ROOT / rel).write_bytes(data)
        _reload_and_verify(vf, "shadow_restore")

    a1, a2 = captured[0], captured[n_slots - 1]
    b_sh = 0.5 * (a1["pass_med"].get("Shadow Terrain solid", 0.0) + a2["pass_med"].get("Shadow Terrain solid", 0.0))
    b_w = 0.5 * (a1["wall_ms"] + a2["wall_ms"])
    anchor_d = abs(a2["pass_med"].get("Shadow Terrain solid", 0.0) - a1["pass_med"].get("Shadow Terrain solid", 0.0))

    print(f"\n=== SHADOW TERRAIN SOLID 1-RELOAD BISECTION (base={b_sh:.3f} ms, anchor Δ={anchor_d:.3f} ms) ===")
    print(f"  {'Probe':22s} {'ShadowSolid':>11s} {'Saved(-Δ)':>10s} {'%solid':>7s} {'Δwall':>8s}")
    print("  " + "-" * 64)
    for slot_id in range(1, n_slots - 1):
        name = SHADOW_SLOTS[slot_id]
        st = captured.get(slot_id)
        if not st:
            continue
        sh = st["pass_med"].get("Shadow Terrain solid", 0.0)
        saved = b_sh - sh
        print(f"  {name:22s} {sh:10.3f}m {saved:+9.3f}m {saved/b_sh*100:6.1f}% {st['wall_ms']-b_w:+8.3f}")


def run_bisect_cinema(vf: Viewfinder, frames: int, windows: int, warmup: int, settle: float):
    base_a1 = measure_settled(vf, frames, windows, warmup, settle=0.0)
    try:
        res = vf.tool("set_shader_options", options={"POSTFX_MODE": "POSTFX_MODE_MOVIE"})
        if res.get("errors"):
            raise RuntimeError(f"Movie reload errors: {res['errors'][:2]}")
        movie = measure_settled(vf, frames, windows, warmup, settle)
    finally:
        vf.tool("set_shader_options", options={"POSTFX_MODE": "POSTFX_MODE_GAMEPLAY"})
    base_a2 = measure_settled(vf, frames, windows, warmup, settle)
    bw = 0.5 * (base_a1["wall_ms"] + base_a2["wall_ms"])
    br = 0.5 * (base_a1["rec_ms"] + base_a2["rec_ms"])
    bu = 0.5 * (base_a1["unrec_ms"] + base_a2["unrec_ms"])
    c4 = base_a1["pass_med"].get("composite4_a", 0.0) + base_a1["pass_med"].get("composite4_b", 0.0)
    print(f"\n=== CINEMA (POSTFX_MODE_MOVIE) COST SUMMARY ===")
    print(f"  Gameplay (OFF): wall={bw:.3f} ms  (idle camera histogram c4_a+c4_b={c4:.3f} ms, DOF/FFT/MB=0.000 ms)")
    print(
        f"  Movie    (ON) : wall={movie['wall_ms']:.3f} ms  "
        f"(+Δwall={movie['wall_ms']-bw:+.3f} ms, +Δrec={movie['rec_ms']-br:+.3f}, +Δunrec={movie['unrec_ms']-bu:+.3f})"
    )


def run_bisect_blocklight(vf: Viewfinder, frames: int, windows: int, warmup: int, settle: float):
    n_slots = len(BLOCKLIGHT_SLOTS)
    slot_len = warmup + frames * windows + 45

    touched = [
        "shaders/program/d1_clouds_setup.csh",
        "shaders/program/shadows/blocklight_trace_temporal.csh",
        "shaders/include/lighting/rt/entity_grid.glsl",
    ]
    originals = {f: (ROOT / f).read_bytes() for f in touched}
    print(f"\n[blocklight] 1-reload multiplexed sweep: {n_slots} slots x {slot_len} frames (~{n_slots*slot_len/80:.0f}s) ...", flush=True)
    try:
        setup_path = ROOT / "shaders/program/d1_clouds_setup.csh"
        setup_path.write_text(_inject_fc_probe_setup(originals["shaders/program/d1_clouds_setup.csh"].decode("utf-8")), encoding="utf-8")

        slot_expr = f"((frameCounter / {slot_len}) % {n_slots})"

        bl_rel = "shaders/program/shadows/blocklight_trace_temporal.csh"
        bl_src = originals[bl_rel].decode("utf-8")
        patches_bl = [
            (
                "if (has_entities && float(ray_meta.x) > 0.005 && max_of(vec3(vis_trans)) > 1e-4) {",
                f"if (has_entities && float(ray_meta.x) > 0.005 && max_of(vec3(vis_trans)) > 1e-4 && ({slot_expr} != 1)) {{",
                1,
            ),
            (
                "vec4 vvis = skip_static_dda ? vec4(1.0, 1.0, 1.0, -1.0) : trace_blocklight_voxel_vis(",
                f"vec4 vvis = (skip_static_dda || ({slot_expr} == 3)) ? vec4(1.0, 1.0, 1.0, -1.0) : trace_blocklight_voxel_vis(",
                2,
            ),
            (
                "if (cell_cnt > 0) {\n                        int ex_n",
                f"if (cell_cnt > 0 && ({slot_expr} != 4)) {{\n                        int ex_n",
                1,
            ),
            (
                "int s_end = cell_cnt + int(frameCounter < -1);",
                f"int s_end = (({slot_expr} == 5) ? min(cell_cnt, 1) : cell_cnt) + int(frameCounter < -1);",
                1,
            ),
            (
                "BlocklightHistorySample hist = gather_blocklight_history(",
                f"if ({slot_expr} == 6) {{ bl_store_history(texel, full_size, bank, center_raw.rgb, 0.0, 0.0, 1.0, 0.0, vec3(0.0, 1.0, 0.0), true, false, fol_hint, false); return; }}\n    BlocklightHistorySample hist = gather_blocklight_history(",
                1,
            ),
        ]
        for target, repl, cnt in patches_bl:
            if target not in bl_src:
                raise RuntimeError(f"blocklight bisect anchor not found: {target}")
            bl_src = bl_src.replace(target, repl, cnt)
        (ROOT / bl_rel).write_text(bl_src, encoding="utf-8")

        eg_rel = "shaders/include/lighting/rt/entity_grid.glsl"
        eg_src = originals[eg_rel].decode("utf-8")
        patches_eg = [
            (
                "uint k_end = cnt + uint(t_exit < -1.0);",
                f"uint k_end = (({slot_expr} == 2) ? 0u : cnt) + uint(t_exit < -1.0);",
                1,
            ),
        ]
        for target, repl, cnt in patches_eg:
            if target not in eg_src:
                raise RuntimeError(f"entity_grid bisect anchor not found: {target}")
            eg_src = eg_src.replace(target, repl, cnt)
        (ROOT / eg_rel).write_text(eg_src, encoding="utf-8")

        _reload_and_verify(vf, "blocklight_mux")
        captured = _sweep_multiplexed_slots(vf, n_slots, slot_len, BLOCKLIGHT_SLOTS, frames, windows, warmup, settle)
    finally:
        for rel, data in originals.items():
            (ROOT / rel).write_bytes(data)
        _reload_and_verify(vf, "blocklight_restore")

    a1, a2 = captured[0], captured[n_slots - 1]
    b_d3h = 0.5 * (a1["pass_med"].get("deferred3_h", 0.0) + a2["pass_med"].get("deferred3_h", 0.0))
    b_w = 0.5 * (a1["wall_ms"] + a2["wall_ms"])
    anchor_d = abs(a2["pass_med"].get("deferred3_h", 0.0) - a1["pass_med"].get("deferred3_h", 0.0))

    print(f"\n=== DEFERRED3_H 1-RELOAD BISECTION (base={b_d3h:.3f} ms, anchor Δ={anchor_d:.3f} ms) ===")
    print(f"  {'Probe':22s} {'d3_h (ms)':>10s} {'Saved(-Δ)':>10s} {'%d3_h':>7s} {'Δwall':>8s}")
    print("  " + "-" * 64)
    for slot_id in range(1, n_slots - 1):
        name = BLOCKLIGHT_SLOTS[slot_id]
        st = captured.get(slot_id)
        if not st:
            continue
        d3h = st["pass_med"].get("deferred3_h", 0.0)
        saved = b_d3h - d3h
        print(f"  {name:22s} {d3h:9.3f}m {saved:+9.3f}m {saved/max(b_d3h,1e-6)*100:6.1f}% {st['wall_ms']-b_w:+8.3f}")


def cmd_bisect(vf: Viewfinder, suite: str, frames: int, windows: int, warmup: int, settle: float):
    try:
        vf.tool("control_ticks", action="freeze")
    except Exception as e:
        print(f"freeze note: {e}")

    suites = ["unrec", "shadow"] if suite == "all" else [suite]
    for s in suites:
        if s == "unrec":
            run_bisect_unrec(vf, frames, windows, warmup, settle)
        elif s == "shadow":
            run_bisect_shadow(vf, frames, windows, warmup, settle)
        elif s == "cinema":
            run_bisect_cinema(vf, frames, windows, warmup, settle)
        elif s == "blocklight":
            run_bisect_blocklight(vf, frames, windows, warmup, settle)


def main():
    ap = argparse.ArgumentParser(description="Live Iris Vulkan diagnostics, profiler, dark-cardinal detector & 1-reload bisector.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show environment, shaderpack, render state, and errors")

    p_prof = sub.add_parser("profile", help="Run locked-clock pass breakdown + zero-reload dark-cardinal detection")
    p_prof.add_argument("--frames", type=int, default=50)
    p_prof.add_argument("--windows", type=int, default=2)
    p_prof.add_argument("--warmup", type=int, default=30)
    p_prof.add_argument("--no-freeze", action="store_true")
    p_prof.add_argument("--nan", action="store_true")
    p_prof.add_argument("--no-cardinals", action="store_true", help="Skip automatic dark-cardinal RADV audit")
    p_prof.add_argument("--reload", action="store_true", help="Reload shaders before profiling")
    p_prof.add_argument("--settle", type=float, default=2.0)

    p_bis = sub.add_parser("bisect", help="Run 1-reload time-multiplexed bisection (unrec / shadow / cinema / blocklight / all)")
    p_bis.add_argument("--suite", choices=["unrec", "shadow", "cinema", "blocklight", "all"], default="unrec")
    p_bis.add_argument("--frames", type=int, default=40)
    p_bis.add_argument("--windows", type=int, default=2)
    p_bis.add_argument("--warmup", type=int, default=15)
    p_bis.add_argument("--settle", type=float, default=3.0)

    args = ap.parse_args()
    vf = Viewfinder()
    if args.cmd == "info":
        cmd_info(vf)
    elif args.cmd == "profile":
        cmd_profile(vf, args.frames, args.windows, args.warmup, not args.no_freeze, args.nan, not args.no_cardinals, args.reload, args.settle)
    elif args.cmd == "bisect":
        cmd_bisect(vf, args.suite, args.frames, args.windows, args.warmup, args.settle)


if __name__ == "__main__":
    main()

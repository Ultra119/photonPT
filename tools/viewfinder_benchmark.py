"""Run a Photon GPU ablation matrix through Viewfinder's local MCP server."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
from statistics import median, quantiles
import subprocess
import sys
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:7150/mcp"
POSE = {"x", "y", "z", "yaw", "pitch"}
TIMING_RING_CAPACITY = 50  # Viewfinder 2.1.4+26.3
COMPUTE = re.compile(r"(?:begin|shadowcomp|prepare|deferred|composite)\d*_[a-z]$")

BASE = {
    "RTGI_RESOLUTION": "1",
    "RTGI_RAY_COUNT": "1",
    "PT_BOUNCES": "2",
    "RT_CLIPMAP_SIZE": "256",
    "RTGI_EMITTER_SAMPLING": True,
    "RTGI_RESTIR_DI": True,
    "RTGI_RESTIR_GI": True,
    "RTGI_WORLD_CACHE": True,
    "RTGI_STBN": True,
    "RTGI_SPATIAL_FALLBACK": "1",
    "RT_AO_STRENGTH": "0.50",
    "RT_AO_RAYS": "4",
    "shadowMapResolution": "2048",
    "shadowDistance": "128.0",
    "SHADOW_COLOR": True,
    "ENVIRONMENT_REFLECTIONS": True,
    "SSR_RAY_COUNT": "2",
    "VL": True,
    "AIR_FOG_COLORED_LIGHT_SHAFTS": False,
    "CLOUDS_TEMPORAL_UPSCALING": "4",
    "WATER_CAUSTICS": False,
    "WATER_PARALLAX": True,
    "TAAU": False,
    "TAAU_RENDER_SCALE": "0.75",
}

NO_REUSE = dict(RTGI_RESTIR_DI=False, RTGI_RESTIR_GI=False, RTGI_WORLD_CACHE=False)
CASES = {
    "quarter": dict(RTGI_RESOLUTION="0"),
    "native": dict(RTGI_RESOLUTION="2"),
    "rays2": dict(RTGI_RAY_COUNT="2"),
    "rays4": dict(RTGI_RAY_COUNT="4"),
    "native2": dict(RTGI_RESOLUTION="2", RTGI_RAY_COUNT="2"),
    "bounce1": dict(PT_BOUNCES="1"),
    "bounce3": dict(PT_BOUNCES="3"),
    "volume96": dict(RT_CLIPMAP_SIZE="96"),
    "volume128": dict(RT_CLIPMAP_SIZE="128"),
    "volume384": dict(RT_CLIPMAP_SIZE="384"),
    "volume512": dict(RT_CLIPMAP_SIZE="512"),
    "no_di": dict(RTGI_RESTIR_DI=False),
    "no_gi_reuse": dict(RTGI_RESTIR_GI=False),
    "no_cache": dict(RTGI_WORLD_CACHE=False),
    "no_reuse": NO_REUSE,
    "no_emitter": dict(NO_REUSE, RTGI_EMITTER_SAMPLING=False),
    "no_ao": dict(RT_AO_STRENGTH="0.00"),
    "taau": dict(TAAU=True),
    "native_taau": dict(RTGI_RESOLUTION="2", TAAU=True),
    "shadow_far": dict(shadowDistance="192.0"),
    "shadow_4k": dict(shadowMapResolution="4096"),
    "no_colored_shadows": dict(SHADOW_COLOR=False),
    "no_reflections": dict(ENVIRONMENT_REFLECTIONS=False),
    "no_volumetrics": dict(VL=False),
    "cloud_half": dict(CLOUDS_TEMPORAL_UPSCALING="2"),
    "colored_shafts": dict(AIR_FOG_COLORED_LIGHT_SHAFTS=True),
    "water_caustics": dict(WATER_CAUSTICS=True),
    "no_water_parallax": dict(WATER_PARALLAX=False),
    "chunks21": {},
}

GROUPS = {
    "clear": ("Clear textures",),
    "shadow": ("Shadow Terrain solid", "Shadow Terrain translucent", "Shadow Entities"),
    "emitter": tuple(f"deferred_{suffix}" for suffix in "abcdefg"),
    "trace": ("deferred1_a", "deferred1_b", "deferred1_c"),
    "reuse": ("deferred1_d", "deferred1_e"),
    "cache": ("deferred1_f",),
    "temporal": ("deferred2_a",),
    "filter": tuple(f"deferred3_{suffix}" for suffix in "abcd"),
    "lighting": ("deferred/deferred4",),
    "fog": ("composite/composite",),
}
PHOTON_PASSES = {"deferred/deferred1", "deferred1_a", "deferred2_a", "deferred3_d"}


class Viewfinder:
    def __init__(self):
        self.session = None
        self.version = "2025-03-26"
        self.request_id = 0
        result = self.rpc("initialize", {
            "protocolVersion": self.version,
            "capabilities": {},
            "clientInfo": {"name": "photon-gpu-benchmark", "version": "1"},
        })
        self.version = result["protocolVersion"]
        self.server = result["serverInfo"]
        self.rpc("notifications/initialized", {}, notification=True)

    def rpc(self, method, params, *, notification=False):
        self.request_id += 1
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            payload["id"] = self.request_id
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "MCP-Protocol-Version": self.version,
        }
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        request = Request(URL, json.dumps(payload).encode(), headers)
        with urlopen(request, timeout=240) as response:
            self.session = response.headers.get("Mcp-Session-Id", self.session)
            raw = response.read().decode()
        if notification:
            return None
        if raw.lstrip().startswith("{"):
            result = json.loads(raw)
        else:
            messages = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]
            result = next(message for message in messages if message.get("id") == self.request_id)
        if "error" in result:
            raise RuntimeError(f"{method}: {result['error']}")
        return result["result"]

    def tool(self, name, /, **arguments):
        response = self.rpc("tools/call", {"name": name, "arguments": arguments})
        data = response.get("structuredContent")
        if data is None or response.get("isError") or data.get("success") is False:
            detail = data if data is not None else response.get("content")
            raise RuntimeError(f"{name}: {json.dumps(detail, ensure_ascii=True)[:3500]}")
        return data

    def actions(self, *actions):
        result = self.tool("run_actions", actions=actions)
        return [step["result"] for step in result["actionResults"]]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def check_options(expected, actual):
    mismatches = {key: (value, actual.get(key)) for key, value in expected.items() if actual.get(key) != value}
    if mismatches:
        raise RuntimeError(f"Iris did not apply the requested options (requested, effective): {mismatches}")


def gpu_memory(pid):
    if pid is None:
        return None
    command = (
        "Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
        f'-Filter "Name LIKE \'pid_{pid}_%\'" | '
        "Select-Object Name,DedicatedUsage,SharedUsage,TotalCommitted,LocalUsage,NonLocalUsage | "
        "ConvertTo-Json -Compress"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command], capture_output=True,
            text=True, timeout=8, check=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        parsed = json.loads(result.stdout) if result.stdout.strip() else []
        return parsed if isinstance(parsed, list) else [parsed]
    except (AttributeError, OSError, ValueError, subprocess.SubprocessError) as error:
        return {"error": str(error)}


def profile_window(client, frames):
    result = client.tool("profile_frames", frames=frames, maxSeconds=45, includeSamples=True)
    passes = result["passes"]
    if not result["complete"] or result["framesCaptured"] != frames or not PHOTON_PASSES <= passes.keys():
        raise RuntimeError(f"Incomplete or non-Photon capture: {result['message']}")
    if any(len(passes[name]["samples"]) != frames for name in PHOTON_PASSES):
        raise RuntimeError("A required Photon pass did not have exactly one sample per frame")
    return result


def summarize(profiles):
    windows = []
    samples_by_pass = {}
    excluded = set()
    for profile in profiles:
        passes = profile["passes"]
        frames = profile["framesCaptured"]
        per_frame = {name: sum(timing["samples"]) / frames / 1e6 for name, timing in passes.items()}
        row = {group: sum(per_frame.get(name, 0) for name in names) for group, names in GROUPS.items()}
        row["deferred1"] = per_frame["deferred/deferred1"]
        row["cloud_trace_residual"] = row["deferred1"] - row["trace"] - row["reuse"] - row["cache"]
        row["deferred2"] = per_frame.get("deferred/deferred2", 0)
        row["deferred3"] = per_frame.get("deferred/deferred3", 0)
        row["ao_residual"] = row["deferred3"] - row["filter"]
        row["wall_profile_ms_per_frame"] = profile["request"]["executionMillis"] / frames
        leaves = [name for name in passes if not COMPUTE.fullmatch(name)]
        uncapped = [name for name in leaves if passes[name]["sampleCount"] < TIMING_RING_CAPACITY]
        excluded.update(set(leaves) - set(uncapped))
        row["covered"] = sum(per_frame[name] for name in uncapped)
        windows.append(row)
        for name, timing in passes.items():
            samples_by_pass.setdefault(name, []).extend(timing["samples"])

    summary = {key: median(window[key] for window in windows) for key in windows[0]}
    summary["covered_min"] = min(window["covered"] for window in windows)
    summary["covered_max"] = max(window["covered"] for window in windows)
    summary["trace_p95"] = quantiles(samples_by_pass["deferred1_a"], n=20, method="inclusive")[-1] / 1e6
    pass_stats = {
        name: {
            "median_ms": median(samples) / 1e6,
            "p95_ms": quantiles(samples, n=20, method="inclusive")[-1] / 1e6 if len(samples) > 1 else samples[0] / 1e6,
            "samples": len(samples),
        }
        for name, samples in samples_by_pass.items()
    }
    return summary, windows, pass_stats, sorted(excluded)


def make_plan(scenes, cases, seed, spacing):
    order = list(dict.fromkeys(
        label for scene in scenes
        for label in (cases if scene.get("cases", ["*"]) == ["*"] else scene["cases"])
    ))
    random.Random(seed).shuffle(order)
    plan = ["anchor"]
    for start in range(0, len(order), spacing):
        plan.extend(order[start:start + spacing])
        plan.append("anchor")
    return plan


def benchmark_case(client, args, scene, label, sequence, previous_chunks, configure, view):
    options = BASE | CASES.get(label, {})
    distance = 21 if label == "chunks21" else args.distance
    actions = []
    if distance != previous_chunks:
        actions.append({"type": "set_render_settings", "renderDistance": distance})
    if view is not None:
        actions.append({"type": "set_scene", **view})
    if configure:
        actions.append({"type": "set_shader_options", "options": options})
    warmup = args.warmup if distance == previous_chunks else max(args.warmup, 240)
    actions.append({"type": "wait_frames", "frames": warmup, "maxSeconds": 90})
    started = time.monotonic()
    results = client.actions(*actions)
    setup_seconds = time.monotonic() - started
    if configure:
        check_options(options, results[-2]["config"])
    if distance != previous_chunks:
        settings = client.tool("get_render_settings")["settings"]
        if settings["renderDistance"] != distance or settings["effectiveRenderDistance"] != distance:
            raise RuntimeError(f"Ineffective render distance: {settings}")

    window_count = scene.get("windows_by_case", {}).get(label, args.windows)
    profiles = [profile_window(client, args.frames) for _ in range(window_count)]
    summary, windows, passes, excluded = summarize(profiles)
    result = {
        "scene": scene["name"], "case": label, "sequence": sequence,
        "options": options, "render_distance": distance, "warmup_frames": warmup,
        "summary_ms": summary, "windows_ms": windows, "pass_stats": passes,
        "excluded_saturated_leaves": excluded, "profiles": profiles, "gpu_memory": gpu_memory(args.pid),
        "setup_seconds": setup_seconds,
    }
    diagnostics = client.tool("get_diagnostics")
    result["render"] = {
        key: diagnostics["render"].get(key) for key in ("settings", "window", "mainRenderTarget", "fps")
    }
    if result["render"]["settings"]["effectiveRenderDistance"] != distance:
        raise RuntimeError(f"Effective render distance changed during capture: {result['render']['settings']}")
    result["pipeline_class"] = diagnostics["shaderpack"].get("pipelineSimpleName")
    result["diagnostics"] = diagnostics["errors"]
    if result["pipeline_class"] != "IrisRenderingPipeline":
        raise RuntimeError(f"Iris rendering pipeline changed: {diagnostics['errors']}")
    result["custom_images"] = [
        {key: image.get(key) for key in (
            "name", "textureId", "targetName", "width", "height", "depth", "internalFormat", "formatName",
        )}
        for image in diagnostics["textures"]["images"]
    ]
    result["ssbos"] = diagnostics["ssbos"]["buffers"]
    if args.capture:
        try:
            if sequence == 1 or label in {"volume96", "volume512"}:
                size = int(options["RT_CLIPMAP_SIZE"])
                leaf_dim, leaf_height = size // 8, min(size, 128) // 8
                root_word = leaf_dim * leaf_dim * leaf_height * 16
                while leaf_dim > 1 or leaf_height > 1:
                    root_word += leaf_dim * leaf_dim * leaf_height
                    leaf_dim, leaf_height = (leaf_dim + 1) // 2, (leaf_height + 1) // 2
                result["emitter_root"] = client.tool(
                    "inspect_texture", name="rtgi_emitter_index_img", samples=1,
                    x=root_word % 1024, y=root_word // 1024, z=0,
                )
            if sequence == 1:
                result["screenshot"] = client.tool("capture_frame", frames=1)
        except (OSError, RuntimeError, ValueError) as error:
            result["probe_error"] = str(error)
    return result


def restore(client, pack, initial, stored_options, settings, pose, resume):
    errors = []

    def attempt(operation, *arguments, **kwargs):
        try:
            return operation(*arguments, **kwargs)
        except Exception as error:
            errors.append(str(error))
            return None

    def restore_file():
        if stored_options is None:
            pack.unlink(missing_ok=True)
        else:
            pack.write_bytes(stored_options)

    attempt(restore_file)
    if attempt(client.tool, "reload_shaders") is not None:
        current = attempt(client.tool, "list_shaderpacks")
        if current:
            effective = current["config"]
            changed = {name: value for name, value in initial.items() if name in effective and effective[name] != value}
            if changed:
                restored = attempt(client.tool, "set_shader_options", options=changed)
                if restored:
                    attempt(check_options, changed, restored["config"])
                attempt(restore_file)
    attempt(client.tool, "set_render_settings", **{key: int(settings[key]) for key in ("renderDistance", "fov")})
    if pose:
        attempt(client.tool, "set_scene", **pose)
    if resume:
        attempt(client.tool, "control_ticks", action="resume")
    return errors


def run(args, specification):
    client = Viewfinder()
    initial = client.tool("list_shaderpacks")
    diagnostics = client.tool("get_diagnostics")
    if initial["current"] != args.pack or not initial["enabled"]:
        raise RuntimeError(f"Activate {args.pack!r} in Iris before running the benchmark")
    if unknown := BASE.keys() - initial["config"].keys():
        raise RuntimeError(f"Missing Photon options in the running Iris pack: {sorted(unknown)}")
    game = Path(diagnostics["environment"]["gameDirectory"])
    option_file = game / "shaderpacks" / f"{args.pack}.txt"
    pack_path = Path(diagnostics["shaderpack"]["path"]).resolve(strict=True)
    if not (game / "shaderpacks").is_dir() or pack_path != ROOT:
        raise RuntimeError(f"Expected this Photon checkout to be mounted as the active pack, got {pack_path}")
    saved_options = option_file.read_bytes() if option_file.exists() else None
    settings = diagnostics["render"]["settings"]
    args.output.mkdir(parents=True, exist_ok=False)
    if saved_options is not None:
        (args.output / "iris-options-before.txt").write_bytes(saved_options)
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "shader_changes": subprocess.check_output(["git", "status", "--porcelain", "--", "shaders"], cwd=ROOT, text=True),
        "mcp_server": client.server, "initial_diagnostics": diagnostics,
        "initial_options": initial["config"], "specification": specification,
        "arguments": vars(args) | {"output": str(args.output), "scenes": str(args.scenes)},
    }
    write_json(args.output / "manifest.json", manifest)

    pose = None
    failed = 0
    stop_reason = None
    try:
        scene_actions = [{"type": "control_ticks", "action": "freeze"}]
        if saved_pose := specification.get("restore"):
            scene_actions.append({"type": "set_scene", **saved_pose})
        setup = client.actions(*scene_actions)
        if saved_pose:
            pose = {key: setup[-1][key] for key in POSE}
            write_json(args.output / "pose-before.json", pose)
        client.tool("set_render_settings", renderDistance=args.distance, fov=args.fov)
        client.tool("set_shader_options", reset=True, options={})
        base_diagnostics = client.tool("get_diagnostics")
        viewport = base_diagnostics["render"]["mainRenderTarget"]
        distance = args.distance

        with (args.output / "runs.jsonl").open("w", encoding="utf-8") as raw, \
                (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as table:
            writer = None
            scenes = specification["scenes"]
            previous_scene = None
            for sequence, label in enumerate(make_plan(scenes, args.cases, args.seed, args.anchor_every), 1):
                configure = True
                for scene in scenes:
                    selected = scene.get("cases", ["*"])
                    if label != "anchor" and label not in (args.cases if selected == ["*"] else selected):
                        continue
                    view = pose | scene.get("view", {}) if pose and scene["name"] != previous_scene else None
                    print(f"{scene['name']} {sequence:02d} {label}", end="  ", flush=True)
                    try:
                        result = benchmark_case(client, args, scene, label, sequence, distance, configure, view)
                        if result["render"]["mainRenderTarget"] != viewport:
                            raise RuntimeError(f"Framebuffer size changed during capture: {result['render']}")
                        row = {key: result[key] for key in ("scene", "case", "sequence", "render_distance")}
                        row |= {key: round(value, 5) for key, value in result["summary_ms"].items()}
                        if writer is None:
                            writer = csv.DictWriter(table, row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                        table.flush()
                        print(f"{row['covered']:.2f} ms covered, {row['trace']:.2f} ms trace", flush=True)
                    except (OSError, RuntimeError, KeyError, ValueError) as error:
                        failed += 1
                        distance = None
                        previous_scene = None
                        configure = True
                        result = {"scene": scene["name"], "case": label, "sequence": sequence, "error": str(error)}
                        print(f"FAILED {error}", flush=True)
                    else:
                        distance = result["render_distance"]
                        previous_scene = scene["name"]
                        configure = False
                    raw.write(json.dumps(result, ensure_ascii=True) + "\n")
                    raw.flush()
                    if "error" in result and label == "anchor":
                        raise RuntimeError("Anchor failed. See runs.jsonl for the capture error.")
                    memory = result.get("gpu_memory")
                    if args.max_shared_gib is not None and isinstance(memory, list) and memory:
                        shared_gib = sum(gpu["SharedUsage"] for gpu in memory) / 2**30
                        if shared_gib >= args.max_shared_gib:
                            stop_reason = f"WDDM shared usage reached {shared_gib:.2f} GiB after {scene['name']} {label}"
                            raise RuntimeError(stop_reason)
    finally:
        errors = restore(client, option_file, initial["config"], saved_options, settings, pose, not args.leave_frozen)
        write_json(args.output / "restore.json", {"errors": errors, "case_failures": failed, "stop_reason": stop_reason})
        if errors:
            print(f"Live state restoration errors: {errors}", file=sys.stderr)
    return int(bool(failed or errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-cases", action="store_true", help="print the ablation settings and exit")
    parser.add_argument("--output", type=Path, help="new directory for raw MCP profiles and the CSV summary")
    parser.add_argument("--scenes", type=Path, help="JSON with scenes/name/view/cases and a restore yaw and pitch")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--pack", default="photon", help="active Iris directory pack mounted to this checkout")
    parser.add_argument("--distance", type=int, default=14)
    parser.add_argument("--fov", type=int, default=63)
    parser.add_argument("--warmup", type=int, default=144)
    parser.add_argument("--frames", type=int, default=24, help="frames per timing window, capped at 24 to preserve common double draws")
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--anchor-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=117)
    parser.add_argument("--pid", type=int, help="Minecraft PID for optional Windows WDDM memory snapshots")
    parser.add_argument("--max-shared-gib", type=float, help="stop after a capture reaches this WDDM shared memory limit")
    parser.add_argument("--capture", action="store_true", help="capture one screenshot for the first anchor of each scene")
    parser.add_argument("--leave-frozen", action="store_true", help="leave ticks frozen if they started frozen")
    args = parser.parse_args()
    if args.list_cases:
        print(json.dumps({"anchor": BASE, **CASES, "chunks21": {"renderDistance": 21}}, indent=2))
        return 0
    if args.output is None or args.output.exists():
        parser.error("--output must name a new directory")
    if args.max_shared_gib is not None and (args.pid is None or not args.max_shared_gib > 0):
        parser.error("--max-shared-gib needs a positive limit and a Minecraft --pid")
    if not 8 <= args.frames <= 24 or not 1 <= args.windows or not 1 <= args.anchor_every or not 1 <= args.warmup <= 600:
        parser.error("use 8â€“24 frames, at least one window and variant per anchor interval, and 1â€“600 warmup frames")
    specification = json.loads(args.scenes.read_text(encoding="utf-8-sig")) if args.scenes else {"scenes": [{"name": "current"}]}
    if not specification.get("scenes") or specification.get("restore", {}).keys() - POSE:
        parser.error("supply at least one scene and use only x/y/z/yaw/pitch in restore")
    names = set()
    for scene in specification["scenes"]:
        if not scene["name"] or scene["name"] in names:
            parser.error("scene names must be nonempty and unique")
        names.add(scene["name"])
        if "view" in scene and (scene["view"].keys() - POSE or not {"yaw", "pitch"} <= specification.get("restore", {}).keys()):
            parser.error("camera scenes accept only x/y/z/yaw/pitch and require the original yaw and pitch in restore")
        cases = scene.get("cases", ["*"])
        if cases != ["*"] and set(cases) - CASES.keys():
            parser.error("scene cases must be benchmark case names or a single '*'")
        overrides = scene.get("windows_by_case", {})
        if overrides.keys() - {"anchor", *CASES} or any(type(count) is not int or count < 1 for count in overrides.values()):
            parser.error("windows_by_case requires known cases and positive integer capture counts")
    try:
        return run(args, specification)
    except (OSError, RuntimeError, KeyError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

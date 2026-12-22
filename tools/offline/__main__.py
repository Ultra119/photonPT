"""Repeatable, headless shader previews. See docs/testing/offline.md."""

import argparse
import hashlib
import html
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil

import numpy as np

from runtime import ROOT, Renderer, read_png, write_png

SUITES = ("clouds", "lighting_parity")
SCENES = ROOT / "tests/offline"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=SUITES)
    p.add_argument("--list", action="store_true", help="show available scenes and exit")
    p.add_argument("--only", nargs="+", help="scene names in capture order")
    p.add_argument("--output", type=Path, help="new output directory")
    p.add_argument("--compare", type=Path, help="previous run with matching scenes")
    p.add_argument("--verify", action="store_true", help="run suite-specific numerical checks first")
    p.add_argument("--define", action="append", default=[], help="check.py override, repeatable")
    p.add_argument("--size", type=int, nargs=2, default=[640, 360], metavar=("WIDTH", "HEIGHT"))
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--exposure", type=float, default=0.62)
    p.add_argument("--camera", type=float, nargs=5, metavar=("X", "Y", "Z", "YAW", "PITCH"))
    p.add_argument("--fov", type=float, default=96, help="horizontal field of view in degrees")
    p.add_argument("--time", type=int, help="absolute world ticks")
    p.add_argument("--weather", choices=["clear", "rain", "thunder"])
    p.add_argument("--mode", choices=["realtime", "pt-reference", "high-steps"], default="realtime",
                   help="clouds render mode (realtime, pt-reference, or high-steps)")
    p.add_argument("--frames", type=int, default=1)
    p.add_argument("--step", type=int, default=100, help="ticks between captures")
    p.add_argument("--move", type=float, nargs=3, metavar=("DX", "DY", "DZ"),
                   help="camera displacement in blocks per capture")
    args = p.parse_args()
    scenes = json.loads((SCENES / (args.suite + ".json")).read_text(encoding="utf8"))
    by_name = {s["name"]: s for s in scenes}
    if len(by_name) != len(scenes) or any(not re.fullmatch(r"[\w-]+", n) for n in by_name):
        p.error("scene names must be unique and contain only letters, digits, _ or -")
    if args.list:
        for s in scenes:
            print(s["name"], s["time"], s["weather"], s["camera"])
        p.exit()
    if not args.output or args.output.exists():
        p.error("--output must specify a new directory")
    if min(*args.size, args.samples, args.frames) < 1 or math.prod(args.size) > 4096**2:
        p.error("use positive counts and dimensions, at most 16 megapixels")
    if args.step < 0 or (args.move and not all(map(math.isfinite, args.move))):
        p.error("use nonnegative tick steps and finite camera displacements")
    if not 0 < args.fov < 180 or not 0 < args.exposure < math.inf or (args.time or 0) < 0:
        p.error("invalid fov, exposure or world time")
    if args.camera and (not all(map(math.isfinite, args.camera)) or abs(args.camera[4]) > 90):
        p.error("invalid camera coordinates or pitch")
    names = args.only or list(by_name)
    if not set(names) <= by_name.keys() or len(set(names)) != len(names):
        p.error("unknown or repeated scene name, see --list")
    selected = []
    for name in names:
        scene = dict(by_name[name], size=args.size, samples=args.samples, exposure=args.exposure,
                     fov=args.fov)
        for key in ("camera", "time", "weather"):
            if getattr(args, key) is not None:
                scene[key] = getattr(args, key)
        for i in range(args.frames):
            label = name if args.frames == 1 else f"{name}-{i:04}"
            camera = scene["camera"].copy()
            if args.move:
                for axis, delta in enumerate(args.move):
                    camera[axis] += i * delta
            selected.append(dict(scene, name=label, time=scene["time"] + i * args.step, camera=camera))
    if args.compare:
        old = json.loads((args.compare / "results.json").read_text(encoding="utf8"))
        if old["suite"] != args.suite or any(s not in old["scenes"] for s in selected):
            p.error("baseline suite, camera, weather, clock, or capture settings differ")
    return args, selected


def main():
    args, scenes = arguments()
    os.environ.setdefault("NO_INJECT", "shadowtex0")
    suite = importlib.import_module(args.suite)
    if args.suite == "clouds" and args.mode != "realtime":
        source = suite.source(args.define, mode=args.mode)
    else:
        source = suite.source(args.define)
    out = args.output
    out.mkdir(parents=True)
    renderer = Renderer(source)
    report = dict(suite=args.suite, mode=args.mode, renderer=renderer.name, defines=args.define,
                  frames=args.frames,
                  shader_sha256=hashlib.sha256(source.encode()).hexdigest(), scenes=scenes, results={})
    print(args.suite, args.mode, renderer.name, flush=True)
    try:
        driver = suite.Suite(renderer)
        if args.verify:
            report["checks"] = driver.verify()
            print("Checks passed", report["checks"], flush=True)
        for scene in scenes:
            name = scene["name"]
            if args.suite == "clouds" and args.mode != "realtime":
                image, linear = driver.render(scene, mode=args.mode, return_linear=True)
                np.savez_compressed(out / f"{name}_linear.npz", linear=linear.astype(np.float32))
            else:
                image = driver.render(scene)
            width, height = scene["size"]
            if image.shape != (height, width, 4) or not np.isfinite(image).all():
                raise ValueError(f"Invalid image returned for {name}")
            rgb = np.rint(image[:, :, :3].clip(0, 1) * 255).astype("u1")
            write_png(out / f"{name}.png", rgb)
            metrics = dict(mean_opacity=float(image[:, :, 3].mean()),
                           rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
            if args.compare:
                ref = args.compare / f"{name}.png"
                before = read_png(ref)
                if before.shape != rgb.shape:
                    raise ValueError(f"Baseline dimensions differ for {name}")
                delta = np.abs(rgb.astype("i2") - before)
                metrics.update(mean_delta=float(delta.mean()), max_delta=int(delta.max()))
                (out / "before").mkdir(exist_ok=True)
                shutil.copyfile(ref, out / "before" / ref.name)
            report["results"][name] = metrics
            print(name, metrics, flush=True)
    finally:
        renderer.close()
    report["comparison"] = bool(args.compare)
    data = json.dumps(report, indent=2, allow_nan=False)
    (out / "results.json").write_text(data + "\n", encoding="utf8")
    template = Path(__file__).with_name("gallery.html").read_text(encoding="utf8")
    page = template.replace("<!--REPORT-->", html.escape(data))
    (out / "index.html").write_text(page, encoding="utf8")
    print(out.resolve() / "index.html")


if __name__ == "__main__":
    main()

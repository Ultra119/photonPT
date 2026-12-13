"""Capture dynamic weather in the active Overworld via Viewfinder without reloads."""

import argparse
from html import escape
import json
from pathlib import Path
import shutil
import time

from viewfinder_benchmark import ROOT, Viewfinder, write_json


SCENES = ROOT / "tests/weather_scenes.json"
CLOCK_CYCLE = 128 * 24000


def sky_row(client, y):
    # Reserved column of the sky map in d0_sky_map.fsh. RGBA16F holds
    # the tick as two integers, precipitation and the mixed cloud deck.
    data = client.tool("inspect_texture", name="colortex4", x=191, y=y, samples=1)
    pixel = data["requestedPixel"]
    if not pixel["valid"]:
        raise RuntimeError("Expected the Photon Overworld sky map")
    return pixel["value"][:3]


def wait_for_scene(client, scene):
    # Rain strength can already be 1 when the server starts ramping thunder.
    # Give the second transition time to complete at the normal tick rate.
    if scene.get("weather") == "thunder":
        time.sleep(5.2)
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        low, high, _ = sky_row(client, 4)
        delta = (int(low + high * 2048) - scene["time"]) % CLOCK_CYCLE
        rain = sky_row(client, 5)[0] / 1024
        target = scene.get("weather")
        if delta < 300 and (
            not target or (rain < 0.01 if target == "clear" else rain > 0.99)
        ):
            return
        time.sleep(0.2)
    raise RuntimeError(f"{scene['name']} did not settle. Weather changes require ticking.")


def gallery(output, results):
    write_json(output / "results.json", results)
    cards = []
    for result in results:
        url = escape(result["file"])
        title = escape(result["scene"]["title"])
        coverage, sheet, towers = result["deck"]
        cards.append(
            f'<a href="{url}"><img src="{url}" alt="{title}"><b>{title}</b>'
            f'<span>Coverage max {coverage:.2f} · Stratus {sheet:.2f} · '
            f'Convection {towers:.2f}</span></a>'
        )
    html = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Photon · Weather scenes</title>
<style>
body{background:#10171e;color:#edf5fc;font:16px system-ui;margin:4vw}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:2rem 1rem}
a{color:inherit;text-decoration:none}img{display:block;width:100%;border-radius:8px}
b,span{display:block;margin-top:.45rem}span,p{color:#adbfce;font-size:14px}
a:hover{color:#92daff}p{margin-bottom:2rem}
</style><h1>Photon · Weather scenes</h1>
<p>Dynamic weather at one camera position. Values show the mixed
cloud parameters. Select a frame to inspect it at full resolution.</p><main>"""
    (output / "index.html").write_text(html + "".join(cards) + "</main>", encoding="utf-8")


def capture(client, scene, output, frames):
    shot = client.tool("capture_frame", frames=frames)
    diagnostics = client.tool("get_diagnostics")
    if diagnostics["errors"] or diagnostics["shaderpack"]["includeFailures"]:
        raise RuntimeError(f"Iris errors in {scene['name']}: {diagnostics['errors']}")
    deck = [v / 256 for v in sky_row(client, 6)]
    rain, wetness, _ = sky_row(client, 5)
    filename = scene["name"] + ".png"
    shutil.copyfile(shot["path"], output / filename)
    print(scene["name"], deck, flush=True)
    return {
        "scene": scene, "rain": rain / 1024, "wetness": wetness / 1024,
        "deck": deck, "file": filename,
    }


def run(scenes, output, frames, restore_time, restore_weather):
    client = Viewfinder()
    info = client.tool("get_diagnostics")["shaderpack"]
    if not Path(info["path"]).samefile(ROOT):
        raise RuntimeError("Load this Photon checkout in Iris before capturing scenes")
    output.mkdir(parents=True, exist_ok=False)
    results = []
    restore = {"time": restore_time}
    try:
        for scene in scenes:
            view = {"time": scene["time"]}
            if "weather" in scene:
                restore["weather"] = restore_weather
                view["weather"] = scene["weather"]
            client.tool("set_scene", **view)
            wait_for_scene(client, scene)
            results.append(capture(client, scene, output, frames))
            gallery(output, results)
    finally:
        client.tool("set_scene", **restore)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--restore-time", type=int, required=True, help="original absolute world ticks")
    parser.add_argument("--restore-weather", choices=["clear", "rain", "thunder"],
                        help="also run precipitation scenes, then restore this weather")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--only", nargs="+", help="subset of scene names")
    args = parser.parse_args()
    scenes = json.loads(SCENES.read_text(encoding="utf-8"))
    if not args.restore_weather:
        scenes = [scene for scene in scenes if "weather" not in scene]
    if args.only:
        scenes = [scene for scene in scenes if scene["name"] in args.only]
        if len(scenes) != len(set(args.only)):
            parser.error("unknown scene or missing --restore-weather for precipitation scenes")
    if not 1 <= args.frames <= 600:
        parser.error("frames must be between 1 and 600")
    if args.restore_time < 0:
        parser.error("restore time must be nonnegative")
    run(scenes, args.output.resolve(), args.frames, args.restore_time, args.restore_weather)

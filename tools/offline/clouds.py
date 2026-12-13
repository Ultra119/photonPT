"""Photon Overworld cloud suite. No Minecraft process or capture files needed."""

import math
from pathlib import Path
import re

import numpy as np

from runtime import Renderer, SHADERS, check, read_png


def source(defines):
    # Reuse the pack's lighting setup. Only strip the legacy quad I/O.
    vertex = check.build("/world0/deferred1.vsh", "comp", defines)
    vertex, end, _ = vertex.partition("vec2 vertex_pos = gl_Vertex")
    start = "void main() {\n    uv = gl_MultiTexCoord0.xy;"
    if not end or start not in vertex:
        raise ValueError("Update clouds.py for changes to d1_clouds.vsh quad setup")
    vertex = vertex.replace(start, "void setup_clouds() {") + "\n}\n"
    vertex = vertex.replace("out vec2 uv;", "").replace("flat out ", "")
    vertex = re.sub(r"^#extension[^\n]*", "", vertex, flags=re.M)
    camera = check.resolve(SHADERS / "include/utility/camera_motion.glsl")
    camera = re.sub(r"uniform vec3 (previousCameraPosition|cameraPosition);", "", camera)
    clouds = check.resolve(SHADERS / "include/sky/clouds.glsl")
    shadows = check.resolve(SHADERS / "include/lighting/cloud_shadows.glsl")

    # Turn the actual shadow filter's fragment output into a return value.
    text = (SHADERS / "program/p2_cloud_shadow_filter.fsh").read_text()
    body = text.split("void main() {", 1)[1].rsplit("}", 1)[0]
    body = body.replace("ivec2(gl_FragCoord.xy)", "xy").replace("return;", "return cloud_map;")
    return "\n".join([
        vertex, camera, check.resolve(SHADERS / "include/utility/random.glsl"),
        """
        uniform sampler3D shape_vol;
        uniform sampler3D detail_vol;
        #define SAMPLER_CLOUD_SHAPE shape_vol
        #define SAMPLER_CLOUD_DETAIL detail_vol
        #ifdef CLOUDS_VOLUMETRIC_PRECOMPUTE_LOCAL_COVERAGE
        #define CLOUDS_USE_LOCAL_COVERAGE_MAP
        #endif
        """,
        clouds.replace("uniform float day_factor;", ""),
        "#define PROGRAM_PREPARE1", shadows,
        "vec4 filter_shadow(vec2 uv, ivec2 xy) { vec4 cloud_map;",
        body, "return cloud_map; }",
        # Keep comparisons against checkouts with a single dither argument.
        "#define SPLIT_CLOUD_DITHER" if "vec2 light_dither" in clouds else "",
        Path(__file__).with_suffix(".comp").read_text(),
    ])


def set_camera(renderer, scene):
    x, y, z, yaw, pitch = scene["camera"]
    heading = math.radians(yaw + 90)
    angle = math.radians(-pitch)
    right = (-math.sin(heading), 0.0, math.cos(heading))
    forward = (right[2] * math.cos(angle), math.sin(angle), -right[0] * math.cos(angle))
    pos = np.array([x, y, z], dtype=float)
    renderer.uniforms(
        cameraPosition=tuple(pos), cameraPositionInt=tuple(np.floor(pos).astype(int)),
        cameraPositionFract=tuple(pos - np.floor(pos)), eyeAltitude=y,
        gbufferModelViewInverse=np.eye(4), forward=forward, right=right,
        up=tuple(np.cross(right, forward)), half_width=math.tan(math.radians(scene["fov"] / 2)),
    )


def set_weather(renderer, scene):
    day, ticks = divmod(scene["time"], 24000)
    u = (ticks / 24000 - 0.25) % 1
    angle = (u + (0.5 - 0.5 * math.cos(u * math.pi) - u) / 3) * math.tau
    tilt = math.radians(35)
    sun = np.array([-math.sin(angle), math.cos(angle) * math.cos(tilt),
                    math.cos(angle) * math.sin(tilt)])
    light = sun if sun[1] >= -0.04 else -sun
    x = np.cross([0, 1, 0], light)
    x /= np.linalg.norm(x)
    shadow = np.eye(4)
    shadow[:3, :3] = [x, np.cross(light, x), light]
    fade = 0.37 + 1.2 * max(0.0, -sun[1]) if sun[1] < 0.18 else 1.7
    dawn = max(0, 1 - fade * abs(sun[1] - 0.18)) ** 2
    factor = min(1.0, abs(sun[1]) / 0.3)
    rain = float(scene["weather"] != "clear")
    renderer.uniforms(
        worldDay=day, worldTime=ticks, world_age=((day % 128) * 24000 + ticks) / 20,
        sun_dir=tuple(sun), moon_dir=tuple(-sun), light_dir=tuple(light),
        shadowModelView=shadow, shadowModelViewInverse=shadow.T,
        time_sunrise=dawn if sun[0] > 0 else 0, time_sunset=dawn if sun[0] < 0 else 0,
        time_noon=1-dawn if sun[1] > 0 else 0, time_midnight=1-dawn if sun[1] < 0 else 0,
        day_factor=factor * factor * (3 - 2 * factor), sunAngle=angle / math.tau,
        moon_phase_brightness=0.8, biome_temperature=0.89, biome_humidity=0.52,
        biome_may_rain=1.0, biome_may_snow=0.0, wetness=rain, rainStrength=rain,
        thunderStrength=float(scene["weather"] == "thunder"),
    )


class Suite:
    def __init__(self, renderer: Renderer):
        self.renderer = renderer
        assets = SHADERS / "image"
        noise = read_png(assets / "noise.png", alpha=True)
        renderer.texture("noisetex", noise.shape[1::-1], noise.tobytes(), repeat=True)
        # d1_clouds.fsh seeds the checkerboard cycle from slice zero.
        with (assets / "stbn_64.dat").open("rb") as mask:
            renderer.texture("cloud_seeds", (64, 64), mask.read(64 * 64 * 4))
        for name, size in (("shape", 128), ("detail", 64)):
            data = (assets / f"cloud_{name}.dat").read_bytes()
            renderer.texture(name + "_vol", (size,) * 3, data, repeat=True)
        lut = (assets / "atmosphere/scattering.dat").read_bytes()
        renderer.texture("depthtex0", (32, 64, 32), lut, components=3, dtype="f2")
        buffers = (SHADERS / "include/buffers.glsl").read_text()
        fmt = re.search(r"\bcolortex8Format\s*=\s*(\w+)\s*;", buffers)[1]
        self.cache_max = {"RGBA8": 255, "RGBA16": 65535}[fmt]
        self.cache = renderer.texture("colortex8", (512, 512), dtype="f4")

    def bake(self, stage):
        data = self.renderer.dispatch(512 * 512, stage_id=stage)
        # Reproduce UNORM storage before the following pass bilinearly filters it.
        data = np.rint(data.clip(0, 1) * self.cache_max) / self.cache_max
        self.cache.write(data.astype("f4", copy=False).tobytes())

    def verify(self):
        """A moving camera or a local biome change must not reshape distant clouds."""
        r = self.renderer
        set_weather(r, {"time": 193000, "weather": "clear"})
        views = [(0, 0, 0.89, 0.52, 1, 0), (384, 96, -0.96, 0.78, 0, 1),
                 (-640, -1024, 1.9, -1.0, 0, 0), (30016, -30032, -0.96, 0.78, 0, 1)]
        for rain, thunder in [(0, 0), (0.5, 0.2), (1, 0), (1, 1)]:
            reference = None
            for x, z, temp, humidity, liquid, snow in views:
                r.uniforms(cameraPosition=(x % 30000, 96, z % 30000),
                           cameraPositionInt=(x, 96, z), eyeAltitude=96,
                           biome_temperature=temp, biome_humidity=humidity,
                           biome_may_rain=liquid, biome_may_snow=snow,
                           rainStrength=rain, thunderStrength=thunder, wetness=rain)
                field = r.dispatch(128 * 128, stage_id=4, reference_camera=(x, z))
                if np.max(np.abs(field[:, 2])) > 1.0001:
                    raise AssertionError("Cloud base outside its shell")
                if reference is None:
                    reference = field
                else:
                    np.testing.assert_array_equal(field, reference,
                                                  err_msg=f"Camera drift at {x}, {z} in {rain}, {thunder}")

        # Rebuild the actual cache on both sides of texel and world-origin
        # crossings. The raw field above cannot catch a camera-relative grid.
        set_weather(r, {"time": 197400, "weather": "thunder"})
        moves = [(0, 0), (0.25, -0.5), (0, 4), (7, -9), (-16, 17)]
        reference = None
        drift = 0.0
        for x, z in moves:
            set_camera(r, {"camera": [x, 500, z, 100, -2], "fov": 64})
            self.bake(0)
            field = r.dispatch(128 * 128, stage_id=5, reference_camera=(x, z))
            if reference is None:
                reference = field
                if np.ptp(field[:, :2], axis=0).min() == 0:
                    raise AssertionError("Empty or constant weather probe")
            drift = max(drift, float(np.max(np.abs(field - reference))))
        if drift > 2e-5:
            raise AssertionError(f"Cloud coverage cache drifted by {drift} during camera motion")
        return {"world_points": 128 * 128, "views": len(views), "weather_states": 4,
                "max_drift": 0, "cache_views": len(moves), "max_cache_drift": drift}

    def render(self, scene):
        r = self.renderer
        set_camera(r, scene)
        set_weather(r, scene)
        for stage in range(3):
            self.bake(stage)
        width, height = scene["size"]
        data = r.dispatch(width * height, stage_id=3, resolution=(width, height),
                          samples=scene["samples"], exposure=scene["exposure"])
        return data.reshape(height, width, 4)

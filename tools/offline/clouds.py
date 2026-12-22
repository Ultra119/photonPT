"""Photon Overworld cloud suite. No Minecraft process or capture files needed."""

import math
from pathlib import Path
import re

import numpy as np

from runtime import Renderer, SHADERS, check, read_png


def _patch_high_steps(clouds_src):
    """Turn draw_troposphere_clouds into a smooth, artifact-free 256-step oracle
    with zero lighting/density changes."""
    # Disable coarse-to-fine bisection/budget cap so all 256 steps integrate uniformly
    patched = re.sub(
        r"bool\s+will_refine\s*=[^;]+;",
        "bool will_refine = false;",
        clouds_src,
        count=1,
    )
    # Remove any step multiplier cap and set smooth 256-step schedule
    patched = re.sub(
        r"float\s+near_scale\s*=[^;]+;",
        "float near_scale = clamp(120.0 + 0.08 * dists.x, 120.0, 2000.0);",
        patched,
        count=1,
    )
    patched = re.sub(
        r"float\s+steps\s*=\s*mix\([^;]+;\s*steps\s*\*=[^;]+;",
        "float steps = 256.0;",
        patched,
        count=1,
    )
    return patched


def source(defines, mode="realtime", clouds_patch=None):
    eff_defines = list(defines)
    if mode == "high-steps":
        eff_defines.extend([
            "CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H=256",
            "CLOUDS_VOLUMETRIC_PRIMARY_STEPS_Z=256",
            "CLOUDS_VOLUMETRIC_LIGHTING_STEPS=8",
        ])
    # Reuse the pack's lighting setup. Only strip the legacy quad I/O.
    vertex = check.build("/world0/deferred1.vsh", "comp", eff_defines)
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
    if mode == "high-steps":
        clouds = _patch_high_steps(clouds)
    if clouds_patch is not None:
        clouds = clouds_patch(clouds)
    shadows = check.resolve(SHADERS / "include/lighting/cloud_shadows.glsl")

    # Turn the actual shadow filter's fragment output into a return value.
    text = (SHADERS / "program/p2_cloud_shadow_filter.fsh").read_text()
    body = text.split("void main() {", 1)[1].rsplit("}", 1)[0]
    body = body.replace("ivec2(gl_FragCoord.xy)", "xy").replace("return;", "return cloud_map;")
    comp_path = (
        Path(__file__).with_name("clouds_pt.comp")
        if mode == "pt-reference"
        else Path(__file__).with_suffix(".comp")
    )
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
        "#undef PROGRAM_PREPARE1",
        # Keep comparisons against checkouts with a single dither argument.
        "#define CLOUDS_HF_WEIGHT" if "float troposphere_reference_detail(" in clouds else "",
        "#define CLOUDS_BASE_LIFT" if "float troposphere_base_lift(" in clouds else "",
        "#define SPLIT_CLOUD_DITHER" if "vec2 light_dither" in clouds else "",
        """
        vec3 cloud_background(vec3 dir, vec3 sky, vec3 eye) {
        #ifdef INCLUDE_SKY_HORIZON
            float w = horizon_mist_weight(dir.y, clouds_overcast_factor(), eye.y - planet_radius);
            return mix(sky, overcast_horizon_mist(sky_color, sun_color, moon_color, dir), w);
        #else
            return sky;
        #endif
        }
        """,
        comp_path.read_text(),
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
        for name in ("shape", "detail"):
            data = (assets / f"cloud_{name}.dat").read_bytes()
            size = round((len(data) / 4) ** (1 / 3))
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

    def render(self, scene, mode="realtime", return_linear=False, batch_spp=4, extra_uniforms=None):
        r = self.renderer
        set_camera(r, scene)
        set_weather(r, scene)
        if extra_uniforms:
            r.uniforms(**extra_uniforms)
        for stage in range(3):
            self.bake(stage)
        width, height = scene["size"]
        count = width * height
        if mode == "pt-reference":
            total_spp = int(scene["samples"])
            r.zero_accum(count)
            done = 0
            while done < total_spp:
                n = min(batch_spp, total_spp - done)
                r.dispatch(count, read=False, stage_id=10, resolution=(width, height),
                           samples=n, sample_offset=done, total_samples=total_spp,
                           exposure=scene["exposure"])
                r.ctx.finish()
                done += n
            data = r.dispatch(count, stage_id=11, resolution=(width, height),
                              total_samples=total_spp, exposure=scene["exposure"])
            srgb = data.reshape(height, width, 4)
            if return_linear:
                linear = r.read_accum(count).reshape(height, width, 4)
                return srgb, linear
            return srgb

        if return_linear:
            r.zero_accum(count)
            data = r.dispatch(count, stage_id=7, resolution=(width, height),
                              samples=scene["samples"], exposure=scene["exposure"])
            linear = r.read_accum(count).reshape(height, width, 4)
            return data.reshape(height, width, 4), linear

        data = r.dispatch(count, stage_id=3, resolution=(width, height),
                          samples=scene["samples"], exposure=scene["exposure"])
        return data.reshape(height, width, 4)

    def sample_geometry_grid(self, scene, grid_size=128, extent_m=20000.0, extra_uniforms=None):
        """Sample a 20x20 km 3D cloud column grid: (z_base_norm, z_top_norm, max_density, coverage)."""
        r = self.renderer
        set_camera(r, scene)
        set_weather(r, scene)
        if extra_uniforms:
            r.uniforms(**extra_uniforms)
        self.bake(0)
        data = r.dispatch(grid_size * grid_size, stage_id=6,
                          grid_size=grid_size, grid_extent_m=float(extent_m))
        return data.reshape(grid_size, grid_size, 4)

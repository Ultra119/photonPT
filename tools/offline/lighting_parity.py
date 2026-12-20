"""Offline PT vs L1 SH fallback lighting parity suite. No Minecraft process needed."""

import math
from pathlib import Path
import re

import numpy as np

from runtime import Renderer, SHADERS, check


def source(defines):
    # Reuse d0_sky_map.vsh's exact atmosphere/sun/ambient lighting setup.
    vertex = check.build("/world0/deferred.vsh", "comp", defines)
    vertex, end, _ = vertex.partition("gl_Position =")
    start = "void main() {\n    uv = gl_MultiTexCoord0.xy;"
    if not end or start not in vertex:
        raise ValueError("Update lighting_parity.py for changes to d0_sky_map.vsh")
    vertex = vertex.replace(start, "void setup_sky() {") + "\n}\n"
    vertex = vertex.replace("out vec2 uv;", "").replace("flat out ", "")
    vertex = re.sub(r"^#extension[^\n]*", "", vertex, flags=re.M)

    # Pull real projection.glsl (L1 SH + apply_night_sky_grade) and real
    # diffuse_lighting.glsl (forward rtgi_fallback_radiance).
    proj = check.resolve(SHADERS / "include/sky/projection.glsl")
    diffuse = check.resolve(SHADERS / "include/lighting/diffuse_lighting.glsl")

    return "\n".join([
        vertex,
        proj,
        diffuse,
        Path(__file__).with_suffix(".comp").read_text(encoding="utf-8"),
    ])


def set_scene_uniforms(renderer, scene):
    day, ticks = divmod(scene["time"], 24000)
    u = (ticks / 24000.0 - 0.25) % 1.0
    angle = (u + (0.5 - 0.5 * math.cos(u * math.pi) - u) / 3.0) * math.tau
    tilt = math.radians(35.0)
    sun = np.array([
        -math.sin(angle),
        math.cos(angle) * math.cos(tilt),
        math.cos(angle) * math.sin(tilt),
    ])
    light = sun if sun[1] >= -0.04 else -sun
    fade = 0.37 + 1.2 * max(0.0, -sun[1]) if sun[1] < 0.18 else 1.7
    dawn = max(0.0, 1.0 - fade * abs(sun[1] - 0.18)) ** 2
    rain = float(scene["weather"] != "clear")
    overcast = 0.85 if scene["weather"] == "thunder" else (0.65 if rain > 0.0 else 0.0)
    renderer.uniforms(
        worldDay=day,
        worldTime=ticks,
        world_age=((day % 128) * 24000 + ticks) / 20.0,
        sun_dir=tuple(sun),
        moon_dir=tuple(-sun),
        light_dir=tuple(light),
        time_sunrise=dawn if sun[0] > 0 else 0.0,
        time_sunset=dawn if sun[0] < 0 else 0.0,
        time_noon=(1.0 - dawn) if sun[1] > 0 else 0.0,
        time_midnight=(1.0 - dawn) if sun[1] < 0 else 0.0,
        sunAngle=angle / math.tau,
        moon_phase_brightness=0.8,
        biome_temperature=0.89,
        biome_humidity=0.52,
        biome_may_rain=1.0,
        biome_may_snow=0.0,
        biome_temperate=1.0,
        wetness=rain,
        rainStrength=rain,
        thunderStrength=float(scene["weather"] == "thunder"),
        cloud_overcast=overcast,
        test_cloud_shadows=0.25 if overcast > 0.5 else 1.0,
        test_blocklight=0.0,
        test_skylight=1.0,
    )


class Suite:
    def __init__(self, renderer: Renderer):
        self.renderer = renderer
        lut = (SHADERS / "image/atmosphere/scattering.dat").read_bytes()
        renderer.texture("depthtex0", (32, 64, 32), lut, components=3, dtype="f2")
        self.sky_map = renderer.texture("colortex4", (192, 108), components=4, dtype="f4")

    def bake_sky(self, scene):
        set_scene_uniforms(self.renderer, scene)
        dome = self.renderer.dispatch(192 * 108, stage_id=0)
        self.sky_map.write(dome.astype("f4", copy=False).tobytes())
        sh = self.renderer.dispatch(192 * 108, stage_id=1)
        self.sky_map.write(sh.astype("f4", copy=False).tobytes())

    def verify(self):
        """Numerical contract: L1 SH sky & unified fallback match PT sky integration."""
        cases = [
            {"name": "noon-clear", "time": 6000, "weather": "clear"},
            {"name": "sunset-clear", "time": 12400, "weather": "clear"},
            {"name": "sunset-overcast", "time": 12400, "weather": "rain"},
            {"name": "midnight-clear", "time": 18000, "weather": "clear"},
        ]
        max_up_rel_err = 0.0
        max_down_leak = 0.0
        max_fb_up_err = 0.0
        sunset_dir_contrast = 0.0
        noon_shaded_rb_delta = 0.0

        for case in cases:
            self.bake_sky(case)
            out = self.renderer.dispatch(36, stage_id=2)[:, :3]
            # Entries 0..5: sun_vis=0, normals (+Y, -Y, +X, -X, +Z, -Z); 6..11: sun_vis=1.
            pt_up = out[0]
            sh_up = out[1]
            fb_up = out[2]
            sh_down = out[4]

            up_err = float(np.linalg.norm(sh_up - pt_up) / max(np.linalg.norm(pt_up), 1e-6))
            fb_err = float(np.linalg.norm(fb_up - sh_up) / max(np.linalg.norm(sh_up), 1e-6))
            down_leak = float(np.max(np.abs(sh_down)))
            max_up_rel_err = max(max_up_rel_err, up_err)
            max_fb_up_err = max(max_fb_up_err, fb_err)
            max_down_leak = max(max_down_leak, down_leak)

            if up_err > 0.02:
                raise AssertionError(f"{case['name']}: +Y SH err {up_err:.4f} > 0.02 (pt={pt_up}, sh={sh_up})")
            if fb_err > 1e-4:
                raise AssertionError(f"{case['name']}: fallback(+Y) != SH(+Y) ({fb_err:.6f})")
            if down_leak > 1e-5:
                raise AssertionError(f"{case['name']}: -Y sky leak {down_leak:.6f}")

            if case["name"] == "sunset-clear":
                # At tick 12400, sun is in -X/+Z hemisphere; verify sunward vs anti-sun wall contrast.
                sh_px, sh_nx = out[7], out[10]
                pt_px, pt_nx = out[6], out[9]
                sun_sh = sh_nx if np.sum(pt_nx) > np.sum(pt_px) else sh_px
                anti_sh = sh_px if np.sum(pt_nx) > np.sum(pt_px) else sh_nx
                sunset_dir_contrast = float(np.sum(sun_sh) / max(np.sum(anti_sh), 1e-6))
                if sunset_dir_contrast <= 1.05:
                    raise AssertionError(
                        f"sunset-clear: L1 SH lost directional contrast ({sunset_dir_contrast:.3f})"
                    )
                rb_sun = float(sun_sh[0] / max(sun_sh[2], 1e-6))
                rb_anti = float(anti_sh[0] / max(anti_sh[2], 1e-6))
                if rb_sun <= rb_anti:
                    raise AssertionError(
                        f"sunset-clear: sunward wall not warmer than anti-sun ({rb_sun:.3f} <= {rb_anti:.3f})"
                    )

            if case["name"] == "noon-clear":
                # Shaded vertical cliff (+X, sun_vis=0) vs sunlit vertical cliff (+X, sun_vis=1).
                pt_wall = out[6]
                fb_shaded = out[8]
                fb_sunlit = out[26]  # entry 8 = 6 + 2 (+X, sun_vis=1) -> slot 8*3 + 2 = 26
                if np.sum(fb_shaded) >= np.sum(fb_sunlit):
                    raise AssertionError("noon-clear: shaded cliff ground bounce >= sunlit cliff")
                rb_pt = float(pt_wall[0] / max(pt_wall[2], 1e-6))
                rb_shaded = float(fb_shaded[0] / max(fb_shaded[2], 1e-6))
                noon_shaded_rb_delta = abs(rb_shaded - rb_pt)
                if noon_shaded_rb_delta > 0.15:
                    raise AssertionError(
                        f"noon-clear: shaded cliff R/B drift {noon_shaded_rb_delta:.3f} > 0.15 "
                        f"(pt={rb_pt:.3f}, fb_shaded={rb_shaded:.3f})"
                    )

        # Verify blocklight fallback produces positive finite radiance with sky=0.
        self.renderer.uniforms(test_blocklight=1.0, test_skylight=0.0)
        blk = self.renderer.dispatch(36, stage_id=2)[2, :3]
        self.renderer.uniforms(test_blocklight=0.0, test_skylight=1.0)
        if float(np.min(blk)) <= 0.0:
            raise AssertionError(f"blocklight fallback not positive: {blk}")

        return {
            "cases": len(cases),
            "max_up_rel_err": round(max_up_rel_err, 6),
            "max_fb_up_err": round(max_fb_up_err, 6),
            "max_down_leak": round(max_down_leak, 6),
            "sunset_dir_contrast": round(sunset_dir_contrast, 4),
            "noon_shaded_rb_delta": round(noon_shaded_rb_delta, 4),
        }

    def render(self, scene):
        self.bake_sky(scene)
        width, height = scene["size"]
        data = self.renderer.dispatch(
            width * height,
            stage_id=3,
            resolution=(width, height),
            exposure=scene["exposure"],
        )
        return data.reshape(height, width, 4)

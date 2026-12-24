"""Fixed UCLA-LES volume on the Photon GPU harness. No game or weather setup."""
import argparse
from pathlib import Path
import sys

import moderngl as gl
import numpy as np

HERE = Path(__file__).resolve().parent
OFFLINE = HERE.parents[1] / "offline"
sys.path.insert(0, str(OFFLINE))
from runtime import Renderer, SHADERS, check, write_png
from clouds import set_camera

DAY_SUN = (0.90902704, 0.34137106, 0.23903058)
DAY_SKY = (2.9773254, 3.7586048, 6.2480741)
LOW_SUN = tuple((np.array([0.950, 0.105, 0.295]) / np.linalg.norm([0.950, 0.105, 0.295])).tolist())

SCENES = {
    "close": dict(
        camera=[320, 121, 320, 180, -35], fov=95,
        sun_dir=DAY_SUN, sky_color=DAY_SKY, exposure=0.19,
    ),
    "backlit": dict(
        camera=[271, 121, 118, -75, -22], fov=90,
        sun_dir=DAY_SUN, sky_color=DAY_SKY, exposure=0.19,
    ),
    "lowsun": dict(
        camera=[320, 121, 320, 180, -24], fov=95,
        sun_dir=LOW_SUN, sky_color=None, exposure=0.34,
    ),
    "overhead": dict(
        camera=[155, 100, 565, 165, -62], fov=95,
        sun_dir=DAY_SUN, sky_color=DAY_SKY, exposure=0.19,
    ),
}
CAMERA = SCENES["close"]
EXPOSURE = CAMERA["exposure"]


def header(extra_defs=""):
    return "#version 430 core\n" + extra_defs + check.PREAMBLE_DEFS + check.resolve(HERE / "scene.glsl") + "\n"


def program(pt=False):
    if pt:
        return header() + (OFFLINE / "clouds_pt.comp").read_text()
    return header() + (HERE / "troposphere.glsl").read_text() + (HERE / "render.comp").read_text()


def _compute_sky_terms(r, sun):
    """Integrate clear-sky upper hemisphere using the shared atmosphere LUT."""
    sky_prog = r.ctx.compute_shader(
        header()
        + """
        layout(local_size_x = 1) in;
        layout(std430, binding = 0) buffer Output { vec4 out_d[]; };
        void main() {
            vec3 s_zw = vec3(0.0);
            float wsum = 0.0;
            const int N = 256;
            for (int i = 0; i < N; ++i) {
                float z = (float(i) + 0.5) / float(N);
                float a = float(i) * 2.39996323;
                vec3 d = vec3(vec2(cos(a), sin(a)) * sqrt(max(0.0, 1.0 - z * z)), z).xzy;
                vec3 L = atmosphere_scattering(d, sun_color, sun_dir, moon_color, moon_dir, false);
                float w = 0.32 + 0.68 * z;
                s_zw += L * w;
                wsum += w;
            }
            out_d[0] = vec4(atmosphere_upper_hemisphere_irradiance(sun_color, sun_dir, moon_color, moon_dir), 1.0);
            out_d[1] = vec4(s_zw / wsum, 1.0);
        }
        """
    )
    sky_prog["depthtex0"].value = r.program["depthtex0"].value
    sky_prog["sun_dir"].value = tuple(sun)
    sky_prog["moon_dir"].value = tuple(-sun)
    buf = r.ctx.buffer(reserve=32)
    buf.bind_to_storage_buffer(0)
    sky_prog.run(1)
    r.ctx.memory_barrier()
    arr = np.frombuffer(buf.read(), dtype="f4").reshape(2, 4)
    buf.release()
    sky_prog.release()
    return tuple(arr[0, :3].tolist()), tuple(arr[1, :3].tolist())


def setup(r, scene=None):
    if scene is None:
        scene = SCENES["close"]
    set_camera(r, scene)
    sun = np.array(scene["sun_dir"], dtype=float)
    sun /= np.linalg.norm(sun)
    x = np.cross([0, 1, 0], sun)
    x /= np.linalg.norm(x)
    shadow = np.eye(4)
    shadow[:3, :3] = [x, np.cross(sun, x), sun]
    r.uniforms(
        sun_dir=tuple(sun), light_dir=tuple(sun), moon_dir=tuple(-sun),
        shadowModelView=shadow, shadowModelViewInverse=shadow.T,
        exposure=scene["exposure"],
    )
    assets = SHADERS / 'image'
    with (assets / 'stbn_64.dat').open('rb') as f:
        r.texture('cloud_seeds', (64, 64), f.read(64 * 64 * 4))
    r.texture('depthtex0', (32, 64, 32), (assets / 'atmosphere/scattering.dat').read_bytes(),
              components=3, dtype='f2')

    sky_irrad, sky_rad = _compute_sky_terms(r, sun)
    if scene.get("sky_color") is not None:
        sky_irrad = tuple(scene["sky_color"])
    r.uniforms(sky_color=sky_irrad, sky_radiance=sky_rad)

    water_bytes = (HERE / '1440.r8').read_bytes()
    water = r.texture('liquid_water', (256, 256, 56), water_bytes, components=1, repeat=True)
    water.repeat_z = False
    water.build_mipmaps(max_level=5)
    water.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR

    if "max_water" in r.program:
        vol = np.frombuffer(water_bytes, dtype=np.uint8).reshape(56, 256, 256)
        occ = (vol.reshape(28, 2, 128, 2, 128, 2).max(axis=(1, 3, 5)) > 0).astype(np.uint8) * 255
        max_w = r.texture("max_water", (128, 128, 28), occ.tobytes(), components=1, repeat=True)
        max_w.repeat_z = False
        max_w.build_mipmaps(max_level=2)
        max_w.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR

    cache = r.texture('colortex8', (512, 512), dtype='f4')
    for stage in [1, 2]:
        a = r.dispatch(512 * 512, stage_id=stage)
        cache.write((np.rint(a.clip(0, 1) * 65535) / 65535).astype('f4').tobytes())

    if "diffuse_field" in r.program:
        cache.build_mipmaps()
        solver = prepare_scattering(r, tuple(sun))
        solver["bake"]()
        return solver


def prepare_scattering(r, sun=DAY_SUN):
    c_sz = (64, 64, 16)
    f_sz = (128, 128, 28)
    scat_src = (HERE / "scatter.comp").read_text()
    init_sh = r.ctx.compute_shader(header("#define SCATTER_INIT\n") + scat_src)
    step_sh = r.ctx.compute_shader(header() + scat_src)
    init_sh["liquid_water"].value = r.program["liquid_water"].value
    init_sh["sun_dir"].value = tuple(sun)
    step_sh["sun_dir"].value = tuple(sun)

    u_cf = len(r.textures)
    c_f = [r.texture(f"cf{i}", c_sz, dtype="f2", repeat=True) for i in range(2)]
    u_cm = len(r.textures)
    c_m = [r.texture(f"cm{i}", c_sz, dtype="f2", repeat=True) for i in range(2)]
    u_ff = len(r.textures)
    f_f = [r.texture(f"ff{i}", f_sz, dtype="f2", repeat=True) for i in range(2)]
    u_fm = len(r.textures)
    f_m = [r.texture(f"fm{i}", f_sz, dtype="f2", repeat=True) for i in range(2)]
    for tex in c_f + c_m + f_f + f_m:
        tex.repeat_z = False

    cgx, cgy, cgz = ((n + 3) // 4 for n in c_sz)
    fgx, fgy, fgz = ((n + 3) // 4 for n in f_sz)
    c_brk = r.ctx.buffer(reserve=4 + 4 * cgx * cgy * cgz)
    f_brk = r.ctx.buffer(reserve=4 + 4 * fgx * fgy * fgz)
    init_sh["coarse_field"].value = u_cf
    init_sh["coarse_moment"].value = u_cm
    r.uniforms(diffuse_field=u_ff, moments=u_fm)

    # Determine active 4x4x4 brick counts once (in Iris/OpenGL use glDispatchComputeIndirect).
    def build_bricks(brk_buf, sz, wlod, f_pair, m_pair, gx, gy, gz, seed):
        brk_buf.write(b"\x00\x00\x00\x00", offset=0)
        brk_buf.bind_to_storage_buffer(4)
        init_sh["grid_size"].value = sz
        init_sh["water_lod"].value = wlod
        init_sh["use_coarse_seed"].value = seed
        f_pair[0].bind_to_image(0, read=False, write=True)
        f_pair[1].bind_to_image(1, read=False, write=True)
        m_pair[0].bind_to_image(2, read=False, write=True)
        m_pair[1].bind_to_image(3, read=False, write=True)
        init_sh.run(gx, gy, gz)
        r.ctx.memory_barrier()

    build_bricks(c_brk, c_sz, 2.0, c_f, c_m, cgx, cgy, cgz, 0)
    c_cnt = int(np.frombuffer(c_brk.read(4), dtype="u4")[0])
    build_bricks(f_brk, f_sz, 1.0, f_f, f_m, fgx, fgy, fgz, 0)
    f_cnt = int(np.frombuffer(f_brk.read(4), dtype="u4")[0])

    c_orders = 14
    f_orders = 3

    def bake():
        build_bricks(c_brk, c_sz, 2.0, c_f, c_m, cgx, cgy, cgz, 0)
        step_sh["field"].value = u_cf
        step_sh["moment"].value = u_cm
        step_sh["grid_size"].value = c_sz
        step_sh["march_steps"].value = 8
        step_sh["step_growth"].value = 1.65
        cur = 0
        for it in range(1, c_orders + 1):
            nxt = 1 - cur
            step_sh["iteration"].value = it
            step_sh["ray_count"].value = 8
            c_f[cur].use(u_cf)
            c_f[nxt].bind_to_image(0, read=False, write=True)
            c_m[cur].use(u_cm)
            c_m[nxt].bind_to_image(1, read=False, write=True)
            step_sh.run(c_cnt)
            r.ctx.memory_barrier()
            cur = nxt
        c_f[cur].use(u_cf)
        c_m[cur].use(u_cm)

        build_bricks(f_brk, f_sz, 1.0, f_f, f_m, fgx, fgy, fgz, 1)
        step_sh["field"].value = u_ff
        step_sh["moment"].value = u_fm
        step_sh["grid_size"].value = f_sz
        step_sh["march_steps"].value = 9
        step_sh["step_growth"].value = 1.60
        cur = 0
        for it in range(1, f_orders + 1):
            nxt = 1 - cur
            step_sh["iteration"].value = c_orders + it
            step_sh["ray_count"].value = 20 if it == f_orders else 8
            f_f[cur].use(u_ff)
            f_f[nxt].bind_to_image(0, read=False, write=True)
            f_m[cur].use(u_fm)
            f_m[nxt].bind_to_image(1, read=False, write=True)
            step_sh.run(f_cnt)
            r.ctx.memory_barrier()
            cur = nxt
        f_f[cur].use(u_ff)
        f_m[cur].use(u_fm)

    def single_fine_iter():
        f_brk.bind_to_storage_buffer(4)
        step_sh["field"].value = u_ff
        step_sh["moment"].value = u_fm
        step_sh["grid_size"].value = f_sz
        step_sh["march_steps"].value = 9
        step_sh["step_growth"].value = 1.60
        step_sh["iteration"].value = 1
        step_sh["ray_count"].value = 8
        f_f[0].use(u_ff)
        f_f[1].bind_to_image(0, read=False, write=True)
        f_m[0].use(u_fm)
        f_m[1].bind_to_image(1, read=False, write=True)
        step_sh.run(f_cnt)
        r.ctx.memory_barrier()

    return {"bake": bake, "single_fine_iter": single_fine_iter}


def benchmark(r, solver):
    def median_ms(run):
        times = []
        for _ in range(26):
            query = r.ctx.query(time=True)
            with query:
                run()
            times.append(query.elapsed / 1e6)
        return float(np.median(times[6:]))

    t_cold = median_ms(solver["bake"])
    t_iter = median_ms(solver["single_fine_iter"])
    solver["bake"]()
    print(f"Light volume (cold rebuild) {t_cold:.3f} ms")
    print(f"Light volume (1 fine iter)  {t_iter:.3f} ms")
    for width, height in ((640, 360), (960, 503)):
        count = width * height
        r.zero_accum(count)
        r.uniforms(resolution=(width, height), stage_id=3, samples=1)
        elapsed = median_ms(lambda: r.dispatch(count, read=False))
        print(f"View {width}x{height} at 1 spp {elapsed:.3f} ms (cold sum {t_cold + elapsed:.3f} ms, 1-iter sum {t_iter + elapsed:.3f} ms)")


def render(r, size, samples, pt=False):
    w, h = size
    n = w * h
    r.zero_accum(n)
    r.uniforms(resolution=(w, h), total_samples=samples)
    if pt:
        for i in range(0, samples, 16):
            r.dispatch(n, read=False, stage_id=10, samples=min(16, samples - i), sample_offset=i)
            r.ctx.finish()
        display = r.dispatch(n, stage_id=11)
    else:
        display = r.dispatch(n, stage_id=7, samples=samples)
    return display.reshape(h, w, 4), r.read_accum(n).reshape(h, w, 4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pt', action='store_true')
    parser.add_argument('--scene', choices=sorted(SCENES), default='close')
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--size', nargs=2, type=int, default=[480, 252])
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument("--benchmark", action="store_true")
    opts = parser.parse_args()
    if opts.pt and opts.benchmark:
        parser.error("--benchmark requires the realtime pipeline")
    if min(*opts.size, opts.samples) <= 0:
        parser.error('Size and sample count must be positive')
    r = Renderer(program(opts.pt))
    try:
        solver = setup(r, SCENES[opts.scene])
        if opts.benchmark:
            benchmark(r, solver)
        rgb, lin = render(r, opts.size, opts.samples, opts.pt)
        write_png(opts.output.with_suffix('.png'), np.rint(rgb[..., :3].clip(0, 1) * 255).astype('u1'))
        np.savez(opts.output.with_suffix('.npz'), rgb=rgb, lin=lin)
        print(r.name, opts.scene, float(lin[..., 3].mean()))
    finally:
        r.close()

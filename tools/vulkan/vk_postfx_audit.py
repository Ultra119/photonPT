#!/usr/bin/env python3
"""Numerical live audit of Photon's PostFX & Physical Camera pipeline on Vulkan.

Dumps live SSBO 9 (CameraState), SSBO 10 (512x512 Polychromatic FFT OTF), and
colortex5 / colortex13 to verify:
  - Exact GPU-computed Polychromatic PSF energy conservation, Airy core size,
    azimuthal diffraction spike contrast, and R/G/B chromatic separation
  - Radial intensity profile around the brightest sky/scene light source BEFORE
    FFT (colortex5) vs AFTER FFT (colortex13)
  - CameraState exposure triangle, histogram PDF sum, and autofocus sanity
"""
from __future__ import annotations

import pathlib
import struct
import sys
import numpy as np

from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viewfinder_benchmark import Viewfinder  # noqa: E402


def load_dumped_texture(path: pathlib.Path, width: int, height: int) -> np.ndarray:
    if path.suffix.lower() == ".png":
        img = Image.open(path).convert("RGB")
        return np.asarray(img, dtype=np.float32) / 255.0
    raw = path.read_bytes()
    if len(raw) == width * height * 8:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape((height, width, 4))[:, :, :3]
    return np.frombuffer(raw, dtype=np.float32).reshape((height, width, 4))[:, :, :3]


def audit_camera_state(vf: Viewfinder) -> dict:
    d9 = vf.tool("dump_ssbo", index=9)
    b9 = pathlib.Path(d9["path"]).read_bytes()
    magic = struct.unpack_from("<I", b9, 131 * 4)[0]
    fields = struct.unpack_from("<18f", b9, 132 * 4)
    names = [
        "exposure", "ev100", "f_stop", "shutter_speed", "iso", "focal_mm", "sensor_h",
        "focus_m", "coc_scale", "anamorphic", "blades", "curvature", "scene_log_luma",
        "selected_bin", "grain_scale", "shutter_blur_scale", "hist_low_bin", "hist_high_bin",
    ]
    state = dict(zip(names, fields))
    pdf = np.frombuffer(b9, dtype=np.float32, count=64, offset=152 * 4)
    print(f"=== SSBO 9 CameraState (magic=0x{magic:08x}) ===")
    print(f"  Exp={state['exposure']:.4f} EV100={state['ev100']:.2f} f/{state['f_stop']:.2f} "
          f"1/{1.0/max(state['shutter_speed'],1e-6):.1f}s ISO={state['iso']:.0f}")
    print(f"  Focal={state['focal_mm']:.1f}mm (sensor_h={state['sensor_h']:.1f}mm) "
          f"Focus={state['focus_m']:.2f}m CoC_scale={state['coc_scale']:.5f}")
    print(f"  Blades={state['blades']:.0f} Curv={state['curvature']:.2f} Anam={state['anamorphic']:.2f} "
          f"PDF_sum={pdf.sum():.5f} bin={state['selected_bin']:.2f} [{state['hist_low_bin']:.1f}..{state['hist_high_bin']:.1f}]")
    ext = struct.unpack_from("<12f2I2f2f", b9, 1120 + 48)
    print(f"  Extended Optics: SA={ext[0]:+.2f} Swirl={ext[1]:.2f} Curv={ext[2]:.2f} MTF={ext[3]:.2f} "
          f"Coma={ext[4]:.2f} Breath={ext[5]:.2f}(x{ext[14]:.4f}) RS={ext[6]:.1f}ms(dt={ext[15]:.3f}) "
          f"Mumps={ext[7]:.2f} Dust={ext[8]:.2f} Phase={ext[9]:.2f} OffGlare={ext[10]:.2f} "
          f"Coat={ext[11]:.0f}nm Design={ext[12]}")
    return state


def audit_bokeh_and_flare(vf: Viewfinder) -> None:
    d11 = vf.tool("dump_ssbo", index=11)
    b11 = pathlib.Path(d11["path"]).read_bytes()
    scnt, tx, ty = struct.unpack_from("<3I", b11, 0)
    tcnts = np.frombuffer(b11, dtype=np.uint32, count=min(tx * ty, 36864), offset=64 + 16384 * 32) if tx * ty > 0 else np.zeros(1, dtype=np.uint32)
    print(f"\n=== SSBO 11 Hybrid Highlight Bokeh Splatting ===")
    print(f"  Post-reset sprite_count={scnt} (expected 0 after c2_d clear!), tiles={tx}x{ty}, residual_tile_max={int(tcnts.max())}")

    d12 = vf.tool("dump_ssbo", index=12)
    b12 = pathlib.Path(d12["path"]).read_bytes()
    src_dv = np.frombuffer(b12, dtype=np.float32, count=8 * 4, offset=0).reshape((8, 4))
    src_ra = np.frombuffer(b12, dtype=np.float32, count=8 * 4, offset=128).reshape((8, 4))
    gaabb = np.frombuffer(b12, dtype=np.float32, count=128 * 4, offset=256).reshape((128, 4))
    gmeta = np.frombuffer(b12, dtype=np.float32, count=128 * 4, offset=256 + 2048).reshape((128, 4))
    gtint = np.frombuffer(b12, dtype=np.float32, count=128 * 4, offset=256 + 8192).reshape((128, 4))

    print(f"\n=== SSBO 12 Non-Paraxial 3D Snell Multi-Element Lens Flare ===")
    labels = ["Sun", "Moon", "Light#1", "Light#2", "Light#3", "Light#4", "Light#5", "Light#6"]
    for i in range(8):
        vis = float(src_dv[i, 3])
        if vis > 1e-4 or i < 2:
            uvx, uvy, vz = src_dv[i, 0], src_dv[i, 1], src_dv[i, 2]
            rad = src_ra[i, :3]
            ang_deg = float(np.degrees(src_ra[i, 3]))
            on_scr = (0.0 <= uvx <= 1.0) and (0.0 <= uvy <= 1.0) and (vz < 0.0)
            active_g = int(np.sum(gaabb[i * 16:(i + 1) * 16, 2] >= gaabb[i * 16:(i + 1) * 16, 0]))
            print(f"  [{i}] {labels[i]:7s}: vis={vis:.3f} uv=({uvx:+.2f},{uvy:+.2f}) vz={vz:+.2f} "
                  f"ang={ang_deg:4.1f}deg {'ON ' if on_scr else 'OFF'} rad=({rad[0]:.2f},{rad[1]:.2f},{rad[2]:.2f}) ghosts={active_g}/16")

    active_mask = gaabb[:, 2] >= gaabb[:, 0]
    n_active = int(active_mask.sum())
    print(f"  Total active on-screen 3D Snell ghosts: {n_active}/128, nan_aabb={int(np.isnan(gaabb).sum())}, nan_tint={int(np.isnan(gtint).sum())}")
    if n_active > 0:
        act_w = gaabb[active_mask, 2] - gaabb[active_mask, 0]
        act_h = gaabb[active_mask, 3] - gaabb[active_mask, 1]
        disp = np.linalg.norm(gmeta[active_mask, 2:4], axis=1)
        tints = gtint[active_mask, :3]
        print(f"  Ghost sizes (UV): med_w={np.median(act_w):.3f}, med_h={np.median(act_h):.3f}, max_w={act_w.max():.3f}, "
              f"med_Abbe_disp={np.median(disp):.4f}, max_tint={tints.max():.3f}")
        for g in np.where(active_mask)[0][:12]:
            c = gmeta[g, :2]
            w_g = gaabb[g, 2] - gaabb[g, 0]
            h_g = gaabb[g, 3] - gaabb[g, 1]
            t_g = gtint[g, :3]
            print(f"    ghost[{g:2d}] src={g//16} pair={g%16:2d}: center=({c[0]:+.2f},{c[1]:+.2f}) size=({w_g:.3f}x{h_g:.3f}) tint=({t_g[0]:.3f},{t_g[1]:.3f},{t_g[2]:.3f})")

    d7 = vf.tool("dump_texture", name="colortex7")
    w7, h7 = int(d7["width"]), int(d7["height"])
    c7 = load_dumped_texture(pathlib.Path(d7["path"]), w7, h7)
    c7_gl = c7[::-1, :, :]
    sub7 = c7_gl[:h7 // 2, :w7 // 2, :]
    print(f"  colortex7 (3D Snell Flare + Off-Screen Glare half-res {w7//2}x{h7//2}): "
          f"mean={sub7.mean():.5f}, p95={np.percentile(sub7, 95):.5f}, max={sub7.max():.5f}, nan={int(np.isnan(sub7).sum())}")


def audit_fft_otf(vf: Viewfinder) -> None:
    d10 = vf.tool("dump_ssbo", index=10)
    b10 = pathlib.Path(d10["path"]).read_bytes()
    hdr_u = struct.unpack_from("<8I", b10, 0)
    inv_r, inv_g, inv_b, _ = struct.unpack_from("<4f", b10, 32)
    N = 512
    pix = N * N
    print(f"\n=== SSBO 10 Live GPU Polychromatic OTF (hash=0x{hdr_u[0]:08x}, active={hdr_u[1]}x{hdr_u[2]}, pad=({hdr_u[3]},{hdr_u[4]})) ===")
    print(f"  inv_psf_sum = ({inv_r:.6f}, {inv_g:.6f}, {inv_b:.6f})")

    # Unpack FP16 complex OTFs for R, G, B (each is N*N * 2 float16 = 1 MiB)
    psfs = []
    for ch, (name, inv_s) in enumerate([("R", inv_r), ("G", inv_g), ("B", inv_b)]):
        off = 64 + ch * pix * 4
        pairs = np.frombuffer(b10, dtype=np.float16, count=pix * 2, offset=off).astype(np.float32).reshape((N, N, 2))
        otf = (pairs[:, :, 0] + 1j * pairs[:, :, 1]) * inv_s
        zero_cols = int(np.sum(np.abs(otf[0, :]) <= 1e-6))
        psf = np.fft.ifft2(otf).real
        psfs.append(psf)
        print(f"  PSF_{name}: sum={psf.sum():.5f}, peak={psf[0,0]:.5f}, min={psf.min():.6f}, zero_otf_cols={zero_cols}, nan={np.isnan(psf).sum()}")

    psf_r, psf_g, psf_b = psfs
    idx = np.arange(N)
    d = np.where(idx < N // 2, idx, idx - N).astype(np.float32)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    rr = np.sqrt(dx * dx + dy * dy)

    print("  Live GPU PSF radial & azimuthal spike contrast (G channel, 1 FFT texel ~ 5 full-res px):")
    for rad in [4, 8, 16, 32, 64, 96, 160]:
        ring_g = psf_g[(rr >= rad - 1.0) & (rr <= rad + 1.0)]
        ring_r = psf_r[(rr >= rad - 1.0) & (rr <= rad + 1.0)]
        ring_b = psf_b[(rr >= rad - 1.0) & (rr <= rad + 1.0)]
        pk = float(ring_g.max())
        med = float(np.median(ring_g))
        # Chromatic spread along the ring (RMS difference between R and B normalized by G)
        chr_diff = float(np.sqrt(np.mean((ring_r - ring_b) ** 2)) / max(pk, 1e-12))
        print(f"    r={rad:3d} ({rad*5:3d}px): peak={pk:.2e}, med={med:.2e}, spike/med={pk/max(med,1e-12):6.2f}x, R-B_chroma={chr_diff:.3f}")

    # Check border wrap-around energy (r >= 240)
    edge_e = float(np.abs(psf_g[rr >= 240.0]).sum())
    core_e = float(psf_g[rr <= 3.0].sum())
    wing_e = float(psf_g[(rr > 3.0) & (rr <= 160.0)].sum())
    print(f"  Energy partition: core(<=3)={core_e:.4f}, wings(3..160)={wing_e:.4f}, edge(>=240)={edge_e:.6f}")


def audit_moon_profile(vf: Viewfinder) -> None:
    d5 = vf.tool("dump_texture", name="colortex5")
    d13 = vf.tool("dump_texture", name="colortex13")
    w5, h5 = int(d5["width"]), int(d5["height"])
    c5 = load_dumped_texture(pathlib.Path(d5["path"]), w5, h5)
    c13 = load_dumped_texture(pathlib.Path(d13["path"]), int(d13["width"]), int(d13["height"]))

    luma5 = c5[:, :, 0] * 0.2627 + c5[:, :, 1] * 0.6780 + c5[:, :, 2] * 0.0593
    py, px = np.unravel_index(np.argmax(luma5), luma5.shape)
    print(f"\n=== Live Scene Brightest Peak in colortex5 ({w5}x{h5}, sRGB dump) ===")
    print(f"  Peak at (x={px}, y={py}), RGB={np.round(c5[py, px], 3)}, luma={luma5[py, px]:.3f}")

    # Measure radial profile in colortex5 (BEFORE FFT!) around brightest peak
    yy, xx = np.mgrid[0:h5, 0:w5]
    rr = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
    print("  colortex5 (PRE-FFT sky/moon) radial luma profile:")
    for r0, r1 in [(0, 6), (6, 15), (15, 30), (30, 60), (60, 120), (120, 240)]:
        m = (rr >= r0) & (rr < r1)
        if m.any():
            vals = luma5[m]
            print(f"    r=[{r0:3d}..{r1:3d}]px: med={np.median(vals):.4f}, p95={np.percentile(vals, 95):.4f}, max={vals.max():.4f}")

    # Measure radial & angular profile in colortex13 (active sub-rect; note PNG is top-down so flip Y)
    d10 = vf.tool("dump_ssbo", index=10)
    act_w, act_h = struct.unpack_from("<2I", pathlib.Path(d10["path"]).read_bytes(), 4)
    c13_gl = c13[::-1, :, :]
    sub13 = c13_gl[:act_h, :act_w, :]
    luma13 = sub13[:, :, 0] * 0.2627 + sub13[:, :, 1] * 0.6780 + sub13[:, :, 2] * 0.0593
    # Flip py into bottom-up GL coordinates to match sub13
    gy = int(round((h5 - 1 - py) * act_h / h5))
    gx = int(round(px * act_w / w5))
    yy13, xx13 = np.mgrid[0:act_h, 0:act_w]
    rr13 = np.sqrt((xx13 - gx) ** 2 + (yy13 - gy) ** 2)
    print(f"\n  colortex13 (FFT glare + dirt, active={act_w}x{act_h}, peak~({gx},{gy})):")
    for r0, r1 in [(0, 3), (3, 8), (8, 16), (16, 32), (32, 64), (64, 110)]:
        m = (rr13 >= r0) & (rr13 < r1)
        if m.any():
            vals = luma13[m]
            print(f"    r=[{r0:3d}..{r1:3d}]fft ({r0*5:3d}..{r1*5:3d}px): med={np.median(vals):.5f}, max={vals.max():.5f}, max/med={vals.max()/max(np.median(vals),1e-9):.2f}x")


def main() -> None:
    vf = Viewfinder()
    audit_camera_state(vf)
    audit_bokeh_and_flare(vf)
    audit_fft_otf(vf)
    audit_moon_profile(vf)


if __name__ == "__main__":
    main()

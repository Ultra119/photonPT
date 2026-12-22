"""Generate seamless 3D volumetric cloud noise textures for Photon PT/RT.

Nubis^3-inspired channel layout (Jendersie/Schneider/Hillaire physical pipeline):
  shaders/image/cloud_shape.dat   (128x128x128 RGBA8, 8.0 MiB)
    R: Cohesive Perlin-Worley macro body (smooth buoyant convective volumes)
    G: Billowy Low  — Nubis Alligator-style erosion (high = dent, periods 6,12,24)
    B: Billowy High — crisp upper-dome florets (high = dent, periods 12,24,48)
    A: Wispy Low    — Curly-Alligator (3D curl-warped inverted Worley, high = tear)

  shaders/image/cloud_detail.dat  (128x128x128 RGBA8, 8.0 MiB)
    RGB: Divergence-free 3D curl noise packed into [0, 1] (0.5 + 0.5 * curl)
    A:   High-frequency Alligator/Worley erosion (high = fine billow dent, 6,12,24,48)
"""

from pathlib import Path
import time
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "shaders" / "image"
MCMETA = '{\n\t"texture": {\n\t\t"blur": true,\n\t\t"clamp": false\n\t}\n}\n'


def fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def periodic_perlin_3d(size: int, period: int, rng: np.random.Generator) -> np.ndarray:
    """Seamless 3D gradient Perlin noise in roughly [-1, 1] on a (size, size, size) grid."""
    # Random unit gradient vectors on periodic (period, period, period) lattice
    grads = rng.normal(size=(period, period, period, 3)).astype(np.float32)
    norms = np.linalg.norm(grads, axis=-1, keepdims=True)
    grads /= np.maximum(norms, 1e-6)

    coords = (np.arange(size, dtype=np.float32) + 0.5) / size * period
    c0 = np.floor(coords).astype(np.int32)
    f = coords - c0
    u = fade(f)
    c0 = c0 % period
    c1 = (c0 + 1) % period

    # Broadcast indices in (z, y, x) order
    z0, z1 = c0[:, None, None], c1[:, None, None]
    y0, y1 = c0[None, :, None], c1[None, :, None]
    x0, x1 = c0[None, None, :], c1[None, None, :]

    fz, fy, fx = f[:, None, None], f[None, :, None], f[None, None, :]
    uz, uy, ux = u[:, None, None], u[None, :, None], u[None, None, :]

    def corner(iz, iy, ix, dz, dy, dx):
        g = grads[iz, iy, ix]
        return g[..., 0] * dx + g[..., 1] * dy + g[..., 2] * dz

    n000 = corner(z0, y0, x0, fz, fy, fx)
    n001 = corner(z0, y0, x1, fz, fy, fx - 1.0)
    n010 = corner(z0, y1, x0, fz, fy - 1.0, fx)
    n011 = corner(z0, y1, x1, fz, fy - 1.0, fx - 1.0)
    n100 = corner(z1, y0, x0, fz - 1.0, fy, fx)
    n101 = corner(z1, y0, x1, fz - 1.0, fy, fx - 1.0)
    n110 = corner(z1, y1, x0, fz - 1.0, fy - 1.0, fx)
    n111 = corner(z1, y1, x1, fz - 1.0, fy - 1.0, fx - 1.0)

    nx00 = n000 + ux * (n001 - n000)
    nx10 = n010 + ux * (n011 - n010)
    nx01 = n100 + ux * (n101 - n100)
    nx11 = n110 + ux * (n111 - n110)

    nxy0 = nx00 + uy * (nx10 - nx00)
    nxy1 = nx01 + uy * (nx11 - nx01)

    return (nxy0 + uz * (nxy1 - nxy0)).astype(np.float32)


def periodic_perlin_fbm_3d(
    size: int, periods: tuple[int, ...], weights: tuple[float, ...], rng: np.random.Generator
) -> np.ndarray:
    acc = np.zeros((size, size, size), dtype=np.float32)
    wsum = 0.0
    for p, w in zip(periods, weights):
        acc += w * periodic_perlin_3d(size, p, rng)
        wsum += w
    return acc / wsum


def periodic_worley_3d(size: int, period: int, rng: np.random.Generator) -> np.ndarray:
    """Seamless inverted 3D Worley noise (1.0 at lobe centers, 0.0 at creases)."""
    # One jittered feature point per cell in [0, 1)^3 (z, y, x order)
    pts = rng.uniform(0.05, 0.95, size=(period, period, period, 3)).astype(np.float32)

    coords = (np.arange(size, dtype=np.float32) + 0.5) / size * period
    cell = np.floor(coords).astype(np.int32)
    frac = coords - cell

    cz = cell[:, None, None]
    cy = cell[None, :, None]
    cx = cell[None, None, :]
    fz = frac[:, None, None]
    fy = frac[None, :, None]
    fx = frac[None, None, :]

    min_d2 = np.full((size, size, size), 10.0, dtype=np.float32)
    for dz in (-1, 0, 1):
        nz = (cz + dz) % period
        for dy in (-1, 0, 1):
            ny = (cy + dy) % period
            for dx in (-1, 0, 1):
                nx = (cx + dx) % period
                p = pts[nz, ny, nx]
                ddz = (p[..., 0] + dz) - fz
                ddy = (p[..., 1] + dy) - fy
                ddx = (p[..., 2] + dx) - fx
                d2 = ddz * ddz + ddy * ddy + ddx * ddx
                np.minimum(min_d2, d2, out=min_d2)

    # Hemispherical inverted Worley billow (1 - k*d^2): broad plump convex
    # cauliflower domes with flat tangent at apex and sharp pinched clefts
    # where adjacent domes meet (unlike pointy linear 1 - d cones).
    return np.clip(1.0 - 1.25 * min_d2, 0.0, 1.0).astype(np.float32)


def worley_fbm_3d(
    size: int, periods: tuple[int, ...], weights: tuple[float, ...], rng: np.random.Generator
) -> np.ndarray:
    acc = np.zeros((size, size, size), dtype=np.float32)
    wsum = 0.0
    for p, w in zip(periods, weights):
        acc += w * periodic_worley_3d(size, p, rng)
        wsum += w
    return (acc / wsum).astype(np.float32)


def normalize_percentile(arr: np.ndarray, lo: float = 0.2, hi: float = 99.8) -> np.ndarray:
    a, b = np.percentile(arr, [lo, hi])
    return np.clip((arr - a) / max(b - a, 1e-6), 0.0, 1.0).astype(np.float32)


def periodic_curl_3d(
    size: int,
    periods: tuple[int, ...],
    weights: tuple[float, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Seamless divergence-free 3D curl field normalized to roughly [-1, 1]."""
    psi_x = periodic_perlin_fbm_3d(size, periods, weights, rng)
    psi_y = periodic_perlin_fbm_3d(size, periods, weights, rng)
    psi_z = periodic_perlin_fbm_3d(size, periods, weights, rng)

    def dz(f): return 0.5 * (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0))
    def dy(f): return 0.5 * (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1))
    def dx(f): return 0.5 * (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2))

    cx = dy(psi_z) - dz(psi_y)
    cy = dz(psi_x) - dx(psi_z)
    cz = dx(psi_y) - dy(psi_x)

    div = dx(cx) + dy(cy) + dz(cz)
    print(f"  curl ({size}^3) max |div| = {np.max(np.abs(div)):.2e}")

    curl = np.stack([cx, cy, cz], axis=-1)
    scale = np.percentile(np.abs(curl), 99.6)
    return np.clip(curl / max(scale, 1e-6), -1.0, 1.0).astype(np.float32)


def sample_periodic_trilinear(vol: np.ndarray, z: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Periodic trilinear sampling of a (N, N, N) float32 array at grid coordinates."""
    n = vol.shape[0]
    z0 = np.floor(z).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    fz = (z - z0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    fx = (x - x0).astype(np.float32)
    z0 %= n; y0 %= n; x0 %= n
    z1 = (z0 + 1) % n; y1 = (y0 + 1) % n; x1 = (x0 + 1) % n

    c000 = vol[z0, y0, x0]; c001 = vol[z0, y0, x1]
    c010 = vol[z0, y1, x0]; c011 = vol[z0, y1, x1]
    c100 = vol[z1, y0, x0]; c101 = vol[z1, y0, x1]
    c110 = vol[z1, y1, x0]; c111 = vol[z1, y1, x1]

    c00 = c000 + fx * (c001 - c000)
    c01 = c010 + fx * (c011 - c010)
    c10 = c100 + fx * (c101 - c100)
    c11 = c110 + fx * (c111 - c110)

    c0 = c00 + fy * (c01 - c00)
    c1 = c10 + fy * (c11 - c10)
    return (c0 + fz * (c1 - c0)).astype(np.float32)


def generate_shape_volume(size: int = 128, seed: int = 20261213) -> np.ndarray:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Channel R: Cohesive Perlin-Worley macro convective body (1 = dense core).
    # Smooth Perlin FBM dilated gently by broad Worley lobes produces connected
    # buoyant cloud massifs without isolated floating spheres.
    perlin_lo = periodic_perlin_fbm_3d(
        size, (4, 8, 16), (0.56, 0.30, 0.14), rng
    )
    perlin_n = normalize_percentile(perlin_lo, 0.4, 99.6)

    w4 = periodic_worley_3d(size, 4, rng)
    w6 = periodic_worley_3d(size, 6, rng)
    w8 = periodic_worley_3d(size, 8, rng)
    w12 = periodic_worley_3d(size, 12, rng)
    w16 = periodic_worley_3d(size, 16, rng)
    w24 = periodic_worley_3d(size, 24, rng)
    w48 = periodic_worley_3d(size, 48, rng)

    w_macro = normalize_percentile(0.58 * w4 + 0.28 * w8 + 0.14 * w16, 0.3, 99.7)
    # Nubis/HZD Perlin-Worley dilation: broad Worley lifts Perlin into plump domes
    r = normalize_percentile(0.68 * perlin_n + 0.32 * w_macro, 0.5, 99.5)

    # Channels G & B: Nubis^3 Alligator-style billowy erosion fields for ValueErosion
    # (0 = smooth plump dome apex, 1 = sharp pinched cleft; mean ~0.38).
    # Max period 48 on 128^3 keeps >=2.67 texels/cell for razor-crisp domes.
    billow_lo_solid = normalize_percentile(0.58 * w6 + 0.28 * w12 + 0.14 * w24, 0.2, 99.8)
    billow_hi_solid = normalize_percentile(0.56 * w12 + 0.30 * w24 + 0.14 * w48, 0.2, 99.8)
    g = np.clip(np.power(1.0 - billow_lo_solid, 1.35), 0.0, 1.0).astype(np.float32)
    b = np.clip(np.power(1.0 - billow_hi_solid, 1.35), 0.0, 1.0).astype(np.float32)

    # Channel A: Nubis^3 Curly-Alligator wispy erosion field (surface-detail.md §2.3).
    # Curl-advected Worley stretched and powered so wisps stay sparse (mean ~0.15,
    # std ~0.18) with long fibrous tears for undersides and leeward fringes.
    curl_wisp = periodic_curl_3d(size, (4, 8, 16), (0.58, 0.28, 0.14), rng)
    base_idx = np.arange(size, dtype=np.float32)
    gz, gy, gx = np.meshgrid(base_idx, base_idx, base_idx, indexing="ij")
    amp = 0.065 * size  # ~8.3 texels periodic curl swirl
    wz = gz + curl_wisp[..., 2] * amp
    wy = gy + curl_wisp[..., 1] * amp
    wx = gx + curl_wisp[..., 0] * amp

    wisp_src = normalize_percentile(0.54 * w6 + 0.32 * w12 + 0.14 * w24, 0.2, 99.8)
    wisp_warped = sample_periodic_trilinear(wisp_src, wz, wy, wx)
    # Invert so dome interiors stay solid (0) and curled ridges tear wisps (up to 1)
    a = np.clip((1.0 - wisp_warped - 0.18) / 0.72, 0.0, 1.0)
    a = np.power(a, 2.2).astype(np.float32)

    vol = np.stack([r, g, b, a], axis=-1)
    dt = time.perf_counter() - t0
    print(f"cloud_shape ({size}^3 RGBA8) generated in {dt:.2f}s")
    for idx, name in enumerate("RGBA"):
        ch = vol[..., idx]
        print(f"  {name}: mean={ch.mean():.3f} std={ch.std():.3f} min={ch.min():.3f} max={ch.max():.3f}")
    return np.clip(np.round(vol * 255.0), 0, 255).astype(np.uint8)


def generate_detail_volume(size: int = 128, seed: int = 20261214) -> np.ndarray:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    curl = periodic_curl_3d(size, (4, 8, 16, 32), (0.60, 0.26, 0.11, 0.03), rng)
    curl_packed = np.clip(0.5 + 0.5 * curl, 0.0, 1.0).astype(np.float32)

    # Keep the large lobes. Warp the finer creases along the periodic curl
    # field, limiting the highest band to 48 cells (2.67 texels per cell).
    body = worley_fbm_3d(size, (6, 12), (0.66, 0.34), rng)
    fine = worley_fbm_3d(size, (24, 48), (0.65, 0.35), rng)
    z, y, x = np.ogrid[:size, :size, :size]
    warp = curl * (0.018 * size)
    wisps = sample_periodic_trilinear(
        fine, z + warp[..., 2], y + warp[..., 1], x + warp[..., 0]
    )
    fine_solid = normalize_percentile(0.62 * body + 0.24 * fine + 0.14 * wisps)
    fine_erode = np.clip(np.power(1.0 - fine_solid, 1.35), 0.0, 1.0).astype(np.float32)

    vol = np.concatenate([curl_packed, fine_erode[..., None]], axis=-1)
    dt = time.perf_counter() - t0
    print(f"cloud_detail ({size}^3 RGBA8) generated in {dt:.2f}s")
    for idx, name in enumerate("RGBA"):
        ch = vol[..., idx]
        print(f"  {name}: mean={ch.mean():.3f} std={ch.std():.3f} min={ch.min():.3f} max={ch.max():.3f}")
    return np.clip(np.round(vol * 255.0), 0, 255).astype(np.uint8)


def verify_wrap(vol: np.ndarray, label: str) -> None:
    # Check boundary continuity along all 3 periodic axes
    f = vol.astype(np.float32) / 255.0
    for axis, name in enumerate("zyx"):
        seam = np.abs(np.take(f, 0, axis=axis) - np.take(f, -1, axis=axis)).mean()
        interior = np.abs(np.take(f, 1, axis=axis) - np.take(f, 0, axis=axis)).mean()
        ratio = seam / max(interior, 1e-6)
        assert ratio < 1.35, f"{label} seam discontinuity on {name}: {ratio:.2f}"
    print(f"  {label} periodic wrap continuity OK")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    shape = generate_shape_volume(128)
    verify_wrap(shape, "cloud_shape")
    shape_path = OUT_DIR / "cloud_shape.dat"
    shape.tofile(shape_path)
    (OUT_DIR / "cloud_shape.dat.mcmeta").write_text(MCMETA, encoding="utf-8")
    print(f"Wrote {shape_path} ({shape_path.stat().st_size:,} bytes)")

    detail = generate_detail_volume()
    verify_wrap(detail, "cloud_detail")
    detail_path = OUT_DIR / "cloud_detail.dat"
    detail.tofile(detail_path)
    (OUT_DIR / "cloud_detail.dat.mcmeta").write_text(MCMETA, encoding="utf-8")
    print(f"Wrote {detail_path} ({detail_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

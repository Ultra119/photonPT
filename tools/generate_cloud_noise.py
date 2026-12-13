"""Generate seamless 3D volumetric cloud noise textures for Photon PT/RT.

Outputs:
  shaders/image/cloud_shape.dat   (128x128x128 RGBA8, 8.0 MiB)
    R: Cohesive Perlin-Worley macro convective body (rounded buoyant turrets)
    G: Hemispherical inverted Worley FBM large domes (periods 6, 12, 24)
    B: Hemispherical inverted Worley FBM medium florets (periods 12, 24, 48)
    A: Hemispherical inverted Worley FBM tight popcorn (periods 24, 48)

  shaders/image/cloud_detail.dat  (64x64x64 RGBA8, 1.0 MiB)
    RGB: Divergence-free 3D curl noise packed into [0, 1] (0.5 + 0.5 * curl)
    A:   High-frequency hemispherical Worley FBM (periods 6, 12, 24)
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


def generate_shape_volume(size: int = 128, seed: int = 20261213) -> np.ndarray:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Channel R: Cohesive Perlin-Worley macro convective body.
    # Eroding cohesive Perlin FBM by hemispherical Worley domes sculpts massive
    # rounded convective turrets and deep canyons while keeping zero detached
    # floating spheres in clear air.
    perlin_lo = periodic_perlin_fbm_3d(
        size, (4, 8, 16, 32), (0.50, 0.28, 0.14, 0.08), rng
    )
    perlin_n = normalize_percentile(perlin_lo, 0.4, 99.6)

    w4 = periodic_worley_3d(size, 4, rng)
    w6 = periodic_worley_3d(size, 6, rng)
    w8 = periodic_worley_3d(size, 8, rng)
    w12 = periodic_worley_3d(size, 12, rng)
    w16 = periodic_worley_3d(size, 16, rng)
    w24 = periodic_worley_3d(size, 24, rng)
    w48 = periodic_worley_3d(size, 48, rng)

    w_macro = normalize_percentile(0.56 * w4 + 0.30 * w8 + 0.14 * w16, 0.3, 99.7)
    r = normalize_percentile(perlin_n - 0.46 * (1.0 - w_macro), 0.5, 99.5)

    # G, B, A: Nested hemispherical cauliflower octaves (max period 48 on 128^3
    # keeps >=2.67 texels/cell so trilinear filtering preserves razor-crisp domes)
    g = normalize_percentile(0.58 * w6 + 0.28 * w12 + 0.14 * w24, 0.2, 99.8)
    b = normalize_percentile(0.56 * w12 + 0.30 * w24 + 0.14 * w48, 0.2, 99.8)
    a = normalize_percentile(0.60 * w24 + 0.40 * w48, 0.2, 99.8)

    vol = np.stack([r, g, b, a], axis=-1)
    dt = time.perf_counter() - t0
    print(f"cloud_shape ({size}^3 RGBA8) generated in {dt:.2f}s")
    for idx, name in enumerate("RGBA"):
        ch = vol[..., idx]
        print(f"  {name}: mean={ch.mean():.3f} std={ch.std():.3f} min={ch.min():.3f} max={ch.max():.3f}")
    return np.clip(np.round(vol * 255.0), 0, 255).astype(np.uint8)


def generate_detail_volume(size: int = 64, seed: int = 20261214) -> np.ndarray:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 3 independent periodic vector-potential components for divergence-free 3D curl
    psi_x = periodic_perlin_fbm_3d(size, (4, 8, 16), (0.60, 0.28, 0.12), rng)
    psi_y = periodic_perlin_fbm_3d(size, (4, 8, 16), (0.60, 0.28, 0.12), rng)
    psi_z = periodic_perlin_fbm_3d(size, (4, 8, 16), (0.60, 0.28, 0.12), rng)

    # Periodic central differences (axes: 0=z, 1=y, 2=x)
    def dz(f): return 0.5 * (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0))
    def dy(f): return 0.5 * (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1))
    def dx(f): return 0.5 * (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2))

    cx = dy(psi_z) - dz(psi_y)
    cy = dz(psi_x) - dx(psi_z)
    cz = dx(psi_y) - dy(psi_x)

    # Verify divergence-free property
    div = dx(cx) + dy(cy) + dz(cz)
    print(f"  curl max |div| = {np.max(np.abs(div)):.2e}")

    curl = np.stack([cx, cy, cz], axis=-1)
    scale = np.percentile(np.abs(curl), 99.6)
    curl_packed = np.clip(0.5 + 0.5 * (curl / max(scale, 1e-6)), 0.0, 1.0).astype(np.float32)

    # Channel A: High-frequency hemispherical Worley FBM (periods 6, 12, 24 on
    # 64^3 keep >=2.67 texels/cell for crisp boiling cauliflower florets)
    fine_worley = worley_fbm_3d(size, (6, 12, 24), (0.56, 0.30, 0.14), rng)
    fine_worley = normalize_percentile(fine_worley, 0.2, 99.8)

    vol = np.concatenate([curl_packed, fine_worley[..., None]], axis=-1)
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

    detail = generate_detail_volume(64)
    verify_wrap(detail, "cloud_detail")
    detail_path = OUT_DIR / "cloud_detail.dat"
    detail.tofile(detail_path)
    (OUT_DIR / "cloud_detail.dat.mcmeta").write_text(MCMETA, encoding="utf-8")
    print(f"Wrote {detail_path} ({detail_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

# RTGI Reference Scenes & Acceptance Benchmarks

This document specifies standard test scenes, physical ground-truth equations, and visual acceptance checks for Photon's voxel diffuse path tracer (`PT_BOUNCES`, `RTGI_EMITTER_SAMPLING`), registered temporal/spatial reconstruction, and voxel contact AO.

---

## 1. Scene A: The White Furnace (Energy Conservation & Radiosity)

### Geometry & Setup
- **Interior Dimensions**: $11 \times 11 \times 5$ blocks ($X \in [-5, 5]$, $Z \in [-5, 5]$, $Y \in [0, 4]$ interior clearance).
- **Enclosure Surfaces**: Fully sealed box built out of `minecraft:white_concrete` (albedo $\rho < 1$).
  - External light: Zero skylight ($light\_levels.y = 0$), no sunlight penetration.
  - Set `RTGI_MAX_RADIANCE = 0.0` (Reference) and `RTGI_INTENSITY = 1.00`.
- **Emitter**: Single centered full-block emitter at floor center $(0, 0, 0)$ or suspended at $(0, 2, 0)$.
  - Area of emitter surfaces: $A_e = 6.0\text{ m}^2$ (suspended cube) or $A_e = 5.0\text{ m}^2$ (floor-mounted cube).
  - Emitted Radiance: $L_e$ (Lambertian radiant exitance).

### Radiometric Ground Truth Derivations
Total interior surface area of the $11 \times 11 \times 5$ room:
$$A_{\text{total}} = 2 \times (11 \times 11) + 4 \times (11 \times 5) = 242 + 220 = 462\text{ m}^2$$

1. **First-Bounce Incident Irradiance ($E_1$, `PT_BOUNCES = 1`):**
   $$E_1 = \left(\frac{A_e}{A_{\text{total}}}\right) \cdot \pi L_e$$
2. **Finite Multi-Bounce Radiosity ($E_B$, `PT_BOUNCES = B`):**
   $$E_B = \sum_{k=1}^{B} \rho^{k-1} E_1 = E_1 \cdot \frac{1 - \rho^B}{1 - \rho}$$

### Acceptance Criteria
- **Illuminance Tolerance:** Spatial mean indirect illuminance across ceiling/walls matches the matched-bounce reference within $\pm 10\%$, and toggling `RTGI_EMITTER_SAMPLING` on/off converges to the same mean over common support.
- **Chromatic Neutrality:** Neutral emitter in a white room stays neutral ($\Delta u'v' < 0.005$ in linear Rec.2020).
- **No 90° Corner Energy Gain:** Outside in direct noon sunlight on white concrete with default `SUN_INDIRECT_BOOST = 2.50`, interior 90° block corners must not glow brighter than physically bounded white reflectance (the per-hit energy cap bounds effective white bounce $\le 0.92$ while darker stone/dirt caves retain full bounce reach).

---

## 2. Scene B: Coloured Cabinet & Stained Glass (Color Bleed & Transmission)

### Geometry & Setup
- **Interior Dimensions**: $7 \times 7 \times 4$ blocks (Cornell Box layout).
- **Surfaces**:
  - Floor, ceiling, back wall: `minecraft:white_concrete`.
  - Left wall: `minecraft:red_concrete`; right wall: `minecraft:lime_concrete` or `minecraft:light_blue_concrete`.
- **Illumination**:
  1. Direct noon sunlight enters through a $2 \times 2$ ceiling opening onto the red wall.
  2. Place red/blue stained glass panes in the ceiling opening (both within $4.5$ blocks and $> 6$ blocks from the sunlit wall).

### Acceptance Criteria
- **Color Bleeding Chromaticity:** Indirect bounce on the adjacent white floor matches linear Rec.2020 $\rho_{\text{red}}$-tinted sunlight within $\Delta u'v' < 0.010$ without neon Rec.709 oversaturation.
- **Consistent Colored Glass Bounce:** Both near-field ($< 4.5$ blocks) and distant ($> 6$ blocks) stained glass tint bounced sunlight consistently without double-tinting or reverting to white.

---

## 3. Scene C: Finite-Emitter Distance Sweep & Camera Motion

### Test Procedure
1. In a dark matte room, place a single torch or emissive block opposite a matte wall at distances of 5, 10, and 20 blocks with camera and exposure fixed (`RTGI_MAX_RADIANCE = 0.0`).
2. Compare `RTGI_EMITTER_SAMPLING` ON vs OFF in **GI Buffers → Raw** and **Filtered**, and inspect **Direct Emitter Sample** with an opaque blocker and then stained glass placed between the source and wall.
3. Rotate camera yaw $360^\circ$ and strafe past a foreground column in front of a lit wall. Also inspect long flat walls and floors at extreme grazing viewing angles ($\sim 85^\circ$–$88^\circ$).

### Acceptance Criteria
- **Distance Resilience:** With `RTGI_EMITTER_SAMPLING` enabled, raw variance at 10–20 blocks is markedly lower than ray-only tracing while preserving the same mean.
- **Motion & Disocclusion:** No persistent color trails or ghosting on newly exposed surfaces; clouds behind moving foreground blocks stay smooth (no 4×4 pixelation); static grazing walls/floors show no vertical/horizontal fallback stripes or black history dropouts.

---

## 4. Scene D: RT Direct/Indirect Boundary & Emission (No Double-Counting)

### Test Procedure
1. Dark enclosed room with one wall-mounted torch, dark emissive blocks (crying obsidian, sculk sensors, amethyst clusters), and a sunlit exterior wall.
2. Compare `RT_AO_STRENGTH = 0.00` vs `0.50`, with `RT_AO_IN_DIRECT` ON/OFF.

### Acceptance Criteria
- Outgoing surface emission $L_e$ is added once outside diffuse albedo remodulation and keeps proper tint (no white/gray texels on dark emissives like crying obsidian).
- Contact AO modifies direct-light crevice detail only; toggling `RT_AO_STRENGTH` does not change **GI Buffers → Filtered**.
- Forward translucents (stained glass, water, DH/Voxy water) receive deterministic diffuse fallback and premultiplied fog without double-fogging.

---

## 5. Scene E: RT Contact AO Coverage & Motion

### Test Procedure
1. Place slabs, stairs, fences, and full cubes against a wall; inspect corners at normal and grazing angles.
2. Strafe past the geometry and repeat near the voxel volume edge and with Distant Horizons / Voxy terrain.
3. Test `RT_AO_RAYS = 2 / 4 / 8`, `RT_AO_RADIUS = 0.25 / 0.75 / 2.00`, and `RT_AO_STRENGTH = 0.00`.

### Acceptance Criteria
- `RT_AO_STRENGTH = 0.00` and the first-person hand evaluate to neutral (`1.0`) while still writing `colortex14.r` reversed depth for cloud disocclusion.
- Parallel surfaces separated by 0.5 blocks do not bleed AO history across depth layers.
- Uncovered/LoD surfaces remain neutral rather than falling back to legacy SSAO/GTAO.

---

## 6. Scene F: Single-Volume Voxel Coverage & Edge Transition

### Test Procedure
1. Stand in open terrain with `RT_CLIPMAP_SIZE = 128` and `256`; enable `DEBUG_VIEW = GI Buffers`, `GI_DEBUG = Voxel Coverage`.
2. Walk across the horizontal volume edge ($\pm\text{RT\_CLIPMAP\_SIZE}/2$) and vertical edge ($\pm 64$ blocks Y, capped at 128 height).
3. Repeat in the Nether (`world-1`), End (`world1`), and with Distant Horizons / Voxy enabled.

### Acceptance Criteria
- **Voxel Coverage** displays bright red for populated voxels, dark red for in-bounds empty cells, yellow within 2 blocks of the volume edge, and magenta outside the single grid-snapped volume.
- Beyond the volume edge (and on LoD terrain), diffuse lighting smoothly transitions over the 4-block world-space margin to deterministic coverage fallback without abrupt luminance steps or stale voxel trails.
- No sunlight/sky light leaks through ceilings or rear walls (`shadow.culling = false`, shadow programs active in all three dimensions).

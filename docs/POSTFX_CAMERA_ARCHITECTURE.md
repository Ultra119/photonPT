# Physical Camera & PostFX Pipeline (`POSTFX_MODE`: Gameplay / Movie)

**Status:** Implemented & Live Verified on Vulkan (`Iris 26.4` + `Sodium 0.9.4`, RX 6800 XT) and Static-Verified on OpenGL (`check.py` + `properties_lint.py` + `stage_contracts_test.py`)  
**Scope:** Two-tier PostFX architecture across **all 3 dimensions** (`world0`, `world-1`, `world1`), `TAA`/`TAAU`, and `DISTANT_HORIZONS`/`VOXY`:
- **`Gameplay` (default, OpenGL + Vulkan):** upgraded quarter-res compute luminance histogram + trimmed log-mean auto-exposure (eliminating per-frame `colortex0` mipmap generation), Jimenez 5-box Karis + unrolled RADV-safe Bloom, smooth radial vignette, and centered depth-aware motion blur.
- **`Movie` (Full Physical Cinema Camera; heavy wave-optics compute gated via `#ifdef IRIS_VULKAN`):**
  - Coupled physical Exposure Triangle (`Program Auto` / `Av` / `Manual`), **inscribed viewport crop strictly inside physical sensor gates** (`36×24 mm` FF35 / `56×41.5 mm` MF645 / `70.4×52.6 mm` IMAX65), and **7 realtime-swappable Lens Presets** (`0..6`, including `Helios-44 58mm f/2`).
  - **512×512 Complex-Pupil Polychromatic 2D FFT Fraunhofer Diffraction Glare** (micro-dust, cleaning micro-scratches & Zernike wavefront phase for physical ciliary corona; coherent multi-pixel solar flux preservation up to `5200/exposure` so midday Sun naturally blooms into a blinding white core at terrain exposure while sunset & manual dark exposure reveal the crisp disc).
  - **Analytic 3D-Snell-Fitted Multi-Element Ray-Traced Lens Flare** (`Double-Gauss`, `Cooke Speed Panchro`, `Anamorphic Front-Cylinder` prescriptions with exact 2×2 Jacobian fitting, infinite-resolution polygonal cat's-eye aperture clipping, Abbe glass dispersion, caustic outer rings & $\text{MgF}_2$ thin-film Airy interference for Sun/Moon + Top-6 non-sky world lights).
  - **Foliage-Accurate & Off-Screen Sun/Moon Glare** (13-tap `depthtex0` solar-disc sky fraction on-screen, seamless blend into 5-ray `voxel_img` cone + `colortex8` cloud shadow off-screen, FPS-independent temporal smoothing).
  - **2-Layer Thin-Lens Near/Far DoF** (authentic cinema prime focal lengths per preset — `40mm` ARRI, `50mm` Cooke/Anamorphic, `35mm` Street, `65mm` Tele, `58mm` Helios — scaled physically by sensor format & zoom; polygonal iris, sign-flipping Spherical Aberration creamy vs soap-bubble profile, Petzval Swirly Bokeh, Petzval Field Curvature, Cat's-Eye, LoCA, Corner MTF Softness, In-Focus Corner Coma) + **Full-Res Tile-Binned Hybrid Highlight Bokeh Splatting** + **CoC-, Near-Edge-, Focus-Pull- & Splat-Aware TAA History Rejection**.
  - **35mm Film Halation**, **Inscribed-Sensor `cos⁴(θ)` + Mechanical Vignetting**, **Shutter-Angle Motion Blur**, **Unified Single-Resample Geometry** (`Brown-Conrady Distortion` + `Focus Breathing` + `Anamorphic Mumps` + zero-lag `Rolling Shutter`), **Lateral CA**, **Physical ISO Film Grain**, and optional `AgX` / `Khronos PBR Neutral` tonemappers (keeping `tonemap_lottes` default).

---

## 1. Live Verified Benchmarks & RADV ACO Stats (`1920×1006`, RX 6800 XT, Vulkan 1.4)

Verified with `0` Iris errors, **`0 NaN/Inf`** across all 25 render targets, and **`0 B` Scratch / `0` VGPR & SGPR spills / `0` FArr** across all 15 compute passes and 3 fragment passes (`wall = 9.87 ms / 101.3 FPS` at full `2395 MHz` clock in full Movie `Helios-44` mode):

| Pass | Role | Live GPU ms (`2395 MHz`) | RADV ACO (`W / VGPR / W/S / LDS / CodeKB`) |
|---|---|---:|---|
| `composite4_a` | Compute 64-bin luminance histogram + center-zone AF probe | `0.010 ms` | `W64 / 32 VGPR / 32W / 1 KB / 1.5 KB` |
| `composite4_b` | Trimmed log-mean, EV triangle (Movie Histogram lock & unbiased Manual M), inscribed sensor crop, Breathing & Rolling Shutter | `0.009 ms` | `W64 / 32 VGPR / 32W / 1 KB / 16.7 KB` |
| `composite2_a` | Half-res DoF presort + Petzval curvature + TR tile-max + highlight sprite extract | `0.028 ms` | `W64 / 48 VGPR / 20W / 1 KB / 4.6 KB` |
| `composite2_b` | Half-res 2-layer polygonal bokeh gather (SA, Swirly, Cat's-Eye, LoCA) | `0.426 ms` | `W32 / 64 VGPR / 16W / 0 B / 3.1 KB` |
| `composite2_c` | Full-res 16×16 tile binning for Hybrid Highlight Bokeh Splatting (SSBO 11) | `0.008 ms` | `W64 / 16 VGPR / 32W / 0 B / 0.8 KB` |
| `composite2_d` | Full-res LDS-cached analytic bokeh scatter + foreground occlusion → `colorimg7` | `0.023 ms` | `W64 / 40 VGPR / 24W / 2 KB / 3.4 KB` |
| `composite5_a..d` | Cached 512×512 Complex-Pupil OTF (dust/scratches + Zernike phase) | `0.012 ms` | `W64 / 32–96 VGPR / 10–32W / 4–12 KB` |
| `composite5_e` | Aspect-preserved padded HDR prefilter (coherent solar flux) + H 512-pt FFT | `0.037 ms` | `W64 / 96 VGPR / 10W / 12 KB / 9.1 KB` |
| `composite5_f` | Fused Vertical Forward FFT × Polychromatic OTF × Vertical Inverse FFT | `0.278 ms` | `W64 / 96 VGPR / 10W / 12 KB / 9.4 KB` |
| `composite5_g` | Horizontal Inverse FFT + Baked Lens Dirt → `colorimg13` | `0.030 ms` | `W64 / 96 VGPR / 10W / 12 KB / 6.6 KB` |
| `composite5_h` | 13-tap `depthtex0` + 5-ray `voxel_img` Sun/Moon occlusion + rotation-tracked Top-6 world lights (`fade-in/out`) | `~0.034 ms`* | `W64 / 48 VGPR / 20W / 10 KB / 36.7 KB` |
| `composite5_i` | 5×5 3D Snell trace (16×8×25 rays) + least-squares 2×2 Jacobian + Airy → SSBO 12 | `~0.034 ms`* | `W32 / 64 VGPR / 16W / 1 KB / 41.3 KB` |
| `composite5_j` | Half-res 16×16 tile-culled infinite-res analytic ghosts + Off-Screen Glare → `colorimg7` | `~0.030 ms`* | `W64 / 32 VGPR / 32W / 1 KB / 4.7 KB` |

*\*Measured at `1600 MHz` (`0.039 / 0.049 / 0.044 ms`), scaled to `2395 MHz`.*

**Live GPU Complex-Pupil Polychromatic OTF Audit (`tools/vulkan/vk_postfx_audit.py`):**
- Energy conservation (`Cooke` & `Helios-44` complex pupil): `PSF_R/G/B sum = (0.9994, 0.9993, 0.9994)`, `zero_otf_cols = 0`, `min = -0.000001`, border energy (`r >= 240`) `= 0.0015`.
- Energy partition (tuned for full uncrushed solar bloom): `core(<=3) = 0.2068`, `wings(3..160) = 0.7845`; spike/median contrast up to `30–84×` with `R-B_chroma = 0.15–0.26`.

---

## 2. Pipeline & Buffer Architecture

### Resources (`0` new `image.*` slots — preserves `<= 16` Iris cap!)
- **`bufferObject.9` (`2048 B`, always enabled):** `CameraState` (`shaders/include/post_processing/camera_state.glsl`) — raw `uint hist_bins[128]`, AF depth accumulators, `init_magic = 0x50484331`, solved physical camera state (`exposure`, `ev100`, `f_stop`, `shutter_speed`, `iso`, `focal_length_mm`, `sensor_height_mm`, `sensor_crop_w_mm`, `sensor_diag_mm`, `focus_distance_m`, `coc_scale`, `anamorphic_ratio`, `aperture_blades`, `aperture_curvature`, `grain_scale`, `shutter_blur_scale`, `focus_breathing_scale`, `rolling_shutter_dt`, `cam_rot_vel_uv`), normalized `hist_pdf[128]`, and 25 realtime-resolved `eff_*` lens optics fields (`1248 B` used / `800 B` free).
- **`bufferObject.10` (`9,437,248 B = 9.00 MiB + 64 B`, `#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE`):** `FftGlareBuffer` (`shaders/include/post_processing/fft_glare_common.glsl`) — 64 B header (`cached_hash`, `active_w/h`, `pad_x/y`, `inv_psf_sum_r/g/b`), 3 MiB packed FP16 Polychromatic OTF (`otf_r/g/b`), and 6 MiB full FP32 complex ping-pong workspace (`work_r/g/b`).
- **`bufferObject.11` (`10,108,992 B`, `#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE`):** `BokehSplatBuffer` (`shaders/include/post_processing/bokeh_splat_common.glsl`) — 16K extracted HDR highlight bokeh sprites + 16×16 full-res tile index lists (self-cleared each frame by `c2_dof_splat_eval.csh`).
- **`bufferObject.12` (`10,496 B`, `#if defined IRIS_VULKAN && POSTFX_MODE == POSTFX_MODE_MOVIE`):** `LensFlareBuffer` (`shaders/include/post_processing/lens_flare_common.glsl`) — 8 light sources (Sun/Moon + Top-6 non-sky world lights) and 128 analytic 3D-Snell-fitted optical ghost descriptors (`ghost_aabb`, `ghost_center_disp`, `ghost_invJ`, `ghost_clip`, `ghost_tint`). Fits completely inside RDNA2 L1/L2 cache!
- **`customTexture.lens_dirt_tex = image/lens_dirt.png`** (`512×512`, generated by `tools/gen_lens_dirt.py`, bound only in Vulkan Movie mode; sampled in `c5_fft_pupil_h.csh`, `c5_fft_finish.csh`, and `c5_flare_render.csh`).
- **Reused free `colortex` slots (zero `colortex6` RT-AO history clobber!):**
  - `colortex7` (`RGBA16F`, full-res, unused after `deferred`):
    - At `composite2_d → composite2`: full-res energy-conserving Hybrid Highlight Bokeh Splatting.
    - At `composite5_j → composite19`: half-res (BL quadrant) analytic 3D Snell Multi-Element Lens Flare + Off-Screen Sun/Moon Veiling Glare.
  - `colortex13` (`RGBA16F`, full-res, unused after `composite1`):
    - At `composite2`: all 4 disjoint quadrants (`BL` = half-res `(rgb, signed_coc)`, `BR` = Far bokeh, `TL` = Near bokeh, `TR` = 16×16 tile max Near/Far CoC) via single-layout `layout(rgba16f) uniform image2D colorimg13` (eliminating previous `colortex6` RT-AO overwrite!).
    - At `composite5..19`: bottom-left aspect-preserved active sub-rect `[0..active_w+1, 0..active_h+1]` holds `(fft_rgb * veil_mix + dirt_rgb, veil_mix)` sampled via bicubic in `c19_color_grading.fsh`.

### Physical Sensor Crop Model (`camera_state.glsl`)
- Every window aspect ratio (`16:9`, `1.91:1`, `21:9`, `4:3`) is modeled as an **inscribed cinema crop strictly inside the native physical sensor rectangle**:
  - `FF35`: `36.0 × 24.0 mm` (`43.27 mm` image circle; e.g. `1920×1006` crops to `36.0 × 18.85 mm`)
  - `MF645`: `56.0 × 41.5 mm` (`69.70 mm` image circle)
  - `IMAX65`: `70.4 × 52.6 mm` (`87.88 mm` image circle)
- `camera_sensor_norm_pos(uv)` maps screen UV to circular radial coordinates normalized to the lens image-circle radius `[0..1]`, unifying 3D Snell flare framing, `cos⁴(θ)` + mechanical vignetting, Petzval field curvature, Swirly Bokeh, and Cat's-Eye clipping across all aspect ratios without widescreen edges poking outside the lens barrel.

### Pass Execution Order (`composite2` → `final`)
1. **`composite2_a/b/[c/d]/2` — Physical 2-Layer Thin-Lens DoF + Hybrid Highlight Splatting** (`c2_dof_presort.csh`, `c2_dof_gather.csh`, `c2_dof_splat_bin.csh`, `c2_dof_splat_eval.csh`, `c2_dof.fsh`, `dof_common.glsl`, `bokeh_splat_common.glsl`):
   - Enabled by `CAMERA_DOF` in Movie mode (default ON) or `DOF` in Gameplay mode (default OFF); `2_c/2_d` gated to `#ifdef IRIS_VULKAN` in Movie mode.
   - True thin-lens signed CoC with **Petzval Field Curvature** (diopter shift `1/z_f + curv * r² * 0.095` along image circle), foreground hand depth (`fix_hand_depth`), and DH/Voxy LoD depth.
   - 16×16 half-res tile max-CoC stored in `colorimg13` TR quadrant + 3×3 tile dilation (`±32..48 px`) with zero-cost early-out on in-focus tiles.
   - Conformal $N$-bladed curved polygonal iris, anamorphic oval squeeze, **Petzval / Helios-44 Swirly Bokeh**, sign-flipping **Spherical Aberration** bokeh energy profile (exact unit-disc integral `= 1.0`: creamy core vs soap-bubble ring, flipping sign near vs far), mechanical **cat's-eye** corner clipping, and energy-neutral **LoCA**.
   - **Full-Res Hybrid Highlight Bokeh Splatting (`2_c/2_d`, Vulkan Movie):** `c2_dof_presort` extracts isolated HDR highlights (`luma_ev > 1.55`, local contrast / anti-sky gate) and subtracts exact excess flux from the gather input before 2×2 downsampling; `2_c` bins up to 16K sprites into 16×16 full-res tiles; `2_d` evaluates up to 64 sprites/tile cooperatively in 2 KB LDS with foreground silhouette occlusion, exact polygonal/soap-bubble/swirly/cat's-eye/LoCA/comatic shape, and self-clears `tile_counts` & `sprite_count`.
   - `c2_dof.fsh` composites sharp + Far + Near + `colortex7` splats + wide-open **Corner MTF Softness** + lightweight asymmetric **In-Focus Corner Coma** on corner stars/lanterns.
2. **`composite4_a/b/4` — Compute Auto-Exposure, AF, Camera Solver & CoC-Aware TAA** (`c4_histogram_build.csh`, `c4_camera_solve.csh`, `c4_taa_exposure.{vsh,fsh}`):
   - Quarter-res (`0.25×0.25`) LDS 64-bin histogram (`[-9..+6]` log2 luma = 15 stops, Rec.2020 weights, Evaluative / Spot / Uniform metering) + Gaussian center-zone AF depth accumulator. **Eliminates `colortex0MipmapEnabled = true`.**
   - Single-workgroup (`128` threads) reduction self-clears raw bins, computes continuous **trimmed log-mean** across `[HISTOGRAM_TARGET ± 0.25]` (strictly locked to Histogram in Movie mode regardless of Gameplay `AUTO_EXPOSURE`), adapts in EV space, pulls focus in log-distance space (publishing `focus_vel` for TAA), solves the coupled Exposure Triangle (`Program Auto` / `Av` / unbiased `Manual M` decoupled from `AUTO_EXPOSURE_BIAS`), computes thin-lens **Focus Breathing** zoom (`<= 1.0`), instantaneous zero-lag **Rolling Shutter** angular UV velocity (soft-knee saturated for mouse flicks), inscribed sensor crop dimensions, and resolves `CAMERA_LENS_PRESET` (`0..6`, realtime without shader reload!) including sensor-scaled prime focal lengths.
   - `c4_taa_exposure.fsh` reads `colortex13` (`BL` half-res `signed_coc`, `TL` `near_alpha`) and `colortex7` (Vulkan Movie analytic highlight bokeh splats) plus `camera_state.focus_vel` to reject stale history on foreground bokeh bleed edges, crisp polygonal splats, and active focus pulls while preserving free temporal Vogel convergence when static and leaving in-focus pixels 100% untouched.
3. **`composite5_a..j` (Vulkan Movie) / `composite5..18` (Gameplay & OpenGL) — Wave-Optics Glare & 3D Snell Multi-Element Lens Flare:**
   - **Gameplay / OpenGL:** Jimenez 5-box exposure-scaled Karis downsample (`c5_c10_bloom_downsample.fsh`), unrolled 9-tap separable Gaussian (`c12/c13`), physically decayed per-octave veil upsampling (`c14_c18`).
   - **Vulkan Movie (`ComputeOnlyPass` on `composite5` when `BLOOM` is ON; `composite5..18` disabled):**
     - `c5_a..d`: synthesizes **complex entrance pupil** $P(u,v) = T(u,v) \cdot e^{i W(u,v)}$ (`N`-blade curved polygon + anamorphic squeeze + micro-dust from `lens_dirt_tex` + 4 cleaning micro-scratches + azimuthal ciliary filaments + Zernike wavefront phase $Z_4^0, Z_2^2, Z_3^3$) → 2D FFT → `|F{P}|² / N³` → 9-wavelength CIE Rec.2020 integration (`440..658 nm`) + inner/wide optical scattering veil (`r0=3.4`, `r1=26.0`, `core=21%`) + circular window `[140..232]` → 2D FFT → packed FP16 `otf_r/g/b` + exact DC `inv_psf_sum` (cached via extended `cached_hash`).
     - `c5_e`: safely publishes `cached_hash` after `c5_d`'s barrier; aspect-preserved padded HDR prefilter separating 1-px specular fireflies (`180/exp`) from coherent multi-pixel solar discs (`5200/exp`) → Horizontal 512-pt Forward FFT.
     - `c5_f`: fused Vertical Forward FFT → `cmul(spec, otf * inv_psf_sum)` → LDS bit-reverse → Vertical Inverse FFT.
     - `c5_g`: Horizontal Inverse FFT + rain-boosted `lens_dirt_tex` → `colorimg13`.
     - `c5_h` (`c5_flare_sources.csh`): 1 single 256-thread WG evaluates Sun & Moon visibility (13-tap `depthtex0` sky-fraction on-screen seamlessly blended into 5-ray `voxel_img` cone + `colortex8` cloud shadow off-screen, smoothed by `exp(-18*dt)`) + parallel LDS tree-argmax finding Top-6 distinct **non-sky** (`depth < 1.0`) bright world lights via energy-weighted centroids with inter-frame rotation-predicted nearest-neighbor tracking and smooth FPS-independent fade-in/fade-out (`exp(-14*dt)` / `exp(-12*dt)`).
     - `c5_i` (`c5_flare_trace.csh`): `16×8` WGs (`5×5 = 25` threads each) execute true non-paraxial 3D Snell ray tracing through patent-calibrated `Double-Gauss`, `Cooke Speed Panchro`, or `Anamorphic Front-Cylinder` prescriptions (zero file-scope `const` arrays), exact $\text{MgF}_2$ Airy thin-film reflectance $R(\lambda,\theta,d)$, and Abbe Cauchy glass dispersion; least-squares fits an exact `2×2` Jacobian `J`, inverse `invJ`, cat's-eye barrel circle, caustic ring strength, and area-conserving energy into `bufferObject.12`.
     - `c5_j` (`c5_flare_render.csh`): half-res 16×16 tile-culled compute evaluates every overlapping ghost **analytically at infinite resolution** (`ZERO` mesh seams, `ZERO` TIR holes) + **Off-Screen Sun/Moon Veiling Glare** (grazing-angle haze, rainbow arc, off-screen `lens_dirt_tex` ignition) → `colorimg7` BL quadrant.
4. **`composite19` — Glare Combine, Film Halation, Physical Vignette, Grading & Tonemap** (`c19_color_grading.fsh`, `tonemap_operators.glsl`):
   - Composites `colortex13` FFT glare (`scene * (1 - veil) + glare`), `colortex7` analytic 3D Snell ghosts + off-screen glare, and a subtle `22%` smooth diffuse internal halo + anamorphic streak supplement.
   - **35mm Film Halation:** 12-tap concentric circular kernel (`2.0 px` + `4.2 px`, per-tap soft compression) + wide `colortex13` wing in Kodak Vision3 deep red-orange `vec3(1.00, 0.22, 0.035)`.
   - **Physical Vignette:** inscribed-sensor `cos⁴(θ)` × wide-open mechanical image-circle vignetting, preserving cave/blindness/darkness gameplay cues.
   - **Tonemappers:** `tonemap_lottes` (default), `tonemap_agx`, `tonemap_pbr_neutral`.
5. **`composite20` — Shutter-Angle Velocity Motion Blur** (`c20_motion_blur.fsh`):
   - Centered symmetric `[-0.5, +0.5]` blue-noise-jittered depth-aware blur scaled by `camera_state.shutter_blur_scale` in Movie mode (`CAMERA_MOTION_BLUR`).
6. **`final` — Unified Geometric Warp, Lateral CA, CAS, Physical ISO Grain & Dithering** (`final.fsh`):
   - Single-resample `apply_optical_geometry` combining **Brown-Conrady Distortion + Focus Breathing + Anamorphic Mumps + zero-lag Rolling Shutter**, followed by cubic radial **Lateral CA**, corner-MTF-modulated **CAS**, post-CAS **Physical ISO Film Grain**, and 8-bit Bayer dithering.

---

## 3. Realtime Camera Style Presets (`CAMERA_LENS_PRESET` `0..8` in `realtime.properties`)

All optical presets & sliders live in `shaders/realtime.properties` and update instantaneously on Iris 26.4+ without shader reload. Presets use plain, self-explanatory style names with zero brand jargon and physically calibrated distinct aesthetics.

| ID | Style Preset | Focal / Blades / Squeeze | SA / Swirl / Curv / Coma / MTF | Coating / Dust / Halation | Dist / LatCA / Breath / RS |
|---:|---|---|---|---|---|
| `0` | **Custom (Manual Sliders)** | manual sliders | all manual realtime sliders | `110 nm` / manual | manual realtime sliders |
| `1` | **Clean Modern** *(default)* | `40mm` / `9` round / `1.0×` | `-0.10` / `0.00` / `0.02` / `0.04` / `0.04` | `99 nm` / `0.20` / `0.18` | `0.00` / `0.10` / `0.02` / `0 ms` |
| `2` | **Warm 1970s Film** | `50mm` / `9` curved / `1.0×` | `-0.58` / `0.22` / `0.42` / `0.35` / `0.48` | `82 nm` / `0.85` / `1.05` | `-0.02` / `0.65` / `0.55` / `0 ms` |
| `3` | **Anamorphic Widescreen** | `50mm` / `8` curved / `2.0×` | `-0.20` / `0.18` / `0.32` / `0.32` / `0.42` | `118 nm` / `0.60` / `0.55` | `-0.045` / `0.55` / `0.60` / `0 ms` |
| `4` | **Swirly Vintage** | `58mm` / `8` curved / `1.0×` | `+0.32` / `0.95` / `0.82` / `0.82` / `0.68` | `86 nm` / `0.80` / `0.60` | `+0.02` / `0.65` / `0.75` / `0 ms` |
| `5` | **Soap-Bubble Bokeh** | `85mm` / `7` round / `1.0×` | `+0.95` / `0.25` / `0.55` / `0.55` / `0.62` | `90 nm` / `0.75` / `0.55` | `+0.01` / `0.55` / `0.80` / `0 ms` |
| `6` | **Uncoated Neon / Street** | `35mm` / `6` hex / `1.0×` | `+0.25` / `0.20` / `0.35` / `0.72` / `0.65` | `0 nm` / `1.85` / `0.90` | `-0.05` / `1.15` / `0.65` / `10 ms` |
| `7` | **Dreamy Lo-Fi** | `28mm` / `5` pent / `1.0×` | `-0.85` / `0.60` / `0.90` / `0.88` / `0.92` | `78 nm` / `1.40` / `1.45` | `-0.14` / `1.65` / `0.95` / `14 ms` |
| `8` | **Smartphone** | `15mm` / round / `1.0×` | `0.00` / `0.00` / `0.04` / `0.08` / `0.05` | `104 nm` / `1.50` / `0.00` | `0.00` / `0.08` / `0.08` / `12 ms` |

---

## 4. Key Invariants & Lessons Learned (Do Not Regress)

1. **Cross-workgroup `cached_hash` barrier:** Never write `fft_glare.cached_hash` inside `c5_fft_psf_v.csh` (`c5_d`); always publish it in `c5_fft_scene_h.csh` (`c5_e`) after the full pipeline barrier, and ensure `c5_a..e` hash the exact same parameter tuple.
2. **Never rasterize discrete coarse 3D Snell ghost meshes directly:** Dropped TIR/off-lens vertices punch jagged Pac-Man holes and sawtooth shards, while flat per-triangle `1/|det J|` creates faceted seams. Always least-squares fit the traced 3D Snell ray bundle to an analytic `2×2` inverse Jacobian + smooth barrel circle in `c5_flare_trace.csh` and evaluate at infinite resolution in `c5_flare_render.csh`.
3. **Respect $\text{MgF}_2$ quarter-wave interference order ($4 n_c d$):** With $n_c = 1.38$, `82–85 nm` cancels blue → warm amber reflection; `99–100 nm` cancels green → neutral emerald-magenta; `118 nm` cancels red → sapphire-cyan. Avoid `~148 nm`, which wraps into 2nd-order blue (`408 nm`).
4. **Never clobber `colortex6` RT-AO history in DoF:** Store DoF 16×16 tile max-CoC in `colorimg13`'s unused TR quadrant (`half_max + tile_coord`), never in `colorimg6`.
5. **Never let on-screen `Top-6` lamp discovery sample sky pixels (`depth >= 1.0`):** Sky gaps behind foliage otherwise spawn duplicate jumping ghosts; always gate `c5_flare_sources.csh` world-light scanning on `depth < 1.0 - 1e-5` and use `depthtex0` 13-tap disc fraction for on-screen Sun/Moon foliage occlusion.
6. **Preserve coherent multi-pixel solar flux in FFT prefilter:** Separate 1-px specular fireflies (`180/exp`) from coherent solar discs (`5200/exp`) in `c5_fft_scene_h.csh` so midday Sun blooms organically at terrain exposure without pumping auto-exposure.
7. **Zero temporal IIR lag or dynamic zoom-guard on Rolling Shutter:** Use instantaneous angular velocity with soft-knee saturation and pure scanline UV shear so verticals snap upright the instant camera rotation stops.
8. **Iris reserved identifier & Vulkan RADV hygiene:** Never name any GLSL variable `iris_*` (rejected by Iris `TransformPatcher`). Keep `FArr == 0` (no dynamically indexed file-scope `const` arrays — use `switch` helpers), pair `memoryBarrierShared(); barrier();` in LDS passes, and guard all Vulkan-only options/passes/SSBOs with `#ifdef IRIS_VULKAN` in `shaders.properties`.

---

## 5. Remaining Future Roadmap

1. **Dynamic Refractive Raindrops on Front Element** (deferred intentionally): stateful GPU droplet SSBO with rain/roof/pitch-gravity accumulation, coalescence, sliding trails, and aperture-coupled bokeh bloom.

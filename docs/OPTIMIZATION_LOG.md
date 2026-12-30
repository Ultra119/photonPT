# GPU Optimization Playbook & Proven Takeaways

Distilled reference of verified performance findings, RDNA2 / Vulkan SPIR-V / Iris compiler rules, and rejected dead-ends from previous optimization passes (`fc59814` → `2729828`). Use this as guardrails before starting new optimization work (see [OPTIMIZATION_PLAN.md](OPTIMIZATION_PLAN.md) for the active roadmap).

**Reference Rig:** AMD Radeon RX 6800 XT (`RADV NAVI21`, Mesa `26.3.2`), Minecraft `26.4.1`, Iris `1.12.5+mc26.4.1`, Sodium `0.9.4+mc26.4`, `1920×1006`, locked `2395–2400 MHz`.

---

## 1. Historical Milestone Progression (`1920×1006`, `ultra`, locked `2400 MHz`)

| Milestone | Backend | Wall (ms) | FPS | Key Drivers |
|---|---|---:|---:|---|
| `fc59814` Baseline | OpenGL `radeonsi` | `12.83` | `78.0` | Initial PTGI + ReSTIR + clouds |
| OpenGL Pass 1–2 (`K1–K8`) | OpenGL `radeonsi` | `10.19–11.03` | `90.7–98.1` | ReSTIR W32 occupancy (`2→3`, `3→4`), W64→W32 temporal/filter/shadow, `deferred4` anti-unroll (`602→37` SpS), micro-voxel AO (`-80%`), froxel emitter depth-culling |
| `6f7e518` Initial Vulkan | Vulkan `RADV` | `14.88` *(rain)* | `67.2` | SPIR-V `const`-array scratch explosion (`55–85 KB/wave`) + `--ssa-rewrite` `OpUndef OpPhi` bloat |
| `4fb965d` Vulkan Pass 1 (`K9–K11`) | Vulkan `RADV` | `10.75` *(rain)* / `8.40` *(clear)* | `93.0` / `119.1` | `-4.13 ms` (`+38%`): zero scratch/VGPR spills, HW linear clouds, `HAS_F16`, `HAS_SUBGROUP` |
| `b6ccb06` / `2729828` Vulkan Pass 2 (`K12`) | Vulkan `RADV` | `9.02–9.53` | `105–111` | Single-exit FP16 DDA (`-14%` on `d1_a`), `shadow.culling=reversed` (`-34.5%` on shadow solid), shadow face-cache 1/4 amortization |
| `31f3df8` Current (post new features) | Vulkan `RADV` | `10.84` | `92.2` | Added full PT reflections + glass/water, 4× sky map (`384×216`), fog revamp, cinema post-FX |

*Reference all-preset Vulkan timings at `2729828` (`1920×1006`, `2400 MHz`):* `low` `4.48 ms` (`223 FPS`), `medium` `5.91 ms` (`169 FPS`), `high` `8.55 ms` (`117 FPS`), `ultra` `9.53 ms` (`105 FPS`), `screenshot` `91.7 ms` (`10.9 FPS`).

---

## 2. Proven Optimization Lifehacks (Lossless & Cross-Vendor)

### Vulkan / SPIR-V / `shaderc -O` Traps (Huge Wins)
1. **Never dynamically index file-scope `const` arrays on Vulkan (`FArr > 0`).** OpenGL `radeonsi` lowers them to zero-cost `rodata`, but `shaderc` clones a separate stack-allocated `OpVariable Function` copy at every inlined call site — causing massive `scratch_store` traffic even before early-outs (`-2.91 ms` once fixed). Replace with bit-packed math or compact `switch` helpers.
2. **Eliminate uninitialized `out` parameters inside loops (`UPhi > 0`).** `spirv-opt --ssa-rewrite` promotes `out` parameters not assigned on every path inside a loop into cyclic loop-carried `OpUndef OpPhi`s (`+48..+96` VGPRs on RADV). Return compact values (`vec4`/`vec2`/`uint`) by value instead of `out` params, and replace 1-iteration `for (i < 1 && cond)` wrapper loops with `if (cond)`.
3. **Single-exit DDA loops + `f16` loop-carried state.** Replacing mid-loop `return` statements with `break` + `f16vec3` accumulators trims live ranges and `OpUndef OpPhi`s cleanly (`deferred1_a`: `192 → 160 VGPR`, `-13.9%`).
4. **Never move hot raymarch/cloud uniforms into `realtime.properties`.** Making compile-time constants dynamic uniforms breaks constant folding and costs occupancy (e.g. `CLOUDS_*` in `realtime.properties` bumped `deferred2_c` `128 → 144 VGPR`, `+0.12 ms`).

### Occupancy, Register Pressure & Wave Size
5. **Wave64 → Wave32 (`layout(local_size_x = 8, local_size_y = 4)`).** Aligns compute workgroups to 32 threads (1 AMD Wave32 / 1 NVIDIA warp / 2 Intel SIMD16), halving branch divergence and removing SGPR spills on temporal/filter/shadow/reflection passes (`-8%` to `-25%`).
6. **Occupancy buckets decide real speedups.** Cutting registers only wins GPU ms when `VGPR` actually crosses a `Max Waves` threshold (`160 → 128 → 112 → 96 → 80` in W32; `168 → 128 → 96 → 64` in W64). Check both `vk_stats.py` and locked-clock ms before keeping a refactor.
7. **Defer/reload around DDA hot loops.** Pack small scalars/flags into bitfields (`uint`) or FP16 (`uvec2`), defer `imageLoad`/winner struct unpacking until after visibility DDA, and reload L1-cached guide/reservoir data after loops rather than carrying 15–25 live VGPRs across ray traversal.
8. **Selective anti-unroll (`N + int(frameCounter < -1)`).** Suppress compiler unrolling *only* when the loop body is heavy enough to trigger spills or drop occupancy (e.g. 13× bilateral upsample, 4× SSR march, 3×3 temporal neighborhoods, 12× hand WorldCache probes: `deferred4` `602 → 37` SpS, `168 → 96 VGPR`).
9. **Use Iris 26.4 native Vulkan features with OpenGL fallback:**
   - Hardware linear sampling on custom textures (`HAS_HW_CUSTOM_LINEAR`) beats manual 8/24-tap `texelFetch` trilinear loops.
   - `HAS_F16` on dense math loops (clouds, path-trace structs) crosses VGPR buckets losslessly.
   - `HAS_SUBGROUP` (`subgroupAny`, `subgroupBallot`) replaces LDS atomics/barriers on fast early-out tiles (`-28%` on `deferred4_b`).

### Algorithmic & Pipeline Architecture
10. **Fuse identical bilateral upsamples.** Sampling half-res Contact AO inside RTGI's existing 4-tap bilateral loop (`RTGI_RESOLUTION == 1`) removes an entire full-res unproject/normal/geometry-weight loop in `deferred4`.
11. **Specialize tiny rays instead of calling full DDA.** A minimal micro-voxel AO DDA with hoisted start-cell fetch cut total AO cost by `-80%` (`0.49 → 0.10 ms`). Short 4.5-block sun visibility rays win with compact 1-step DDA (no 4-step prefetch).
12. **Stationary-camera & early-out fast paths.** Exact 1-tap paths on static camera avoid 2×2/5-tap Catmull-Rom overhead (TAA, AO, shadows); 4-tap `depthtex1` culling skips occluded froxels; exact voxel AABB + `existing_voxel >= header_bits` + fixed-shape vertex-0 rejection cut `shadow.vsh` work.
13. **Safe-zone shadow culling (`shadow.culling = reversed` + `voxelDistance = RT_CLIPMAP_SIZE / 2`).** Preserves 100% 360° voxelization inside the clipmap while enabling frustum culling outside it (`-34.5%` on `Shadow Terrain solid`).
14. **Amortize slow-changing shadow face-cache writes.** Updating `bufferObject.7` from `shadow.vsh` at 1/4 cells/frame while keeping `gbuffers_terrain` at 100%/frame saves vertex SSBO contention with zero visual lag.

### Measurement Discipline
15. **Always lock/verify `sclk` + TDP (`2395–2400 MHz`) and freeze ticks.** On RX 6800 XT (230W PPT), unpaced runs throttle clocks up to 1.5×. Never compare two runs at different `sclk`.
16. **Don't ignore `unrec = wall_ms - sum(recorded_passes)`.** Fullscreen fragment passes (`prepare*`, `deferred`, `deferred2..4`, `composite1..21`) are untimed by `profile_frames` and hide inside `unrec`; always bisect them with single-feature ABA toggles (`vk_ablate.py`).

---

## 3. Proven Dead-Ends — Do Not Repeat

| Experiment | Outcome | Why It Failed |
|---|---|---|
| **Merging heterogeneous DDA rays** (long path + short sun + NEE) into one runtime-switched state machine in `deferred1_a` | **`+0.40 ms` regression** despite `Scratch 3072 → 0 B` | Occupancy stayed stuck at `MaxWaves = 2`, while mixing short & long rays in one Wave32 serialized divergent lanes and disabled dead-code elimination of ray-mode branches. |
| **Anti-unrolling tight 8-tap gather loops** (emitter octree children, RIS candidate loop) | **`+0.08–0.12 ms` regression** despite `-20..35 KB` code | Unrolling tight memory-bound loops enables parallel SSBO loads (MLP); breaking unroll serialized fetches without raising `MaxWaves`. |
| **Dropping `AIR_PREFETCH 4` or ray dedup** in long-ray GI spatial (`deferred1_e`) | **`+0.062 ms` regression** | Long GI rays (up to 56 blocks) need 4-step prefetch to hide 3D texture latency; use 1-VGPR L1-cached index dedup + `AIR_PREFETCH 4` for GI and `AIR_PREFETCH 2` for short DI rays. |
| **Packing unrelated loop scalars into `f16vec4`** in `troposphere.glsl` | **`+0.114 ms` regression** (`128 → 144 VGPR`) | Overlapping 4-component live ranges + `OpCompositeInsert` increased register pressure instead of reducing it. |
| **Rewriting Bloom (`composite5..18`) into compute** | **Deprioritized** | ABA toggle proved all 14 Vulkan Bloom FBO passes combined cost only **`0.05–0.06 ms`**. |
| **Depth-only `/* DRAWBUFFERS: N */` in `shadow_solid.fsh`** | **Rejected by Iris 1.12.5** | Throws `IllegalArgumentException: negative render target`. |
| **Enabling `VOXEL_DDA_USE_OCCUPANCY` below `INFO >= 4`** | **Net overhead** | Occupancy mark atomics in `voxel_update`/`reinject`/`emitter_index` only pay off on `screenshot` tier (`INFO >= 4`). |

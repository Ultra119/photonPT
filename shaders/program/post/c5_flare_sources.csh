/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Multi-Element Lens Flare (Pass H / composite5_h)

  Vulkan Movie mode only (1 single workgroup = 256 threads):
    1. Overworld: evaluates analytic Sun (src 0) and Moon (src 1) on-screen AND
       off-screen (up to ~35 deg beyond frame edge!):
         - On-screen: exact 13-tap solar-disc sky fraction in depthtex0 (zero
           leaking through trunks, bamboo, or leaves!)
         - Off-screen: 5-ray cone visibility in voxel_img (step 0.55..1.25 blocks)
           + colortex8 cloud shadow + eye_skylight
         - FPS-independent temporal smoothing (exp(-18 * dt)) prevents strobing
           when fine foliage passes across the solar disc!
    2. All 3 dimensions: stratified scan of colortex5 restricted strictly to
       NON-SKY world geometry (depth < 1.0 - 1e-5: torches, lanterns, lava,
       water glints — NEVER sky gaps through leaves!) using energy-weighted
       centroids + rotation-predicted nearest-neighbor tracking & smooth
       FPS-independent fade-in/fade-out across frames so torch/lantern ghosts
       breathe organically around corners and through caves!

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 1, 1);

uniform sampler2D colortex5; // TAA-resolved HDR scene color
uniform sampler2D depthtex0; // Exact per-pixel depth (for foliage occlusion & sky reject!)
#if defined WORLD_OVERWORLD
uniform sampler2D colortex4; // Sky map (191,0 = solar radiance)
#ifdef CLOUD_SHADOWS
uniform sampler2D colortex8; // Cloud shadow map
#endif
uniform usampler3D voxel_sampler;

uniform vec3 sun_dir;
uniform vec3 moon_dir;
uniform vec3 view_sun_dir;
uniform vec3 view_moon_dir;
uniform vec3 cameraPosition;
uniform vec3 cameraPositionFract;
uniform float rainStrength;
uniform float eye_skylight;
uniform float biome_cave;
uniform int isEyeInWater;
#endif

uniform mat4 gbufferModelView;
uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferProjection;
uniform mat4 gbufferPreviousProjection;
uniform float aspectRatio;
uniform float frameTime;

#include "/include/sky/projection.glsl"
#include "/include/utility/color.glsl"
#include "/include/post_processing/camera_state.glsl"
#if defined WORLD_OVERWORLD
#include "/include/lighting/voxel/voxel_constants.glsl"
#endif

#define LENS_FLARE_RW
#include "/include/post_processing/lens_flare_common.glsl"

shared vec4  s_cand_uv_luma[256]; // (centroid_u, centroid_v, score_ev, valid_flag)
shared vec3  s_cand_rgb[256];
shared float s_red_val[256];
shared uint  s_red_idx[256];
shared uint  s_bfs_q[256];        // 8-connected cluster flood-fill queue (1 KB LDS, 0 B scratch)

// Compact LDS state for temporal tracking of the 6 world light slots (2..7)
// Stored in shared memory -> ZERO OpVariable Function arrays / 0 B scratch on RADV!
shared vec4  s_prev_dv[6];
shared vec4  s_prev_ra[6];
shared vec2  s_prev_pred[6];
shared vec4  s_new_dv[6];
shared vec4  s_new_ra[6];
shared uint  s_prev_matched[6];
shared uint  s_cand_matched[6];

// Reconstruct normalized view-space ray direction & off-axis angle from screen UV
vec4 flare_view_dir_and_angle(vec2 screen_uv) {
    vec2 ndc = screen_uv * 2.0 - 1.0;
    vec3 vdir = normalize(vec3(
        ndc.x / max(gbufferProjection[0][0], 0.1),
        ndc.y / max(gbufferProjection[1][1], 0.1),
        -1.0
    ));
    float off_axis = acos(clamp(-vdir.z, 0.0, 1.0));
    return vec4(vdir, off_axis);
}

#if defined WORLD_OVERWORLD
// Exact 25-tap Vogel solar-disc sky-fraction test against depthtex0 around on-screen
// Sun/Moon. Measures true visible disc area fraction [0..1] so a tiny leaf pinhole
// produces proportionally faint flare flux (~4%) instead of full-Sun intensity!
float eval_screen_sky_fraction(vec2 src_uv) {
    vec2 asp_inv = vec2(rcp(max(aspectRatio, 0.25)), 1.0);
    // ~0.75 deg effective solar disc radius
    const float r_disc = 0.0115;
    const int N_TAPS = 25;
    const float golden_angle = 2.39996323;

    float open_w = 0.0;
    float w_sum = 0.0;

    for (int i = 0; i < N_TAPS; ++i) {
        float r_n = sqrt((float(i) + 0.5) * (1.0 / float(N_TAPS)));
        float ang = float(i) * golden_angle;
        vec2 u = src_uv + vec2(cos(ang), sin(ang)) * (r_n * r_disc * asp_inv);
        if (all(greaterThanEqual(u, vec2(0.001))) && all(lessThanEqual(u, vec2(0.999)))) {
            // Limb-darkened solar disc weighting (center brightest, edge softer)
            float w = 1.0 - 0.35 * r_n * r_n;
            float d = textureLod(depthtex0, u * taau_render_scale, 0.0).x;
            open_w += w * step(1.0 - 1e-5, d);
            w_sum += w;
        }
    }

    return open_w / max(w_sum, 1e-4);
}

// Single tight voxel raymarch (step 0.55..1.35 blocks) so thin trunks & canopies don't get skipped.
float trace_single_voxel_ray(vec3 origin, vec3 world_dir) {
    vec3 p = origin + world_dir * 0.55;
    float trans = 1.0;
    float step_len = 0.55;

    for (int i = 0; i < 48; ++i) {
        ivec3 cell = ivec3(floor(p));
        if (!is_inside_voxel_grid(cell)) {
            break;
        }
        uint payload = texelFetch(voxel_sampler, cell, 0).r;
        if (payload != 0u) {
            bool is_emitter = (payload >> 31u) != 0u;
            bool is_trans = ((payload >> 23u) & 1u) != 0u;
            uint shape = (payload >> 19u) & 0xFu;
            if (!is_emitter && shape != VOXEL_SHAPE_PLANT && shape != VOXEL_SHAPE_COVER) {
                if (is_trans || shape == VOXEL_SHAPE_GLASS || shape == VOXEL_SHAPE_PANE_OR_FENCE) {
                    trans *= 0.55;
                } else {
                    trans *= 0.06;
                    if (trans < 0.02) {
                        return 0.0;
                    }
                }
            }
        }
        p += world_dir * step_len;
        step_len = min(step_len * 1.022, 1.35);
    }
    return trans;
}

// 5-ray soft cone in voxel_img for smooth off-screen Sun/Moon occlusion behind roofs/trees.
float trace_sky_voxel_visibility(vec3 world_dir) {
    if (biome_cave > 0.85 || isEyeInWater != 0) {
        return 0.0;
    }
    vec3 origin = scene_to_voxel_space(vec3(0.0));
    vec3 up_ref = (abs(world_dir.y) > 0.92) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
    vec3 right = normalize(cross(world_dir, up_ref));
    vec3 up = cross(right, world_dir);

    const float cone = 0.026; // ~1.5 deg soft angular cone
    float v = 0.36 * trace_single_voxel_ray(origin, world_dir)
            + 0.16 * trace_single_voxel_ray(origin, normalize(world_dir + right * cone))
            + 0.16 * trace_single_voxel_ray(origin, normalize(world_dir - right * cone))
            + 0.16 * trace_single_voxel_ray(origin, normalize(world_dir + up * cone))
            + 0.16 * trace_single_voxel_ray(origin, normalize(world_dir - up * cone));
    return clamp01(v);
}

void publish_celestial_source(
    int slot,
    vec3 world_dir,
    vec3 view_dir,
    vec3 base_rad,
    float cloud_vis,
    float dt
) {
    float prev_vis = clamp01(lens_flare.src_dir_vis[slot].w);
    if (isnan(prev_vis) || isinf(prev_vis)) {
        prev_vis = 0.0;
    }

    float elev = smoothstep(-0.02, 0.08, world_dir.y);
    if (elev <= 1e-4 || view_dir.z >= -0.25) {
        lens_flare.src_dir_vis[slot] = vec4(0.5, 0.5, 1.0, 0.0);
        lens_flare.src_rgb_ang[slot] = vec4(0.0);
        return;
    }

    vec4 clip = gbufferProjection * vec4(view_dir, 0.0);
    float inv_w = rcp(max(abs(clip.w), 1e-4));
    vec2 screen_uv = (clip.xy * inv_w) * 0.5 + 0.5;
    float off_axis = acos(clamp(-view_dir.z, 0.0, 1.0));

    // Lens hood only attenuates AFTER the celestial source leaves the viewport
    // (never clips on-screen corner Sun/Moon at wide 70-100 deg Minecraft FOV!)
    vec2 clamped_uv = clamp(screen_uv, vec2(0.0), vec2(1.0));
    float outside_uv = length((screen_uv - clamped_uv) * vec2(max(aspectRatio, 0.25), 1.0));
    float hood_vis = (1.0 - smoothstep(0.08, 0.65, outside_uv))
                   * (1.0 - smoothstep(1.12, 1.42, off_axis));
    if (hood_vis <= 1e-4) {
        lens_flare.src_dir_vis[slot] = vec4(screen_uv, view_dir.z, 0.0);
        lens_flare.src_rgb_ang[slot] = vec4(0.0, 0.0, 0.0, off_axis);
        return;
    }

    // Determine how far inside the screen [0..1]^2 the celestial body sits:
    //   - Inside screen: use exact pixel-level depthtex0 sky-fraction test!
    //   - Near/outside screen edge: blend seamlessly into 5-ray voxel_img cone!
    float edge_margin = min(min(screen_uv.x, 1.0 - screen_uv.x), min(screen_uv.y, 1.0 - screen_uv.y));
    float on_screen_w = smoothstep(-0.015, 0.035, edge_margin);

    float geom_vis = 0.0;
    if (on_screen_w > 0.99) {
        geom_vis = eval_screen_sky_fraction(screen_uv);
    } else if (on_screen_w < 0.01) {
        geom_vis = trace_sky_voxel_visibility(world_dir);
    } else {
        float sv = eval_screen_sky_fraction(screen_uv);
        float vv = trace_sky_voxel_visibility(world_dir);
        geom_vis = mix(vv, sv, on_screen_w);
    }

    float sky_open = smoothstep(0.15, 0.85, eye_skylight);
    float weather_att = 1.0 - 0.85 * clamp01(rainStrength);
    float raw_vis = elev * hood_vis * geom_vis * cloud_vis * sky_open * weather_att;

    // Smooth FPS-independent temporal response eliminates rapid foliage flicker
    // while tracking camera pans responsively (~55ms time constant)
    float smooth_vis = mix(raw_vis, prev_vis, exp(-18.0 * dt));

    vec3 rad = max0(base_rad);
    if (any(isnan(rad)) || any(isinf(rad))) {
        rad = vec3(0.0);
    }

    lens_flare.src_dir_vis[slot] = vec4(screen_uv, view_dir.z, smooth_vis);
    lens_flare.src_rgb_ang[slot] = vec4(rad, off_axis);
}
#endif

void main() {
    uint lid = gl_LocalInvocationIndex;
    float exposure = camera_get_exposure();
    float dt = clamp(frameTime, 0.0, 0.25);

    // Precompute celestial screen UVs so the world-light scanner strictly excludes
    // the Sun/Moon halo & DoF-bled foliage rims right around the Sun (eliminates
    // duplicate jumping flare chains when flying under leaves!).
    vec2 asp_vec = vec2(max(aspectRatio, 0.25), 1.0);
    vec2 asp_inv = vec2(rcp(asp_vec.x), 1.0);
    vec2 sun_excl_uv = vec2(-10.0);
    vec2 moon_excl_uv = vec2(-10.0);
#if defined WORLD_OVERWORLD
    if (sun_dir.y > -0.05 && view_sun_dir.z < -0.15) {
        vec4 sclip = gbufferProjection * vec4(normalize(view_sun_dir), 0.0);
        sun_excl_uv = (sclip.xy / max(abs(sclip.w), 1e-4)) * 0.5 + 0.5;
    }
    if (moon_dir.y > -0.05 && view_moon_dir.z < -0.15) {
        vec4 mclip = gbufferProjection * vec4(normalize(view_moon_dir), 0.0);
        moon_excl_uv = (mclip.xy / max(abs(mclip.w), 1e-4)) * 0.5 + 0.5;
    }
#endif

    // 1. Stratified 16x16 grid scan of colortex5 -> find compact NON-SKY HDR emitters
    //    (torches, lanterns, lava — NEVER sky holes or DoF-bled backlit leaves!).
    //    Uses flux-weighted area integration + energy-weighted centroid so tiny
    //    1-pixel glints stay faint and never match full-Sun flare intensity!
    int gx = int(lid & 15u);
    int gy = int(lid >> 4u);
    vec2 cell_size = vec2(1.0 / 16.0);
    vec2 cell_min = vec2(float(gx), float(gy)) * cell_size;

    float best_ev = 0.0;
    vec3  best_rgb = vec3(0.0);
    vec2  centroid_sum = vec2(0.0);
    float centroid_w = 0.0;
    int   bright_taps = 0;
    const float ev_thresh = 8.0;

    for (int sy = 0; sy < 4; ++sy) {
        for (int sx = 0; sx < 4; ++sx) {
            vec2 tap_uv = cell_min + (vec2(float(sx) + 0.5, float(sy) + 0.5) * 0.25) * cell_size;

            // Exclude angular halo around Sun (radius ~0.18) and Moon (radius ~0.09)
            if (length((tap_uv - sun_excl_uv) * asp_vec) < 0.18
                || length((tap_uv - moon_excl_uv) * asp_vec) < 0.09) {
                continue;
            }

            // Strictly reject sky pixels (Sun & Moon are handled analytically in slots 0 & 1!)
            float d = textureLod(depthtex0, tap_uv * taau_render_scale, 0.0).x;
            if (d >= 1.0 - 1e-5) {
                continue;
            }
            vec3 c = max0(textureLod(colortex5, tap_uv, 0.0).rgb);
            if (any(isnan(c)) || any(isinf(c))) {
                c = vec3(0.0);
            }
            float ev = dot(c, luminance_weights_rec2020) * exposure;

            if (ev > ev_thresh) {
                // Reject backlit foliage silhouettes / DoF-bled bright daytime sky edges:
                // if an adjacent pixel within +/-0.010 UV is bright sky (> 1.4 EV), this
                // tap is sky glow bleeding onto a leaf edge, NOT a true world light!
                // (Real torches/lanterns against dark night sky < 1.4 EV pass cleanly!)
                bool sky_bleed = false;
                const float r_chk = 0.010;
                for (int nb = 0; nb < 4; ++nb) {
                    vec2 off = (nb == 0) ? vec2(r_chk, 0.0)
                             : (nb == 1) ? vec2(-r_chk, 0.0)
                             : (nb == 2) ? vec2(0.0, r_chk)
                                         : vec2(0.0, -r_chk);
                    vec2 nuv = clamp(tap_uv + off * asp_inv, vec2(0.001), vec2(0.999));
                    float nd = textureLod(depthtex0, nuv * taau_render_scale, 0.0).x;
                    if (nd >= 1.0 - 1e-5) {
                        vec3 nc = max0(textureLod(colortex5, nuv, 0.0).rgb);
                        if (dot(nc, luminance_weights_rec2020) * exposure > 1.4) {
                            sky_bleed = true;
                            break;
                        }
                    }
                }
                if (sky_bleed) {
                    continue;
                }

                float w = ev - ev_thresh;
                centroid_sum += tap_uv * w;
                centroid_w += w;
                bright_taps++;
                if (ev > best_ev) {
                    best_ev = ev;
                    best_rgb = c;
                }
            }
        }
    }

    vec2 centroid_uv = (centroid_w > 1e-4) ? (centroid_sum / centroid_w) : (cell_min + 0.5 * cell_size);
    // Flux-proportional effective score: scales smoothly with visible bright area
    // (1 tiny bright tap gets ~0.35x weight vs a solid multi-tap emitter cluster!)
    // Keep uniform interior cells valid so 8-connected BFS merges extended
    // non-point emitters (End Rods, glowstone, lava) into ONE unified cluster!
    float area_frac = clamp01(float(bright_taps) * (1.0 / 4.0));
    float score_ev = best_ev * (0.35 + 0.65 * area_frac);
    float valid = (bright_taps > 0 && best_ev > ev_thresh) ? 1.0 : 0.0;

    if (best_ev > 24.0) {
        float capped_ev = 24.0 + 6.0 * log2(best_ev / 24.0);
        best_rgb *= capped_ev / max(best_ev, 1e-4);
    }

    s_cand_uv_luma[lid] = vec4(centroid_uv, score_ev, valid);
    s_cand_rgb[lid] = best_rgb * (0.35 + 0.65 * area_frac);

    // Thread 0 publishes Sun (slot 0) and Moon (slot 1)
    if (lid == 0u) {
#if defined WORLD_OVERWORLD
        float cloud_vis = 1.0;
#ifdef CLOUD_SHADOWS
        float cs = (
            textureLod(colortex8, vec2(0.50, 0.50), 0.0).x +
            textureLod(colortex8, vec2(0.47, 0.50), 0.0).x +
            textureLod(colortex8, vec2(0.53, 0.50), 0.0).x +
            textureLod(colortex8, vec2(0.50, 0.47), 0.0).x +
            textureLod(colortex8, vec2(0.50, 0.53), 0.0).x
        ) * 0.2;
        cloud_vis = 1.0 - (1.0 - clamp01(cs)) * CLOUD_SHADOWS_INTENSITY;
#endif

        vec3 sun_rad = max0(texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb);
        if (any(isnan(sun_rad)) || any(isinf(sun_rad))) {
            sun_rad = vec3(0.0);
        }
        float sun_luma = dot(sun_rad, luminance_weights_rec2020);
        vec3 sun_col = (sun_luma > 1e-4) ? (sun_rad / sun_luma) : vec3(1.0, 0.94, 0.84);
        float sun_flux = clamp(sun_luma * 0.35, 0.0, 10.0) / max(exposure, 0.05);
        publish_celestial_source(0, normalize(sun_dir), normalize(view_sun_dir), sun_col * sun_flux, cloud_vis, dt);

        vec3 moon_col = vec3(0.74, 0.86, 1.15);
        float moon_flux = 1.65 / max(exposure, 0.08);
        publish_celestial_source(1, normalize(moon_dir), normalize(view_moon_dir), moon_col * moon_flux, cloud_vis, dt);
#else
        lens_flare.src_dir_vis[0] = vec4(0.5, 0.5, 1.0, 0.0);
        lens_flare.src_rgb_ang[0] = vec4(0.0);
        lens_flare.src_dir_vis[1] = vec4(0.5, 0.5, 1.0, 0.0);
        lens_flare.src_rgb_ang[1] = vec4(0.0);
#endif
    }

    // Snapshot previous frame's 6 tracked world-light slots (2..7) and project
    // each active light through the inter-frame camera rotation for robust matching
    if (lid < 6u) {
        vec4 pdv = lens_flare.src_dir_vis[2u + lid];
        vec4 pra = lens_flare.src_rgb_ang[2u + lid];
        if (any(isnan(pdv)) || any(isinf(pdv)) || any(isnan(pra)) || any(isinf(pra)) || pdv.w <= 1e-4) {
            pdv = vec4(0.5, 0.5, 1.0, 0.0);
            pra = vec4(0.0);
        } else {
            pdv.w = clamp01(pdv.w);
            pra.rgb = max0(pra.rgb);
        }

        vec2 pred_uv = pdv.xy;
        if (pdv.w > 1e-4) {
            vec2 p_ndc = pdv.xy * 2.0 - 1.0;
            vec3 p_vdir = normalize(vec3(
                p_ndc.x / max(gbufferPreviousProjection[0][0], 0.1),
                p_ndc.y / max(gbufferPreviousProjection[1][1], 0.1),
                -1.0
            ));
            vec3 c_vdir = mat3(gbufferModelView)
                * (transpose(mat3(gbufferPreviousModelView)) * p_vdir);
            if (c_vdir.z < -0.15) {
                vec4 c_clip = gbufferProjection * vec4(c_vdir, 0.0);
                pred_uv = (c_clip.xy / max(abs(c_clip.w), 1e-4)) * 0.5 + 0.5;
            } else {
                pred_uv = vec2(-2.0, -2.0);
            }
        }

        s_prev_dv[lid] = pdv;
        s_prev_ra[lid] = pra;
        s_prev_pred[lid] = pred_uv;
        s_new_dv[lid] = vec4(0.5, 0.5, 1.0, 0.0);
        s_new_ra[lid] = vec4(0.0);
        s_prev_matched[lid] = 0u;
        s_cand_matched[lid] = 0u;
    }

    memoryBarrierShared();
    barrier();

    // Parallel 256-thread LDS tree argmax + 8-connected cluster flood-fill:
    // merges any extended non-point light (End Rod, glowstone wall, lava pool)
    // into ONE unified centroid (ZERO duplicate flare chains!) and smoothly
    // attenuates oversized area sources whose crisp point ghosts physically wash out.
    int found_cnt = 0;
    for (int iter = 0; iter < 8; ++iter) {
        vec4 cand = s_cand_uv_luma[lid];
        s_red_val[lid] = (cand.w > 0.5) ? cand.z : -1.0;
        s_red_idx[lid] = lid;
        memoryBarrierShared();
        barrier();

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                float other_v = s_red_val[lid + stride];
                if (other_v > s_red_val[lid]) {
                    s_red_val[lid] = other_v;
                    s_red_idx[lid] = s_red_idx[lid + stride];
                }
            }
            memoryBarrierShared();
            barrier();
        }

        if (lid == 0u) {
            float best_score = s_red_val[0];
            uint best_i = s_red_idx[0];
            if (best_score > 6.0 && found_cnt < 6) {
                // 8-connected BFS across all bright cells belonging to this light object
                uint q_head = 0u;
                uint q_tail = 0u;
                s_bfs_q[q_tail++] = best_i;
                s_cand_uv_luma[best_i].w = 0.0;

                vec2  cl_uv_sum = vec2(0.0);
                vec3  cl_rgb_sum = vec3(0.0);
                float cl_w_sum = 0.0;
                float cl_peak = 0.0;
                vec2  cl_min_uv = vec2(2.0);
                vec2  cl_max_uv = vec2(-1.0);
                int   cl_cells = 0;

                while (q_head < q_tail) {
                    uint cur = s_bfs_q[q_head++];
                    vec4 cdata = s_cand_uv_luma[cur];
                    vec3 crgb = s_cand_rgb[cur];
                    float cw = max(cdata.z, 0.1);

                    cl_uv_sum += cdata.xy * cw;
                    cl_rgb_sum += crgb * cw;
                    cl_w_sum += cw;
                    cl_peak = max(cl_peak, cdata.z);
                    cl_min_uv = min(cl_min_uv, cdata.xy);
                    cl_max_uv = max(cl_max_uv, cdata.xy);
                    cl_cells++;

                    int ux = int(cur & 15u);
                    int uy = int(cur >> 4u);
                    for (int dy = -1; dy <= 1; ++dy) {
                        int ny = uy + dy;
                        if (ny < 0 || ny >= 16) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            int nx = ux + dx;
                            if (nx < 0 || nx >= 16) continue;
                            uint ni = uint(ny * 16 + nx);
                            if (s_cand_uv_luma[ni].w > 0.5 && q_tail < 256u) {
                                s_cand_uv_luma[ni].w = 0.0;
                                s_bfs_q[q_tail++] = ni;
                            }
                        }
                    }
                }

                // Measure angular extent of the connected light object
                vec2 cl_uv = cl_uv_sum / max(cl_w_sum, 1e-4);
                vec3 cl_rgb = cl_rgb_sum / max(cl_w_sum, 1e-4);
                float extent = length((cl_max_uv - cl_min_uv) * asp_vec);
                float ext_fade = 1.0 - smoothstep(0.08, 0.38, extent);
                float cell_fade = 1.0 - smoothstep(3.0, 14.0, float(cl_cells));
                float compactness = ext_fade * cell_fade;

                if (compactness > 0.03) {
                    // Real radiometric hierarchy: non-solar lights (lamps, End Rods,
                    // water glints) are orders of magnitude dimmer than the Sun!
                    // In bright daylight (EV100 >= 10) they are barely a whisper;
                    // in dark caves/night (EV100 <= 6) they produce delicate ghosts.
                    float lowlight_w = mix(0.05, 0.75, smoothstep(10.0, 6.0, camera_state.ev100));
                    vec4 va = flare_view_dir_and_angle(cl_uv);
                    float vis = smoothstep(7.5, 24.0, cl_peak) * compactness * lowlight_w;
                    if (vis > 0.012) {
                        s_new_dv[found_cnt] = vec4(cl_uv, va.z, vis);
                        s_new_ra[found_cnt] = vec4(cl_rgb * 0.085, va.w);
                        found_cnt++;
                    }
                }
            }
        }
        memoryBarrierShared();
        barrier();
    }

    // Temporal nearest-neighbor association + smooth fade-in / fade-out for slots 2..7
    if (lid == 0u) {
        float asp = max(aspectRatio, 0.25);
        float dt_safe = clamp(frameTime, 0.001, 0.25);
        float pos_keep = exp(-38.0 * dt_safe);     // ~26ms micro-damping kills centroid jitter
        float fade_in_keep = exp(-14.0 * dt_safe); // ~70ms organic corner emergence
        float fade_out_keep = exp(-12.0 * dt_safe);// ~83ms smooth occlusion decay
        float col_keep = exp(-16.0 * dt_safe);     // Smooth torch/flame brightness tracking
        const float max_match_dist = 0.18;

        // Pass 1: Globally optimal greedy nearest-neighbor matching (max 6 pairs)
        for (int iter = 0; iter < 6; ++iter) {
            int best_p = -1;
            int best_c = -1;
            float best_d = max_match_dist;

            for (int p = 0; p < 6; ++p) {
                if (s_prev_matched[p] != 0u || s_prev_dv[p].w <= 1e-4) continue;
                vec2 p_uv = s_prev_pred[p];
                if (any(lessThan(p_uv, vec2(-0.25))) || any(greaterThan(p_uv, vec2(1.25)))) continue;

                for (int c = 0; c < 6; ++c) {
                    if (s_cand_matched[c] != 0u || s_new_dv[c].w <= 1e-4) continue;
                    vec2 diff = (s_new_dv[c].xy - p_uv) * vec2(asp, 1.0);
                    float d = length(diff);
                    if (d < best_d) {
                        best_d = d;
                        best_p = p;
                        best_c = c;
                    }
                }
            }

            if (best_p < 0) {
                break;
            }

            vec2 uv_s = mix(s_new_dv[best_c].xy, s_prev_pred[best_p], pos_keep);
            vec4 va_s = flare_view_dir_and_angle(uv_s);
            float prev_v = s_prev_dv[best_p].w;
            float cand_v = s_new_dv[best_c].w;
            float v_keep = (cand_v >= prev_v) ? fade_in_keep : fade_out_keep;
            float vis_s = mix(cand_v, prev_v, v_keep);
            vec3 rgb_s = mix(s_new_ra[best_c].rgb, s_prev_ra[best_p].rgb, col_keep);

            s_prev_dv[best_p] = vec4(uv_s, va_s.z, vis_s);
            s_prev_ra[best_p] = vec4(rgb_s, va_s.w);
            s_prev_matched[best_p] = 1u;
            s_cand_matched[best_c] = 1u;
        }

        // Pass 2: Smoothly fade out unmatched previous lamps at their rotation-predicted UV
        for (int p = 0; p < 6; ++p) {
            if (s_prev_matched[p] != 0u) continue;
            float prev_v = s_prev_dv[p].w;
            vec2 p_uv = s_prev_pred[p];
            float decayed_v = prev_v * fade_out_keep;
            bool near_frame = all(greaterThan(p_uv, vec2(-0.15))) && all(lessThan(p_uv, vec2(1.15)));
            if (decayed_v >= 0.005 && near_frame) {
                vec4 va_p = flare_view_dir_and_angle(p_uv);
                s_prev_dv[p] = vec4(p_uv, va_p.z, decayed_v);
                s_prev_ra[p].w = va_p.w;
            } else {
                s_prev_dv[p] = vec4(0.5, 0.5, 1.0, 0.0);
                s_prev_ra[p] = vec4(0.0);
            }
        }

        // Pass 3: Smoothly fade in newly discovered lamps into free (or weakest fading) slots
        for (int c = 0; c < 6; ++c) {
            if (s_cand_matched[c] != 0u || s_new_dv[c].w <= 1e-4) continue;
            int target = -1;
            float weakest_v = s_new_dv[c].w * 0.5;
            for (int p = 0; p < 6; ++p) {
                if (s_prev_dv[p].w <= 1e-4) {
                    target = p;
                    break;
                }
                if (s_prev_matched[p] == 0u && s_prev_dv[p].w < weakest_v) {
                    weakest_v = s_prev_dv[p].w;
                    target = p;
                }
            }
            if (target >= 0) {
                float start_v = s_new_dv[c].w * (1.0 - fade_in_keep);
                s_prev_dv[target] = vec4(s_new_dv[c].xyz, start_v);
                s_prev_ra[target] = s_new_ra[c];
                s_prev_matched[target] = 1u;
            }
        }

        // Publish updated tracked slots 2..7 to LensFlareBuffer
        for (int p = 0; p < 6; ++p) {
            lens_flare.src_dir_vis[2 + p] = s_prev_dv[p];
            lens_flare.src_rgb_ang[2 + p] = s_prev_ra[p];
        }
    }
}

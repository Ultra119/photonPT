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
       centroids so on-screen lamp ghosts track smoothly without grid jumping!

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

uniform mat4 gbufferProjection;
uniform float aspectRatio;
uniform float frameTime;

#include "/include/utility/color.glsl"
#include "/include/post_processing/camera_state.glsl"
#if defined WORLD_OVERWORLD
#include "/include/lighting/voxel/voxel_constants.glsl"
#endif

#define LENS_FLARE_RW
#include "/include/post_processing/lens_flare_common.glsl"

shared vec4  s_cand_uv_luma[256]; // (centroid_u, centroid_v, peak_ev, valid_flag)
shared vec3  s_cand_rgb[256];
shared float s_red_val[256];
shared uint  s_red_idx[256];

#if defined WORLD_OVERWORLD
// Exact 13-tap disc sky-fraction test against depthtex0 around on-screen Sun/Moon.
// Resolves every leaf, bamboo stalk, and trunk edge cleanly at full depth precision!
float eval_screen_sky_fraction(vec2 src_uv) {
    vec2 asp_inv = vec2(rcp(max(aspectRatio, 0.25)), 1.0);
    // ~0.9 deg effective disc radius matches solar disc + tight limb aperture
    float r_inner = 0.0055;
    float r_outer = 0.0125;

    float open_w = 0.0;
    float w_sum = 0.0;

    // Center tap (weight 2.0)
    vec2 tc = clamp(src_uv, vec2(0.001), vec2(0.999)) * taau_render_scale;
    float d0 = textureLod(depthtex0, tc, 0.0).x;
    open_w += 2.0 * step(1.0 - 1e-5, d0);
    w_sum += 2.0;

    // 4 inner ring taps
    for (int i = 0; i < 4; ++i) {
        float ang = float(i) * (0.5 * pi) + 0.3927;
        vec2 u = src_uv + vec2(cos(ang), sin(ang)) * (r_inner * asp_inv);
        if (all(greaterThanEqual(u, vec2(0.001))) && all(lessThanEqual(u, vec2(0.999)))) {
            float d = textureLod(depthtex0, u * taau_render_scale, 0.0).x;
            open_w += 1.25 * step(1.0 - 1e-5, d);
            w_sum += 1.25;
        }
    }

    // 8 outer ring taps
    for (int i = 0; i < 8; ++i) {
        float ang = float(i) * (0.25 * pi);
        vec2 u = src_uv + vec2(cos(ang), sin(ang)) * (r_outer * asp_inv);
        if (all(greaterThanEqual(u, vec2(0.001))) && all(lessThanEqual(u, vec2(0.999)))) {
            float d = textureLod(depthtex0, u * taau_render_scale, 0.0).x;
            open_w += 0.75 * step(1.0 - 1e-5, d);
            w_sum += 0.75;
        }
    }

    return open_w / max(w_sum, 1.0);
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

    float hood_vis = 1.0 - smoothstep(0.68, 1.02, off_axis);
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

    // 1. Stratified 16x16 grid scan of colortex5 -> find compact NON-SKY HDR emitters
    //    (torches, lanterns, lava, water glints — NEVER sky holes through leaves!)
    //    Uses energy-weighted centroid inside the cell to prevent 30px grid jumping!
    int gx = int(lid & 15u);
    int gy = int(lid >> 4u);
    vec2 cell_size = vec2(1.0 / 16.0);
    vec2 cell_min = vec2(float(gx), float(gy)) * cell_size;

    float best_ev = 0.0;
    vec3  best_rgb = vec3(0.0);
    vec2  centroid_sum = vec2(0.0);
    float centroid_w = 0.0;
    float sum_ev = 0.0;
    int   world_taps = 0;

    for (int sy = 0; sy < 4; ++sy) {
        for (int sx = 0; sx < 4; ++sx) {
            vec2 tap_uv = cell_min + (vec2(float(sx) + 0.5, float(sy) + 0.5) * 0.25) * cell_size;
            // Strictly reject sky pixels (Sun & Moon are handled analytically in slots 0 & 1!)
            float d = textureLod(depthtex0, tap_uv * taau_render_scale, 0.0).x;
            if (d >= 1.0 - 1e-5) {
                continue;
            }
            world_taps++;
            vec3 c = max0(textureLod(colortex5, tap_uv, 0.0).rgb);
            if (any(isnan(c)) || any(isinf(c))) {
                c = vec3(0.0);
            }
            float ev = dot(c, luminance_weights_rec2020) * exposure;
            sum_ev += ev;
            if (ev > 4.2) {
                float w = ev - 4.2;
                centroid_sum += tap_uv * w;
                centroid_w += w;
            }
            if (ev > best_ev) {
                best_ev = ev;
                best_rgb = c;
            }
        }
    }

    float mean_ev = (world_taps > 0) ? (sum_ev / float(world_taps)) : 0.0;
    vec2 centroid_uv = (centroid_w > 1e-4) ? (centroid_sum / centroid_w) : (cell_min + 0.5 * cell_size);
    float valid = (centroid_w > 1e-4 && best_ev > 4.8 && best_ev > mean_ev * 1.55) ? 1.0 : 0.0;

    if (best_ev > 24.0) {
        float capped_ev = 24.0 + 6.0 * log2(best_ev / 24.0);
        best_rgb *= capped_ev / max(best_ev, 1e-4);
        best_ev = capped_ev;
    }

    s_cand_uv_luma[lid] = vec4(centroid_uv, best_ev, valid);
    s_cand_rgb[lid] = best_rgb;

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

        vec3 sun_rad = max0(texelFetch(colortex4, ivec2(191, 0), 0).rgb);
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

    memoryBarrierShared();
    barrier();

    // Parallel 256-thread LDS tree argmax to pick Top-6 distinct on-screen world lights
    for (int k = 2; k < FLARE_MAX_SOURCES; ++k) {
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
            if (best_score > 4.8) {
                vec4 chosen = s_cand_uv_luma[best_i];
                vec3 chosen_rgb = s_cand_rgb[best_i];

                vec2 ndc = chosen.xy * 2.0 - 1.0;
                vec3 vdir = normalize(vec3(
                    ndc.x / max(gbufferProjection[0][0], 0.1),
                    ndc.y / max(gbufferProjection[1][1], 0.1),
                    -1.0
                ));
                float off_axis = acos(clamp(-vdir.z, 0.0, 1.0));
                float vis = smoothstep(4.8, 10.0, chosen.z);

                lens_flare.src_dir_vis[k] = vec4(chosen.xy, vdir.z, vis);
                lens_flare.src_rgb_ang[k] = vec4(chosen_rgb * 0.40, off_axis);

                // Suppress 3x3 cell neighborhood so all 6 sources are distinct lights
                int cx = int(best_i & 15u);
                int cy = int(best_i >> 4u);
                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = cy + dy;
                    if (ny < 0 || ny >= 16) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = cx + dx;
                        if (nx < 0 || nx >= 16) continue;
                        s_cand_uv_luma[ny * 16 + nx].w = 0.0;
                    }
                }
            } else {
                lens_flare.src_dir_vis[k] = vec4(0.5, 0.5, 1.0, 0.0);
                lens_flare.src_rgb_ang[k] = vec4(0.0);
            }
        }
        memoryBarrierShared();
        barrier();
    }
}

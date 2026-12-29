/*
--------------------------------------------------------------------------------

  Photon Shader — Physical Multi-Element Lens Flare (Pass H / composite5_h)

  Vulkan Movie mode only (1 single workgroup = 256 threads, ~0.015 ms):
    1. Overworld: evaluates analytic Sun (src 0) and Moon (src 1) on-screen AND
       off-screen (up to ~35 deg beyond frame edge!) with 48-step voxel_img
       camera-to-sky occlusion raymarch + colortex8 cloud shadow + eye_skylight
       so off-screen flare NEVER leaks through roofs, walls, trees, or caves!
    2. All 3 dimensions: stratified 16x16 block scan of colortex5 with 3x3-block
       non-maximum suppression in LDS to select the Top-6 brightest isolated
       on-screen light clusters (torches, lanterns, lava, water glints, beacons)
       for real 3D Snell multi-element lens ghosts indoors and at night!

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 1, 1);

uniform sampler2D colortex5; // TAA-resolved HDR scene color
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

#include "/include/utility/color.glsl"
#include "/include/post_processing/camera_state.glsl"
#if defined WORLD_OVERWORLD
#include "/include/lighting/voxel/voxel_constants.glsl"
#endif

#define LENS_FLARE_RW
#include "/include/post_processing/lens_flare_common.glsl"

shared vec4 s_cand_uv_luma[256]; // (uv.x, uv.y, luma_ev, valid_flag)
shared vec3 s_cand_rgb[256];
shared float s_red_val[256];
shared uint  s_red_idx[256];

#if defined WORLD_OVERWORLD
// Fast 48-step voxel visibility raymarch from camera toward sun_dir / moon_dir.
// Prevents off-screen Sun/Moon glare & ghosts when standing behind a wall, tree,
// or under a roof/overhang.
float trace_sky_voxel_visibility(vec3 world_dir) {
    if (biome_cave > 0.85 || isEyeInWater != 0) {
        return 0.0;
    }
    vec3 origin = scene_to_voxel_space(vec3(0.0));
    // Start 0.65 blocks out along ray to skip player head/feet cell
    vec3 p = origin + world_dir * 0.65;
    float trans = 1.0;

    // 48-step adaptive stride covers ~58 blocks of nearby terrain/trees/buildings
    float step_len = 0.85;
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
                    trans *= 0.62;
                } else {
                    // Solid opaque occluder (stone, wood, wall, roof)
                    trans *= 0.08;
                    if (trans < 0.02) {
                        return 0.0;
                    }
                }
            }
        }
        p += world_dir * step_len;
        step_len = min(step_len * 1.028, 2.0);
    }

    return trans;
}

void publish_celestial_source(
    int slot,
    vec3 world_dir,
    vec3 view_dir,
    vec3 base_rad,
    float cloud_vis
) {
    // Must be above horizon and in front of the front glass element (within ~72 deg of axis)
    float elev = smoothstep(-0.02, 0.08, world_dir.y);
    if (elev <= 1e-4 || view_dir.z >= -0.25) {
        lens_flare.src_dir_vis[slot] = vec4(0.5, 0.5, 1.0, 0.0);
        lens_flare.src_rgb_ang[slot] = vec4(0.0);
        return;
    }

    // Project view_dir onto screen UV (works cleanly even when outside [0, 1]^2!)
    vec4 clip = gbufferProjection * vec4(view_dir, 0.0);
    float inv_w = rcp(max(abs(clip.w), 1e-4));
    vec2 screen_uv = (clip.xy * inv_w) * 0.5 + 0.5;
    float off_axis = acos(clamp(-view_dir.z, 0.0, 1.0));

    // Reject if > 58 deg off optical axis (blocked by mechanical lens hood / barrel)
    float hood_vis = 1.0 - smoothstep(0.68, 1.02, off_axis);
    if (hood_vis <= 1e-4) {
        lens_flare.src_dir_vis[slot] = vec4(screen_uv, view_dir.z, 0.0);
        lens_flare.src_rgb_ang[slot] = vec4(0.0, 0.0, 0.0, off_axis);
        return;
    }

    float vox_vis = trace_sky_voxel_visibility(world_dir);
    float sky_open = smoothstep(0.15, 0.85, eye_skylight);
    float weather_att = 1.0 - 0.85 * clamp01(rainStrength);
    float vis = elev * hood_vis * vox_vis * cloud_vis * sky_open * weather_att;

    vec3 rad = max0(base_rad);
    if (any(isnan(rad)) || any(isinf(rad))) {
        rad = vec3(0.0);
    }

    lens_flare.src_dir_vis[slot] = vec4(screen_uv, view_dir.z, vis);
    lens_flare.src_rgb_ang[slot] = vec4(rad, off_axis);
}
#endif

void main() {
    uint lid = gl_LocalInvocationIndex;
    float exposure = camera_get_exposure();

    // 1. Stratified 16x16 grid scan of colortex5 -> find peak HDR point in each cell
    int gx = int(lid & 15u);
    int gy = int(lid >> 4u);
    vec2 cell_size = vec2(1.0 / 16.0);
    vec2 cell_min = vec2(float(gx), float(gy)) * cell_size;

    float best_ev = 0.0;
    vec2 best_uv = cell_min + 0.5 * cell_size;
    vec3 best_rgb = vec3(0.0);
    float sum_ev = 0.0;

    // 4x4 stratified taps per cell (4,096 total screen points across full frame)
    for (int sy = 0; sy < 4; ++sy) {
        for (int sx = 0; sx < 4; ++sx) {
            vec2 tap_uv = cell_min + (vec2(float(sx) + 0.5, float(sy) + 0.5) * 0.25) * cell_size;
            vec3 c = max0(textureLod(colortex5, tap_uv, 0.0).rgb);
            if (any(isnan(c)) || any(isinf(c))) {
                c = vec3(0.0);
            }
            float ev = dot(c, luminance_weights_rec2020) * exposure;
            sum_ev += ev;
            if (ev > best_ev) {
                best_ev = ev;
                best_uv = tap_uv;
                best_rgb = c;
            }
        }
    }

    // Require compact distinct HDR light peak (torches, lanterns, water glints;
    // rejects broad sunlit clouds and flat bright sky!)
    float mean_ev = sum_ev * (1.0 / 16.0);
    float valid = (best_ev > 3.2 && best_ev > mean_ev * 1.45) ? 1.0 : 0.0;
    // Soft-cap radiance to keep ghost energy balanced across torches vs sun
    if (best_ev > 24.0) {
        float capped_ev = 24.0 + 6.0 * log2(best_ev / 24.0);
        best_rgb *= capped_ev / max(best_ev, 1e-4);
        best_ev = capped_ev;
    }

    s_cand_uv_luma[lid] = vec4(best_uv, best_ev, valid);
    s_cand_rgb[lid] = best_rgb;

    // Thread 0 publishes Sun (slot 0) and Moon (slot 1) in parallel with barrier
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
        publish_celestial_source(0, normalize(sun_dir), normalize(view_sun_dir), sun_col * sun_flux, cloud_vis);

        vec3 moon_col = vec3(0.74, 0.86, 1.15);
        float moon_flux = 1.65 / max(exposure, 0.08);
        publish_celestial_source(1, normalize(moon_dir), normalize(view_moon_dir), moon_col * moon_flux, cloud_vis);
#else
        lens_flare.src_dir_vis[0] = vec4(0.5, 0.5, 1.0, 0.0);
        lens_flare.src_rgb_ang[0] = vec4(0.0);
        lens_flare.src_dir_vis[1] = vec4(0.5, 0.5, 1.0, 0.0);
        lens_flare.src_rgb_ang[1] = vec4(0.0);
#endif
    }

    memoryBarrierShared();
    barrier();

    // Suppress screen candidates sitting directly on the analytic Sun/Moon disc
    vec2 sun_uv = lens_flare.src_dir_vis[0].xy;
    float sun_on = lens_flare.src_dir_vis[0].w;
    vec2 moon_uv = lens_flare.src_dir_vis[1].xy;
    float moon_on = lens_flare.src_dir_vis[1].w;
    if ((sun_on > 0.05 && distance(s_cand_uv_luma[lid].xy, sun_uv) < 0.14) ||
        (moon_on > 0.05 && distance(s_cand_uv_luma[lid].xy, moon_uv) < 0.12)) {
        s_cand_uv_luma[lid].w = 0.0;
    }
    memoryBarrierShared();
    barrier();

    // 3. Parallel 256-thread LDS tree argmax to pick Top-6 distinct on-screen lights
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
            if (best_score > 3.2) {
                vec4 chosen = s_cand_uv_luma[best_i];
                vec3 chosen_rgb = s_cand_rgb[best_i];

                vec2 ndc = chosen.xy * 2.0 - 1.0;
                vec3 vdir = normalize(vec3(
                    ndc.x / max(gbufferProjection[0][0], 0.1),
                    ndc.y / max(gbufferProjection[1][1], 0.1),
                    -1.0
                ));
                float off_axis = acos(clamp(-vdir.z, 0.0, 1.0));
                float vis = smoothstep(3.2, 7.5, chosen.z);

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

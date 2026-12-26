/*
--------------------------------------------------------------------------------

  Photon Shader by SixthSurge

  program/d2_clouds_upscaling:
  Temporal upscaling for clouds
  Create combined depth buffer for LoD terrain

--------------------------------------------------------------------------------
*/

#include "/include/global.glsl"

layout(location = 0) out vec4 clouds_history;
layout(location = 1) out vec3 clouds_data;

/* RENDERTARGETS: 11,12 */

#ifdef LOD_MOD_ACTIVE
layout(location = 2) out vec2 depth_and_history;

/* RENDERTARGETS: 11,12,15 */
#endif

in vec2 uv;

// ------------
//   Uniforms
// ------------

uniform sampler2D noisetex;

uniform sampler2D colortex4; // sky map and cloud clock
uniform sampler2D colortex14; // previous frame depth
uniform sampler2D colortex9; // low-res clouds
uniform sampler2D colortex10; // low-res clouds apparent distance
uniform sampler2D colortex11; // clouds history
uniform sampler2D colortex12; // clouds data

uniform sampler2D depthtex1;

uniform mat4 gbufferModelView;
uniform mat4 gbufferModelViewInverse;
uniform mat4 gbufferProjection;
uniform mat4 gbufferProjectionInverse;

uniform mat4 gbufferPreviousModelView;
uniform mat4 gbufferPreviousProjection;

uniform vec3 cameraPosition;
uniform vec3 previousCameraPosition;

uniform float near;
uniform float far;
uniform float eyeAltitude;

uniform int moonPhase;
uniform int frameCounter;
uniform float frameTime;

uniform vec3 light_dir;

uniform vec2 view_res;
uniform vec2 view_pixel_size;
uniform vec2 taa_offset;
uniform vec2 clouds_offset;

uniform bool daylight_cycle_enabled;
uniform bool world_age_changed;

// ------------
//   Includes
// ------------

#define TEMPORAL_REPROJECTION

#include "/include/lighting/rt/rtgi_opaque_depth.glsl"
#include "/include/misc/lod_mod_support.glsl"
#include "/include/sky/clouds/base.glsl"
#include "/include/sky/projection.glsl"
#include "/include/utility/bicubic.glsl"
#include "/include/utility/checkerboard.glsl"
#include "/include/utility/dithering.glsl"
#include "/include/utility/encoding.glsl"
#include "/include/utility/fast_math.glsl"
#include "/include/utility/geometry.glsl"
#include "/include/utility/random.glsl"
#include "/include/utility/space_conversion.glsl"

float texture_min_4x4(sampler2D s, vec2 coord) {
    vec2 pixel_size = rcp(textureSize(s, 0).xy);

    vec4 samples_0 = textureGather(
        s,
        coord + vec2(1.0 * pixel_size.x, 1.0 * pixel_size.y)
    );
    vec4 samples_1 = textureGather(
        s,
        coord + vec2(-1.0 * pixel_size.x, 1.0 * pixel_size.y)
    );
    vec4 samples_2 = textureGather(
        s,
        coord + vec2(1.0 * pixel_size.x, -1.0 * pixel_size.y)
    );
    vec4 samples_3 = textureGather(
        s,
        coord + vec2(-1.0 * pixel_size.x, -1.0 * pixel_size.y)
    );

    return min(
        min(min_of(samples_0), min_of(samples_1)),
        min(min_of(samples_2), min_of(samples_3))
    );
}

// Each low-resolution ray is at this frame's checkerboard offset, not
// the tile centre. Interpolate its premultiplied colour and parallax on
// that same lattice. A clear ray contributes colour but no cloud depth.
vec4 sample_valid_clouds_smooth(
    vec2 p, ivec2 src_max_texel, out float distance_to_cloud, out float ambient
) {
    ivec2 base = ivec2(floor(p));
    vec2 f = fract(p);
    vec4 sum = vec4(0.0);
    float weight_sum = 0.0;
    float opacity_sum = 0.0;
    float inverse_distance = 0.0;
    ambient = 0.0;
    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            ivec2 tap = clamp(base + ivec2(x, y), ivec2(0), src_max_texel);
            vec2 data = texelFetch(colortex10, tap, 0).xy;
            if (data.y < 0.0) {
                continue; // Terrain-occluded tile
            }
            vec2 w = mix(1.0 - f, f, vec2(x, y));
            float weight = w.x * w.y;
            vec4 value = max0(texelFetch(colortex9, tap, 0));
            float opacity = weight * max0(1.0 - value.a) * float(abs(data.x) < 60000.0);
            inverse_distance += opacity / max(abs(data.x), near);
            opacity_sum += opacity;
            ambient += weight * data.y;
            sum += weight * value;
            weight_sum += weight;
        }
    }
    distance_to_cloud = inverse_distance > 0.0
        ? min(opacity_sum / inverse_distance, 60000.0) : 60000.0;
    if (weight_sum > 0.0) {
        ambient /= weight_sum;
        return sum / weight_sum;
    }
    return vec4(0.0, 0.0, 0.0, 1.0);
}

vec3 reproject_clouds(vec2 uv, float distance_to_cloud, bool volumetric_front) {
    const float planet_radius = 6371e3;
    const float clouds_cirrus_radius = planet_radius + CLOUDS_CIRRUS_ALTITUDE;
    const float clouds_cirrus_wind_angle = CLOUDS_CIRRUS_WIND_ANGLE * degree;
    const vec3 clouds_volumetric_velocity = vec3(clouds_wind.x, 0.0, clouds_wind.y);
    const vec3 clouds_cirrus_velocity = CLOUDS_CIRRUS_WIND_SPEED
        * vec3(cos(clouds_cirrus_wind_angle),
               0.0,
               sin(clouds_cirrus_wind_angle));

    vec3 view_pos = screen_to_view_space(vec3(uv, 1.0), false, false);
    vec3 scene_pos = view_to_scene_space(view_pos);
    vec3 world_dir = normalize(scene_pos - gbufferModelViewInverse[3].xyz);

    vec3 cloud_pos
        = world_dir * distance_to_cloud + gbufferModelViewInverse[3].xyz;

    vec3 air_cloud_pos
        = vec3(
              0.0,
              CLOUDS_SCALE * (eyeAltitude - SEA_LEVEL) + planet_radius,
              0.0
          )
        + CLOUDS_SCALE * cloud_pos;
    float r = length(air_cloud_pos);

    vec3 velocity = (volumetric_front || r < clouds_cirrus_radius)
        ? clouds_volumetric_velocity
        : clouds_cirrus_velocity;

    cloud_pos += velocity * frameTime * rcp(CLOUDS_SCALE)
        * float(daylight_cycle_enabled);

    return reproject_scene_space(cloud_pos, false, false);
}

// Compute 3x3 valid low-res neighborhood bounds (variance clip) and a
// transmittance-aware spatial blur in one pass to suppress motion/disocclusion grain.
void sample_cloud_neighborhood(
    ivec2 center,
    ivec2 max_texel,
    vec4 ref_sample,
    float grazing,
    float far_cloud,
    out vec4 box_min,
    out vec4 box_max,
    out vec4 spatial_smooth
) {
    vec4 m1 = vec4(0.0);
    vec4 m2 = vec4(0.0);
    vec4 vmin = vec4(1e6);
    vec4 vmax = vec4(-1e6);
    vec4 blur_sum = vec4(0.0);
    float blur_wsum = 0.0;
    float count = 0.0;
    float ref_luma = dot(ref_sample.rgb, vec3(0.2627, 0.6780, 0.0593));
    // Low-sun jitter creates sparse bright samples even at constant opacity.
    // A symmetric relative difference keeps bright and dark taps reciprocal.
    // On distant clouds (>18 km) relax internal luma rejection while keeping crisp
    // transmittance silhouette edges so macro shading gradients stay silky smooth.
    float luma_scale = mix(mix(7.5, 1.5, grazing), 1.4, far_cloud);
    float soft_range = max(0.32 * grazing, 0.45 * far_cloud);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            ivec2 tap = clamp(center + ivec2(x, y), ivec2(0), max_texel);
            if (texelFetch(colortex10, tap, 0).y < 0.0) {
                continue;
            }
            vec4 v = max0(texelFetch(colortex9, tap, 0));
            m1 += v;
            m2 += v * v;
            vmin = min(vmin, v);
            vmax = max(vmax, v);
            count += 1.0;

            float w_s = (x == 0 && y == 0)
                ? 1.0
                : ((x == 0 || y == 0) ? 0.65 : 0.35);
            float da = v.a - ref_sample.a;
            float tap_luma = dot(v.rgb, vec3(0.2627, 0.6780, 0.0593));
            float dl = (tap_luma - ref_luma) / (0.12 + 0.5 * (tap_luma + ref_luma));
            float range_w = exp(-dl * dl * luma_scale);
            float w = w_s * exp(-da * da * 14.0) * mix(range_w, 1.0, soft_range);
            blur_sum += v * w;
            blur_wsum += w;
        }
    }
    if (count > 0.5) {
        vec4 mean = m1 / count;
        vec4 sigma = sqrt(max0(m2 / count - mean * mean));
        box_min = max(vmin, mean - 1.85 * sigma);
        box_max = min(vmax, mean + 1.85 * sigma);
    } else {
        box_min = vec4(0.0);
        box_max = vec4(1e6);
    }
    spatial_smooth = blur_wsum > 1e-4 ? (blur_sum / blur_wsum) : ref_sample;
}

void main() {
    ivec2 dst_texel = ivec2(gl_FragCoord.xy);
#ifdef LOD_MOD_ACTIVE
    depth_and_history = vec2(1.0, 0.0);
#ifdef TAA
    // Carry the previous resolved TAA guide through the combined-depth write.
    // This copy covers the full display, including outside the TAAU raster.
    depth_and_history.g = texelFetch(colortex15, dst_texel, 0).g;
    if (any(greaterThanEqual(uv, vec2(1.0)))) {
        clouds_history = vec4(0.0);
        clouds_data = vec3(0.0);
        return;
    }
#endif
#endif

    const int checkerboard_area
        = CLOUDS_TEMPORAL_UPSCALING * CLOUDS_TEMPORAL_UPSCALING;

    vec2 src_size = vec2(textureSize(colortex9, 0));
    ivec2 src_max_texel = max(
        ivec2(src_size * taau_render_scale - 1.0),
        ivec2(0)
    );
    ivec2 src_texel = clamp(
        dst_texel / CLOUDS_TEMPORAL_UPSCALING,
        ivec2(0),
        src_max_texel
    );

    ivec2 offset = clouds_checkerboard_offsets[frameCounter % checkerboard_area];
    vec2 sample_pos = vec2(dst_texel - offset) / float(CLOUDS_TEMPORAL_UPSCALING);
    float apparent_distance, ambient_scattering;
    vec4 current = sample_valid_clouds_smooth(
        sample_pos, src_max_texel, apparent_distance, ambient_scattering
    );
    vec2 current_data = texelFetch(colortex10, src_texel, 0).xy;
    bool fresh = (dst_texel % CLOUDS_TEMPORAL_UPSCALING) == offset && current_data.y >= 0.0;
    RtgiOpaqueDepth surface = rtgi_opaque_depth(dst_texel);
    bool is_hand = surface.kind == rtgi_hand;
    bool is_sky = surface.kind == rtgi_sky;
    ivec2 full_size = textureSize(depthtex1, 0);
    vec2 jitter = rtgi_raster_jitter(taa_offset, full_size);
    vec3 view_pos = rtgi_opaque_view_pos(surface, gl_FragCoord.xy, full_size, jitter);

    // -----------------------------------------
    //   combined depth buffer for LoD terrain
    // -----------------------------------------

#ifdef LOD_MOD_ACTIVE
    if (is_sky) {
        depth_and_history.r = 1.0;
    } else if (is_hand) {
        // Preserve the hand marker for combined-depth consumers.
        depth_and_history.r = 0.0;
    } else {
        vec4 clip = combined_projection_matrix * vec4(view_pos, 1.0);
        depth_and_history.r = clip.z / clip.w * 0.5 + 0.5;
    }
#endif

    // --------------------
    //   clouds upscaling
    // --------------------

#if !defined WORLD_OVERWORLD
    return;
#endif

#if defined TAAU
    // Fixes issue at the top and left side of the screen with TAAU
    vec2 uv_clamped = clamp(uv, 0.0, 0.95);
#else
#define uv_clamped uv
#endif

    float closest_distance = min(
        apparent_distance,
        texture_min_4x4(colortex12, uv_clamped * taau_render_scale)
    );

    // Early exit if clouds covered by terrain
    if (!is_sky) {
        float view_distance_squared = length_squared(view_pos);
        // A terrain-occluded tile never gets a fresh checkerboard ray.
        // Old cloud depth cannot keep it alive once the whole footprint is clear.
        bool empty_tile = current_data.y < 0.0 && apparent_distance >= 60000.0;
        if (empty_tile || view_distance_squared < sqr(closest_distance) || is_hand) {
            clouds_history = current;
            clouds_data.x = 60000.0; // apparent distance (FP16-finite sentinel)
            clouds_data.y = 0.0; // pixel age
            clouds_data.z = 0.0; // ambient scattering
            return;
        }
    }

    // A stationary view has an exact one-to-one history. Even a very
    // small reprojection error would repeatedly diffuse the cloud edges.
    // Reproject with this pixel's own smoothly interpolated apparent_distance
    // (NOT the 4x4 dilated closest_distance used for terrain occlusion) so
    // foreground parallax never leaks across cloud silhouettes and wobbles
    // edges/thin clouds during camera motion.
    bool still = !world_age_changed && sky_is_stationary(colortex4);
    float reproject_dist = apparent_distance < 60000.0
        ? max(apparent_distance, near)
        : 60000.0;
    vec2 previous_uv = still ? uv : reproject_clouds(
        uv, reproject_dist, current_data.x < 0.0
    ).xy;

#ifdef TAAU
    vec2 previous_uv_clamped = clamp(
        previous_uv,
        vec2(0.0),
        1.0 - 2.0 * view_pixel_size / taau_render_scale
    );
#else
#define previous_uv_clamped previous_uv
#endif

    vec4 history = still ? texelFetch(colortex11, dst_texel, 0) : max0(catmull_rom_filter_fast(
        colortex11,
        previous_uv_clamped * taau_render_scale,
        0.5
    ));
    vec3 history_data = still ? texelFetch(colortex12, dst_texel, 0).xyz
        : textureLod(colortex12, previous_uv_clamped * taau_render_scale, 0.0).xyz;

    // Depth at the previous position (d3_ao fills the full colortex14 target
    // over full_active under TAAU, so sample with unscaled previous_uv).
    ivec2 ao_size = textureSize(colortex14, 0);
    vec2 ao_uv = clamp(previous_uv, vec2(0.0), vec2(ao_size - 1) / vec2(ao_size));
    float history_depth = 1.0 - max_of(textureGather(colortex14, ao_uv, 0));

    // Get distance to terrain in the previous frame
    float distance_to_terrain_squared = length_squared(screen_to_view_space(
        combined_projection_matrix_inverse,
        vec3(previous_uv, history_depth),
        true
    ));

    // Work out whether the history should be invalidated
    bool disocclusion = clamp01(previous_uv) != previous_uv;
    disocclusion = disocclusion
        || (history_depth < 1.0
            && distance_to_terrain_squared < sqr(closest_distance));
    disocclusion = disocclusion || history_depth == 0.0; // Signals hand
    disocclusion = disocclusion || any(isnan(history)) || any(isinf(history))
        || any(isnan(history_data)) || any(isinf(history_data));
    disocclusion = disocclusion || world_age_changed;

    // Replace history on disocclusion using transmittance-aware 3x3 smoothing
    // so fast camera turns and newly revealed sky edges never flash 1-spp grain.
    // Distant volumetric clouds (>18 km) also get gentle transmittance-preserving
    // interior smoothing so macro gradients stay soft without blurring foreground clouds.
    vec4 box_min, box_max, spatial_smooth;
    float grazing = 1.0 - smoothstep(0.10, 0.25, abs(light_dir.y));
    float far_cloud = smoothstep(18000.0, 38000.0, apparent_distance * CLOUDS_SCALE)
        * float(apparent_distance < 59000.0) * float(current_data.x < 0.0);
    bool need_neighborhood = disocclusion || !still || (fresh && (grazing > 0.0 || far_cloud > 0.01))
        || (fresh && max0(history_data.y) < float(checkerboard_area * 3));
    vec4 raw_fresh = fresh ? max0(texelFetch(colortex9, src_texel, 0)) : current;
    if (need_neighborhood) {
        sample_cloud_neighborhood(
            src_texel, src_max_texel, current, grazing, far_cloud, box_min, box_max, spatial_smooth
        );
    } else {
        spatial_smooth = raw_fresh;
    }

    if (disocclusion) {
        history = spatial_smooth;
        history_data = vec3(apparent_distance, 0.0, ambient_scattering);
    }

    // Bilinear sampling of distance can interpolate the no-hit sentinel
    // into a near cloud. Keep filtering age and ambient, but take the
    // distance of an actual ray when the footprint crosses a silhouette.
    float apparent_distance_history = history_data.x;
    if (!disocclusion && history.a < 1.0 && apparent_distance_history > 2.0 * closest_distance) {
        ivec2 pixel = clamp(ivec2(previous_uv_clamped * view_res * taau_render_scale),
                            ivec2(0), textureSize(colortex12, 0) - 1);
        apparent_distance_history = texelFetch(colortex12, pixel, 0).x;
    }

    // Checkerboard upscaling
    // Age up to the normal limit counts frames. Above it, count only
    // rays actually traced for this pixel. 34 samples cover a Fibonacci
    // interval of the golden-ratio sequence used in deferred1.
    const float still_samples = 34.0;
    float pixel_age = max0(history_data.y);
    bool accumulating = still && pixel_age >= CLOUDS_ACCUMULATION_LIMIT;
    float samples = pixel_age - CLOUDS_ACCUMULATION_LIMIT;
    if (accumulating && (!fresh || samples >= still_samples)) {
        clouds_history = history;
        clouds_data = history_data;
        return;
    }

    // Unbiased running-average weight based on actual fresh rays per pixel
    // instead of locking in noisy frame-1..4 rays at high history weight.
    float moving_age = min(pixel_age, float(CLOUDS_ACCUMULATION_LIMIT));
    float approx_samples = max(moving_age / float(checkerboard_area), 1.0);
    float history_weight = disocclusion ? 0.0 : (1.0 - rcp(approx_samples + 1.0));
    if (accumulating) {
        float base_samples
            = max(float(CLOUDS_ACCUMULATION_LIMIT) / float(checkerboard_area), 2.0);
        history_weight = 1.0 - rcp(base_samples + samples + 1.0);
    }

    // Gentle edge-preserving prefilter on disocclusion/refill and distant clouds (>18 km)
    float early_blur = disocclusion
        ? 0.45
        : (0.25 * (1.0 - smoothstep(
               0.0,
               float(checkerboard_area * 2),
               moving_age
           )));
    float dist_blur = 0.50 * far_cloud;
    if (fresh && grazing > 0.0) {
        raw_fresh.rgb = mix(raw_fresh.rgb, clamp(raw_fresh.rgb, box_min.rgb, box_max.rgb), 0.5 * grazing);
    }
    vec4 fresh_sample = mix(raw_fresh, spatial_smooth, max(early_blur, dist_blur));
    if (!disocclusion && !still) {
        vec2 motion = (previous_uv - uv) * view_res * taau_render_scale;
        float pixel_shift = length(motion);
        float clamp_strength = smoothstep(0.15, 2.5, pixel_shift);
        vec4 clamped_history = clamp(history, box_min, box_max);
        history = mix(history, clamped_history, clamp_strength);

        float turn_blur = 0.15 * smoothstep(2.0, 12.0, pixel_shift);
        fresh_sample = mix(raw_fresh, spatial_smooth, max(max(early_blur, turn_blur), dist_blur));

        if (fresh) {
            float move_decay = mix(0.90, 0.72, smoothstep(1.0, 10.0, pixel_shift));
            history_weight = min(history_weight, move_decay);
        } else {
            float whip_blend = 0.22 * smoothstep(6.0, 20.0, pixel_shift);
            history_weight = 1.0 - whip_blend;
        }
    } else if (!fresh && !disocclusion) {
        history_weight = 1.0;
    }

    clouds_history = max0(mix(fresh_sample, history, history_weight));
    clouds_history.a = min(clouds_history.a, 1.0);
    // Weight distance by intercepted light, as in the volume march. An
    // empty ray must fade the colour without pulling a cloud behind terrain.
    float w_now = (1.0 - history_weight) * max0(1.0 - current.a)
        * float(apparent_distance < 60000.0);
    float w_old = history_weight * max0(1.0 - history.a)
        * float(apparent_distance_history < 60000.0);
    clouds_data.x = w_now + w_old > 0.0
        ? (w_now * apparent_distance + w_old * apparent_distance_history) / (w_now + w_old)
        : 60000.0;
    clouds_data.y = accumulating ? pixel_age + 1.0 : min(moving_age + 1.0, CLOUDS_ACCUMULATION_LIMIT);
    clouds_data.z = mix(ambient_scattering, history_data.z, history_weight);
}

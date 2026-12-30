#if !defined INCLUDE_LIGHTING_CLOUD_SHADOWS
#define INCLUDE_LIGHTING_CLOUD_SHADOWS

#ifndef RTGI_CLOUD_SHADOWS
#include "/include/sky/clouds/constants.glsl"
#include "/include/utility/bicubic.glsl"
#endif

#include "/include/lighting/cloud_shadow_projection.glsl"

vec2 shadow_view_to_cloud_shadow_space(vec3 shadow_view_pos) {
    return project_cloud_shadow_offset(shadow_view_pos.xy / cloud_shadow_extent);
}

vec2 project_cloud_shadow_map(vec3 scene_pos) {
    return shadow_view_to_cloud_shadow_space(
        transform(shadowModelView, scene_pos)
    );
}

#if defined PROGRAM_PREPARE1
vec3 unproject_cloud_shadow_map(vec2 cloud_shadow_pos) {
    vec2 offset = unproject_cloud_shadow_offset(cloud_shadow_pos);
    vec3 shadow_view_pos = vec3(offset * cloud_shadow_extent, 1.0);

    return transform(shadowModelViewInverse, shadow_view_pos);
}
#endif

float cloud_visibility(vec2 shadow, vec3 scene_pos) {
    float blocked = 1.0 - shadow.x;
    float altitude = (scene_pos.y + eyeAltitude - SEA_LEVEL) * CLOUDS_SCALE;
    float height = cloud_intercept_height(shadow);
    float half_depth = 0.4 * CLOUDS_VOLUMETRIC_ALTITUDE * CLOUDS_VOLUMETRIC_THICKNESS;
    float above = smoothstep(height - half_depth, height + half_depth, altitude);
    float fade = smoothstep(0.001, 0.015, light_dir.y) * (1.0 - above);
    return 1.0 - blocked * fade * CLOUD_SHADOWS_INTENSITY;
}

#ifndef RTGI_CLOUD_SHADOWS
float get_cloud_shadows(sampler2D cloud_shadow_map, vec3 scene_pos) {
#ifndef CLOUD_SHADOWS
    return 1.0;
#else
    vec2 uv = project_cloud_shadow_map(scene_pos);
    return cloud_visibility(bicubic_filter(cloud_shadow_map, uv).xy, scene_pos);
#endif
}
#endif

// A single hardware bilinear fetch for indirect bounces and fog steps.
float get_cloud_shadows_fast(sampler2D cloud_shadow_map, vec3 scene_pos) {
#ifndef CLOUD_SHADOWS
    return 1.0;
#else
    vec2 uv = project_cloud_shadow_map(scene_pos);
    return cloud_visibility(textureLod(cloud_shadow_map, uv, 0.0).xy, scene_pos);
#endif
}

#if defined PROGRAM_PREPARE1 && defined CLOUD_SHADOWS
#include "/include/sky/clouds/density.glsl"
#include "/include/sky/clouds/upper_density.glsl"

// Integrate extinction towards the light. Each new segment lies sunward
// of the last one and attenuates its contribution to the height moment.
void cloud_shadow_step(inout vec2 shadow, float optical_depth, float altitude) {
    float transmission = exp(-optical_depth);
    shadow.x *= transmission;
    shadow.y = mix(altitude / cloud_height_range, shadow.y, transmission);
}

vec2 render_cloud_shadow_map(vec2 uv) {
    vec2 shadow = vec2(1.0, 0.0);
    if (light_dir.y <= 0.001 || length_squared(uv * 2.0 - 1.0) >= 1.0) {
        return shadow;
    }

    vec3 origin = unproject_cloud_shadow_map(uv);
    origin.y += eyeAltitude - SEA_LEVEL;
    origin *= CLOUDS_SCALE;
    origin.y += planet_radius;

#ifdef CLOUDS_VOLUMETRIC
    if (clouds_params.low_shape.y > 0.001
        || clouds_params.convection.z > 0.001
        || clouds_params.convection.y > 0.02) {
        float bottom = troposphere_bottom();
        float depth = troposphere_scatter_depth();
        float extinction = troposphere_extinction();
        float first = intersect_sphere(origin, light_dir, bottom).y;
        float last = intersect_sphere(origin, light_dir, bottom + depth).y;
        float oblique = clamp(0.30 / max(light_dir.y, 0.08), 1.0, 1.8);
        int steps = int(round(14.0 * oblique));
        vec3 local_origin = origin - vec3(0.0, bottom, 0.0);
        float ds = (last - first) / float(steps);
        // Hoist 52 km mesoscale zone & 124 km sparse Cb cell cache once per shadow ray (100% exact)
        vec3 mid_pos = local_origin + light_dir * (0.5 * (first + last));
        f16vec3 zone_hft = f16vec3(sample_cloud_zone_hft(mid_pos));
        vec4 cb_cache = cloud_cb_cache_nearby(mid_pos, 0.5 * max(last - first, 0.0) + 500.0);
        float inv_height_range = rcp(cloud_height_range);
        float base_alt = bottom - planet_radius;
        for (int i = 0; i < steps && shadow.x > 0.005; ++i) {
            vec3 local_pos = local_origin + light_dir * (first + ds * (float(i) + 0.5));
            if (cloud_column_is_empty_cb(local_pos, cb_cache)) continue;
            float density = sample_cloud_macro_density_cached(local_pos, 3000.0, vec3(zone_hft), cb_cache);
            if (density > eps) {
                float height = troposphere_height(local_pos);
                float transmission = exp(-density * extinction * ds);
                shadow.x *= transmission;
                shadow.y = mix((base_alt + height) * inv_height_range, shadow.y, transmission);
            }
        }
    }
#endif

#ifdef CLOUDS_CIRRUS
    vec2 cam_xz = camera_world_xz() * CLOUDS_SCALE;
    vec2 mid_amt = upper_clouds_mid_amounts();
    if (upper_clouds_mid_active(mid_amt)) {
        float tm = intersect_sphere(origin, light_dir, clouds_altocumulus_radius).y;
        if (tm > 0.0) {
            vec3 pos_m = origin + light_dir * tm;
            float mu_m = dot(pos_m, light_dir) * inversesqrt(dot(pos_m, pos_m));
            float slant_m = min(rcp(max(mu_m, 0.0) + 0.11), 6.5);
            float dummy_as;
            float tau_m = upper_mid_tau_vert(pos_m.xz + cam_xz, mid_amt, dummy_as) * slant_m;
            float mid_trans = exp(-tau_m);
            shadow.y += (clouds_altocumulus_altitude / cloud_height_range)
                * shadow.x * (1.0 - mid_trans);
            shadow.x *= mid_trans;
        }
    }
    vec4 high_amt = upper_clouds_high_amounts();
    if (upper_clouds_high_active(high_amt)) {
        float th = intersect_sphere(origin, light_dir, clouds_cirrus_radius).y;
        if (th > 0.0) {
            vec3 pos_h = origin + light_dir * th;
            float mu_h = dot(pos_h, light_dir) * inversesqrt(dot(pos_h, pos_h));
            float slant_h = min(rcp(max(mu_h, 0.0) + 0.09), 7.5);
            float dummy_v;
            float tau_h = upper_high_tau_vert(pos_h.xz + cam_xz, high_amt, dummy_v) * slant_h;
            float ci_trans = exp(-tau_h);
            // Attribute only the remaining unblocked light to cirrus altitude so thin
            // high ice never pulls a thick low cloud's intercept height up into km-high
            // false self-shadowing.
            shadow.y += (CLOUDS_CIRRUS_ALTITUDE / cloud_height_range)
                * shadow.x * (1.0 - ci_trans);
            shadow.x *= ci_trans;
        }
    }
#endif
    return shadow;
}
#endif
#endif // INCLUDE_LIGHTING_CLOUD_SHADOWS

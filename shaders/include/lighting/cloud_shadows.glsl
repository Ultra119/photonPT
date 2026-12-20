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
#include "/include/sky/clouds/cirrus.glsl"
#include "/include/sky/clouds/troposphere.glsl"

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
    if (clouds_params.low_shape.y > eps) {
        float bottom = troposphere_bottom();
        float depth = troposphere_max_depth();
        float first = intersect_sphere(origin, light_dir, bottom).y;
        float last = intersect_sphere(origin, light_dir, bottom + depth).y;
        float bend = clouds_params.geometry.z / max(depth, 1.0);
        float oblique = clamp(0.32 / max(light_dir.y, 0.05), 1.0, 2.8);
        int steps = int(round((14.0 + 18.0 * bend) * oblique));
        vec3 local_origin = origin - vec3(0.0, bottom, 0.0);
        float start = first;
        for (int i = 0; i < steps && shadow.x > 0.005; ++i) {
            float u = float(i + 1) / float(steps);
            float end = mix(first, last, u * (1.0 + bend * (u - 1.0)));
            vec3 local_pos = local_origin + light_dir * (0.5 * (start + end));
            float height = troposphere_height(local_pos);
            vec2 shear, col;
            if (!troposphere_is_empty(local_pos, height, shear, col)) {
                // The empty-space test already sampled this exact column.
                float density = clouds_troposphere_density_fast(
                    local_pos, height, shear, col, troposphere_base_sample(local_pos.xz)
                );
                if (density > eps) {
                    float tau_step = density * clouds_params.optics.x * (end - start);
                    cloud_shadow_step(shadow, tau_step, (bottom - planet_radius) + height);
                }
            }
            start = end;
        }
    }
#endif

#ifdef CLOUDS_CIRRUS
    if (clouds_params.high_and_rays.x > eps || clouds_params.high_and_rays.y > eps) {
        float t = intersect_sphere(origin, light_dir, clouds_cirrus_radius).y;
        vec3 pos = origin + light_dir * t;
        float density = clouds_cirrus_density(pos.xz, 0.5);
        float tau_step = 0.5 * clouds_cirrus_extinction_coeff * CLOUDS_CIRRUS_THICKNESS
            * density / (light_dir.y + eps);
        float ci_trans = exp(-tau_step);
        // Attribute only the remaining unblocked light to cirrus altitude so thin
        // high ice never pulls a thick low cloud's intercept height up into km-high
        // false self-shadowing.
        shadow.y += (CLOUDS_CIRRUS_ALTITUDE / cloud_height_range)
            * shadow.x * (1.0 - ci_trans);
        shadow.x *= ci_trans;
    }
#endif
    return shadow;
}
#endif
#endif // INCLUDE_LIGHTING_CLOUD_SHADOWS

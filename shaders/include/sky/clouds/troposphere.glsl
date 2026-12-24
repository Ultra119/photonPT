#if !defined INCLUDE_SKY_CLOUDS_TROPOSPHERE
#define INCLUDE_SKY_CLOUDS_TROPOSPHERE

// Clean physically based volumetric cloud renderer adapted from the calibrated
// offline UCLA-LES + GPU Path Tracer pipeline. Zero legacy hacks or color overrides.

#include "/include/lighting/cloud_shadow_projection.glsl"
#include "/include/sky/clouds/common.glsl"
#include "/include/sky/clouds/density.glsl"
#include "/include/sky/clouds/parameters.glsl"

const float cloud_albedo = 0.9999;
const vec3 cloud_ground_albedo = vec3(0.19, 0.20, 0.17);
const float cloud_skin_step = 18.0;
const float cloud_deep_growth = 1.65;

// Exact hardware-independent 8-tap trilinear fetch from packed 128x128x56 image.*
// (Iris creates custom image.* samplers with GL_NEAREST by default).
//   z in [0..27]  -> diffuse_field (x: beam, y: multi_sun, z: sky_prob, a: water)
//   z in [28..55] -> angular moments (xyz: solar_flux, w: sky_flux_z)
void sample_cloud_light_volume(vec3 uv, out vec4 field, out vec4 flux) {
#ifdef CLOUD_HAS_LIGHT_VOLUME
    vec3 p = vec3(fract(uv.xy) * 128.0 - 0.5, clamp(uv.z, 0.0, 1.0) * 28.0 - 0.5);
    ivec3 i0 = ivec3(floor(p));
    vec3 f = p - vec3(i0);
    ivec2 x01 = ivec2(i0.x & 127, (i0.x + 1) & 127);
    ivec2 y01 = ivec2(i0.y & 127, (i0.y + 1) & 127);
    ivec2 z01 = clamp(ivec2(i0.z, i0.z + 1), ivec2(0), ivec2(27));

    vec4 f000 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, z01.x), 0);
    vec4 f100 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, z01.x), 0);
    vec4 f010 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, z01.x), 0);
    vec4 f110 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, z01.x), 0);
    vec4 f001 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, z01.y), 0);
    vec4 f101 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, z01.y), 0);
    vec4 f011 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, z01.y), 0);
    vec4 f111 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, z01.y), 0);
    field = mix(
        mix(mix(f000, f100, f.x), mix(f010, f110, f.x), f.y),
        mix(mix(f001, f101, f.x), mix(f011, f111, f.x), f.y),
        f.z
    );

    ivec2 mz01 = z01 + 28;
    vec4 m000 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, mz01.x), 0);
    vec4 m100 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, mz01.x), 0);
    vec4 m010 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, mz01.x), 0);
    vec4 m110 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, mz01.x), 0);
    vec4 m001 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.x, mz01.y), 0);
    vec4 m101 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.x, mz01.y), 0);
    vec4 m011 = texelFetch(cloud_light_a_sampler, ivec3(x01.x, y01.y, mz01.y), 0);
    vec4 m111 = texelFetch(cloud_light_a_sampler, ivec3(x01.y, y01.y, mz01.y), 0);
    flux = mix(
        mix(mix(m000, m100, f.x), mix(m010, m110, f.x), f.y),
        mix(mix(m001, m101, f.x), mix(m011, m111, f.x), f.y),
        f.z
    );
#else
    field = vec4(0.5, 0.0, 0.5, 1.0);
    flux = vec4(0.0);
#endif
}

float sample_cloud_occupancy(vec3 pos) {
#ifdef CLOUD_HAS_LIGHT_VOLUME
    float depth = troposphere_max_depth();
    float h = troposphere_height(pos);
    if (h <= 0.0 || h >= depth) return 0.0;
    vec3 uv = troposphere_water_coord(pos, h);
    ivec3 c = ivec3(
        ivec2(floor(fract(uv.xy) * 128.0)) & 127,
        clamp(int(floor(uv.z * 28.0)), 0, 27)
    );
    return texelFetch(cloud_light_a_sampler, c, 0).a;
#else
    return sample_cloud_density(pos, 0.0);
#endif
}

float cloud_sun_depth(vec3 pos, vec3 dir, float jitter) {
    const int count = clamp(CLOUDS_VOLUMETRIC_LIGHTING_STEPS + 5, 6, 14);
    const float growth = 1.62;
    const float init_k = (growth - 1.0) / (pow(growth, float(count)) - 1.0);
    float depth_max = troposphere_max_depth();
    float extinction = troposphere_extinction();
    float height = troposphere_height(pos);
    float vertical = dir.y >= 0.0 ? depth_max - height : height;
    float distance_limit = min(vertical / max(abs(dir.y), 0.01), 5200.0);
    float ds = distance_limit * init_k;
    float t = 0.0;
    float depth = 0.0;
    float j_w = 1.0;
    float max_depth = 9.0 / max(extinction, 1e-4);

    for (int i = 0; i < count && depth < max_depth; ++i) {
        vec3 p = pos + dir * (t + ds * mix(0.5, jitter, j_w));
        depth += ds * sample_cloud_density(p, 0.0);
        t += ds;
        ds *= growth;
        j_w *= 0.64;
    }
    return depth * extinction;
}

vec3 cloud_ground_radiance(vec2 xz, vec3 light, vec3 irradiance) {
    float visibility = 0.65;
#if defined CLOUD_SHADOWS && !defined PROGRAM_PREPARE1
    if (light.y > 0.025) {
        vec3 ground = vec3(xz.x, 0.0, xz.y) / CLOUDS_SCALE;
        vec3 scene = gbufferModelViewInverse[3].xyz + ground;
        vec2 offset = transform(shadowModelView, scene).xy / cloud_shadow_extent;
        // Integrate reflected terrain light over a multi-km hemisphere and fade
        // smoothly before the circular boundary of colortex8 to avoid horizon rings.
        const float spread = 0.09;
        float sum = 0.0;
        float wsum = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec2 uv = project_cloud_shadow_offset(offset + vec2(dx, dy) * spread);
                float r2 = length_squared(uv * 2.0 - 1.0);
                if (r2 < 0.85) {
                    float w = 1.0 - smoothstep(0.55, 0.85, r2);
                    sum += textureLod(colortex8, uv, 0.0).x * w;
                    wsum += w;
                }
            }
        }
        float local_vis = wsum > 1e-4 ? (sum / wsum) : 0.65;
        visibility = mix(0.65, local_vis, clamp01(wsum * 0.25));
    }
#endif
    vec3 direct_ground = irradiance * max0(light.y) * visibility;
    vec3 sky_ground = 0.5 * sky_color;
    return (cloud_ground_albedo / pi) * (sky_ground + direct_ground);
}

vec3 cloud_source_weights(
    vec3 pos,
    vec3 light,
    float phase,
    vec3 dir,
    float jitter
) {
    float sun_tau = cloud_sun_depth(pos, light, jitter);
    vec3 uv = troposphere_water_coord(pos, troposphere_height(pos));
    vec4 field, flux;
    sample_cloud_light_volume(uv, field, flux);
    vec2 angular = vec2(dot(dir.xzy, flux.xyz), dir.y * flux.w);
    vec2 incident = (field.yz + angular) / max(field.a, 1e-6);
    float direct = phase * exp(-sun_tau);
    float multi = max0(incident.x) * isotropic_phase;
    float sky = clamp01(incident.y);
    return vec3(direct + multi, sky, 1.0 - sky);
}

struct CloudIntegral {
    float transmission;
    float moment;
    vec3 weights;
};

void integrate_cloud_step(
    inout CloudIntegral integral,
    float density,
    float extinction,
    float t,
    float ds,
    vec3 weights
) {
    float sigma_t = extinction * density;
    float step_t = exp(-sigma_t * ds);
    vec3 source = weights * (cloud_albedo * sigma_t);
    vec3 scattering = (source - source * step_t) / max(sigma_t, 1e-6);
    integral.weights += integral.transmission * scattering;
    integral.moment += integral.transmission * (1.0 - step_t) * t;
    integral.transmission *= step_t;
}

CloudsResult draw_troposphere_clouds(
    vec3 eye,
    vec3 dir,
    vec3 clear_sky,
    float distance_to_terrain,
    float dither,
    vec2 light_dither
) {
    vec2 interval = troposphere_view_interval(eye, dir);
    float span = min(interval.y - interval.x, CLOUDS_VOLUMETRIC_DISTANCE);
    if (distance_to_terrain >= 0.0) {
        span = min(span, distance_to_terrain - interval.x);
    }
    if (span <= 0.0) return clouds_not_hit;

    float base_r = troposphere_bottom();
    float extinction = troposphere_extinction();
    vec3 origin = eye - vec3(0.0, base_r, 0.0) + dir * interval.x;

    bool moonlit = sun_dir.y < -0.04;
    vec3 light = moonlit ? moon_dir : sun_dir;
    vec3 active_light_color = moonlit ? moon_color : sun_color;
    float phase = mie_hg_draine_phase(dot(dir, light), mie_hg_draine_params(12.0), 14.0);
    CloudIntegral integral = CloudIntegral(1.0, 0.0, vec3(0.0));

    float steps = mix(
        float(CLOUDS_VOLUMETRIC_PRIMARY_STEPS_H) * (72.0 / 28.0),
        float(CLOUDS_VOLUMETRIC_PRIMARY_STEPS_Z) * (32.0 / 14.0),
        abs(dir.y)
    );
    float scale = clamp(300.0 + 0.16 * interval.x, 300.0, 6000.0);
    float growth = exp2(log2(1.0 + span / scale) / steps) - 1.0;
    float t = 0.0;
    int empty = 0;
    bool fine = false;
    float skin = cloud_skin_step;
    int budget = int(ceil(steps)) * 3;

    for (int i = 0; i < budget && t < span && integral.transmission > 0.02; ++i) {
        float coarse = (scale + t) * growth;
        if (!fine) {
            // Conservative 50 m occupancy skip: check midpoint + end of interval
            // against nearest 50 m voxel (since image.* uses GL_NEAREST in Iris).
            float step_c = min(min(coarse, 52.0 + 0.008 * (interval.x + t)), span - t);
            if (sample_cloud_occupancy(origin + dir * (t + 0.5 * step_c)) <= 0.0
                && sample_cloud_occupancy(origin + dir * (t + step_c)) <= 0.0) {
                t += step_c;
                continue;
            }
            fine = true;
            empty = 0;
            skin = cloud_skin_step;
        }
        float ds = min(min(coarse, skin + 0.004 * (interval.x + t)), span - t);
        float sample_t = t + dither * ds;
        vec3 pos = origin + dir * sample_t;
        float density = cloud_view_density(pos, sample_t);
        t += ds;
        if (density <= 0.0) {
            if (++empty >= 2) fine = false;
            continue;
        }
        empty = 0;
        float jitter = fract(light_dither.x + float(i) * 0.75487766);
        vec3 weights = cloud_source_weights(pos, light, phase, dir, jitter);
        integrate_cloud_step(integral, density, extinction, sample_t, ds, weights);
        if (integral.transmission <= 0.25) skin *= cloud_deep_growth;
    }

    if (integral.transmission >= 1.0) return clouds_not_hit;
    if (integral.transmission < 0.025) {
        float opacity = 1.0 - integral.transmission;
        integral.weights /= opacity;
        integral.moment /= opacity;
        integral.transmission = 0.0;
    }

    float apparent_distance = interval.x + integral.moment / (1.0 - integral.transmission);
    vec3 hit = eye + dir * apparent_distance;
    vec3 incident = sunlight_color * active_light_color;
    vec3 direct = incident * atmosphere_transmittance(hit, light);
    vec3 terrain_irrad = incident * atmosphere_transmittance(vec3(0.0, planet_radius, 0.0), light);
    vec3 ground = cloud_ground_radiance(hit.xz, light, terrain_irrad);

#ifdef CLOUD_HAS_SKY_RADIANCE
    vec3 sky_rad = cloud_sky_radiance;
#else
    vec3 sky_rad = sky_color * (1.40 / tau);
#endif

    vec3 scattering = integral.weights.x * direct
        + integral.weights.y * sky_rad + integral.weights.z * ground;
    vec3 radiance = clouds_aerial_perspective(
        scattering, integral.transmission, eye, hit, dir, clear_sky
    );
    float ambient_w = (integral.weights.y + integral.weights.z) * (1.0 - integral.transmission);
    return CloudsResult(vec4(radiance, ambient_w), integral.transmission, apparent_distance, true);
}

#endif // INCLUDE_SKY_CLOUDS_TROPOSPHERE

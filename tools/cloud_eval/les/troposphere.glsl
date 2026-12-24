// Radiance and angular moments are stored premultiplied by local water content.
uniform sampler3D diffuse_field, moments;
uniform sampler3D max_water;
const float cloud_albedo = 0.9999;

// Distances are in atmospheric metres. Optical depths include extinction.
const float cloud_skin_step = 18.0;
const float cloud_deep_growth = 1.65;

float cloud_sun_depth(vec3 pos, vec3 dir, float jitter) {
    const int count = 9;
    const float growth = 1.62;
    const float init_k = (growth - 1.0) / (76.682035 - 1.0); // 1.62^9
    float height = cloud_height(pos);
    float vertical = dir.y >= 0.0 ? thickness - height : height;
    float distance_limit = min(vertical / max(abs(dir.y), 0.01), 5200.0);
    float ds = distance_limit * init_k;
    float t = 0.0;
    float depth = 0.0;
    float j_w = 1.0;
    const float max_depth = 9.0 / extinction_per_density;

    for (int i = 0; i < count && depth < max_depth; ++i) {
        // Keep full blue-noise stratification on near steps and damp toward
        // midpoint integration on large far steps to suppress 1 spp speckles.
        vec3 p = pos + dir * (t + ds * mix(0.5, jitter, j_w));
        float detail = clamp(log2(ds / 110.0), 0.0, 1.0);
        depth += ds * sample_cloud_density(p, detail);
        t += ds;
        ds *= growth;
        j_w *= 0.64;
    }
    return depth * extinction_per_density;
}

// The ground is evaluated once at the opacity-weighted distance. It receives
// the same direct and sky irradiance terms as pt_eval_environment.
vec3 cloud_ground_radiance(vec2 xz, vec3 light, vec3 irradiance) {
    float visibility = 1.0;
#if defined CLOUD_SHADOWS && !defined PROGRAM_PREPARE1
    if (light.y > 0.025) {
        vec3 ground = vec3(xz.x, 0.0, xz.y) / CLOUDS_SCALE;
        vec3 scene = gbufferModelViewInverse[3].xyz + ground;
        vec2 uv = project_cloud_shadow_offset(
            transform(shadowModelView, scene).xy / cloud_shadow_extent
        );
        visibility = textureLod(colortex8, uv, 6.0).x;
    }
#endif
    vec3 sun = irradiance * max0(light.y) * visibility;
    vec3 sky = 0.5 * sky_color;
    return (ground_albedo / pi) * (sky + sun);
}

// Compute one source term per unit extinction. The three scalar channels
// control the light, sky and terrain radiances, respectively.
vec3 cloud_source_weights(
    vec3 pos,
    vec3 light,
    float phase,
    vec3 dir,
    float jitter
) {
    float sun_tau = cloud_sun_depth(pos, light, jitter);
    vec3 uv = water_coord(pos, cloud_height(pos));
    vec4 field = textureLod(diffuse_field, uv, 0.0);
    vec4 flux = textureLod(moments, uv, 0.0);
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

// Exact integral of a constant source over a homogeneous segment.
void integrate_cloud_step(
    inout CloudIntegral integral,
    float density,
    float t,
    float ds,
    vec3 weights
) {
    float sigma_t = extinction_per_density * density;
    float step_t = exp(-sigma_t * ds);
    vec3 source = weights * (cloud_albedo * sigma_t);
    vec3 scattering = (source - source * step_t) / max(sigma_t, 1e-6);
    integral.weights += integral.transmission * scattering;
    integral.moment += integral.transmission * (1.0 - step_t) * t;
    integral.transmission *= step_t;
}

float sample_cloud_max(vec3 pos, float lod) {
    float h = cloud_height(pos);
    if (h <= 0.0 || h >= thickness) return 0.0;
    return textureLod(max_water, water_coord(pos, h), lod).r;
}

vec4 render_cloud(
    vec3 eye,
    vec3 dir,
    vec3 clear_sky,
    float dither,
    float light_dither
) {
    vec2 interval = cloud_view_interval(eye, dir);
    float span = min(interval.y - interval.x, CLOUDS_VOLUMETRIC_DISTANCE);
    if (span <= 0.0) return vec4(0.0, 0.0, 0.0, 1.0);

    // Subtract the planet radius before adding short distances.
    vec3 origin = eye - vec3(0.0, base_radius, 0.0) + dir * interval.x;
    vec3 light = sun_dir;
    float phase = mie_hg_draine_phase(dot(dir, light), mie_hg_draine_params(12.0), 14.0);
    CloudIntegral integral = CloudIntegral(1.0, 0.0, vec3(0.0));

    float steps = mix(72.0, 32.0, abs(dir.y));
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
            // Hierarchical conservative occupancy skip: never misses thin distant puffs.
            float step_c = min(coarse * 1.35, span - t);
            float max_lod = clamp(log2(max(step_c, 50.0) / 50.0), 0.0, 2.0);
            if (sample_cloud_max(origin + dir * (t + 0.5 * step_c), max_lod) <= 0.0) {
                t += step_c;
                continue;
            }
            if (step_c > 65.0) {
                float med = min(55.0 + 0.008 * (interval.x + t), step_c);
                if (sample_cloud_max(origin + dir * (t + 0.5 * med), 0.0) <= 0.0) {
                    t += med;
                    continue;
                }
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
        float jitter = fract(light_dither + float(i) * 0.75487766);
        vec3 weights = cloud_source_weights(pos, light, phase, dir, jitter);
        integrate_cloud_step(integral, density, sample_t, ds, weights);
        if (integral.transmission <= 0.25) skin *= cloud_deep_growth;
    }

    if (integral.transmission >= 1.0) return vec4(0.0, 0.0, 0.0, 1.0);
    // Close residual early-exit transmittance on opaque clouds so solid cores do not leak sky.
    if (integral.transmission < 0.025) {
        float opacity = 1.0 - integral.transmission;
        integral.weights /= opacity;
        integral.moment /= opacity;
        integral.transmission = 0.0;
    }
    float distance = interval.x + integral.moment / (1.0 - integral.transmission);
    vec3 hit = eye + dir * distance;
    vec3 incident = sunlight_color * sun_color;
    vec3 direct = incident * atmosphere_transmittance(hit, light);
    vec3 terrain = incident * atmosphere_transmittance(vec3(0.0, planet_radius, 0.0), light);
    vec3 ground = cloud_ground_radiance(hit.xz, light, terrain);
    vec3 scattering = integral.weights.x * direct
        + integral.weights.y * sky_radiance + integral.weights.z * ground;
    vec3 radiance = clouds_aerial_perspective(
        scattering, integral.transmission, eye, hit, dir, clear_sky
    );
    return vec4(radiance, integral.transmission);
}

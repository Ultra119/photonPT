// Resolve per-frame atomic deposits into persistent world-space face radiance
// cache slots and evict stale unvisited entries.

#include "/include/global.glsl"

const ivec3 workGroups = ivec3(1024, 1, 1);
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

#ifdef RTGI_WORLD_CACHE

uniform vec3 cameraPosition;
uniform int frameCounter;
#ifdef WORLD_OVERWORLD
uniform sampler2D colortex4;
#include "/include/sky/projection.glsl"
#endif

#include "/include/lighting/rt/rtgi_world_cache.glsl"

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= world_cache_size || idx >= world_cache_slots.length()) {
        return;
    }

    bool sky_jump = false;
#ifdef WORLD_OVERWORLD
    if (world_cache_slots.length() > world_cache_size) {
        vec3 sun_c = max0(texelFetch(colortex4, ivec2(sky_meta_x, 0), 0).rgb);
        vec3 amb_c = max0(texelFetch(colortex4, ivec2(sky_meta_x, 2), 0).rgb);
        float cur_env = dot(sun_c + amb_c * pi, luminance_weights);
        if (isnan(cur_env) || isinf(cur_env)) {
            cur_env = 0.0;
        }
        bool even_f = (frameCounter & 1) == 0;
        // Race-free ping-pong: read previous parity slot, thread 0 writes current.
        uint prev_bits = even_f
            ? world_cache_slots[world_cache_size].w0.w
            : world_cache_slots[world_cache_size].w0.z;
        if (idx == 0u) {
            if (even_f) {
                world_cache_slots[world_cache_size].w0.z = floatBitsToUint(cur_env + 1e-4);
            } else {
                world_cache_slots[world_cache_size].w0.w = floatBitsToUint(cur_env + 1e-4);
            }
        }
        if (prev_bits != 0u) {
            float prev_env = max0(uintBitsToFloat(prev_bits) - 1e-4);
            if (!isnan(prev_env) && !isinf(prev_env)
                && abs(cur_env - prev_env) > max(0.05, 0.18 * max(cur_env, prev_env))) {
                sky_jump = true;
            }
        }
    }
#endif

    uvec4 hdr = world_cache_slots[idx].w0;
    if (hdr.x == 0u) {
        return;
    }

    uvec4 acc = world_cache_slots[idx].w1;
    world_cache_slots[idx].w1 = uvec4(0u);

    uint raw_count = acc.w & world_cache_count_mask;
    bool force_reset = (acc.w & world_cache_reset_bit) != 0u || sky_jump;
    uint brick_hi = hdr.y & ~world_cache_stale_mask;
    uint stale = hdr.y & world_cache_stale_mask;

    // Room-scale emitter/geometry edit & Overworld time-of-day jump sweep via
    // control slot (index 65536): immediately evict frozen off-screen slots
    // and force-reset live slots so broken lanterns, sealed rooms, or day/night
    // changes never resurrect ghost lighting on disocclusion.
    bool evict_now = sky_jump && (raw_count == 0u);
    if (!evict_now && world_cache_slots.length() > world_cache_size) {
        uint cur_stamp = uint(frameCounter) + 1u;
        uvec4 ctrl0 = world_cache_slots[world_cache_size].w0;
        if (ctrl0.y == cur_stamp && world_cache_brick_near(hdr.y, ctrl0.x, 3)) {
            force_reset = true;
            if (raw_count == 0u) {
                evict_now = true;
            }
        } else {
            uvec4 ctrl1 = world_cache_slots[world_cache_size].w1;
            if (ctrl1.y == cur_stamp && world_cache_brick_near(hdr.y, ctrl1.x, 2)) {
                force_reset = true;
                if (raw_count == 0u && stale > 0u) {
                    evict_now = true;
                }
            }
        }
    }

    if (evict_now) {
        world_cache_slots[idx].w0 = uvec4(0u);
        return;
    }

    if (raw_count > 0u) {
        uint used_count = min(raw_count, world_cache_max_frame_samples);
        vec3 frame_mean = vec3(acc.xyz) / (float(used_count) * world_cache_fp_scale);
        vec2 prev_rg = unpackHalf2x16(hdr.z);
        vec2 prev_ba = unpackHalf2x16(hdr.w);
        vec3 prev_rad = (!any(isnan(vec3(prev_rg, prev_ba.x))) && !any(isinf(vec3(prev_rg, prev_ba.x))))
            ? max0(vec3(prev_rg, prev_ba.x))
            : vec3(0.0);
        float prev_age = (!isnan(prev_ba.y) && !isinf(prev_ba.y) && prev_ba.y >= 0.0)
            ? min(prev_ba.y, world_cache_max_age)
            : 0.0;

        float age = force_reset ? 1.0 : min(prev_age + 1.0, world_cache_max_age);
        float alpha = 1.0 / age;
        if (!force_reset && prev_age >= 2.0 && used_count >= 16u) {
            float lum_old = dot(prev_rad, luminance_weights);
            float lum_new = dot(frame_mean, luminance_weights);
            if (abs(lum_new - lum_old) > max(0.04, 0.55 * max(lum_new, lum_old))) {
                alpha = max(alpha, 0.50);
                age = min(age, 2.0);
            } else if (lum_old > 0.001 && lum_old < 0.08 && lum_new < lum_old * 0.70) {
                // Break closed-room bounce-echo stalls cleanly down to zero
                // without destabilizing sunlit/bright cells.
                alpha = max(alpha, 0.25);
                age = min(age, 4.0);
            }
        } else if (!force_reset && prev_age >= 4.0 && used_count < 4u) {
            // Dampen low-sample Monte Carlo variance on distant/grazing faces
            // so water reflections and hand GI stay flicker-free.
            alpha *= float(used_count) * 0.25;
        }
        vec3 new_rad = clamp(mix(prev_rad, frame_mean, alpha), vec3(0.0), vec3(65504.0));
        if (max_of(new_rad) < 5e-4 && max_of(frame_mean) < 1e-4) {
            new_rad = vec3(0.0);
        }
        hdr.y = brick_hi;
        hdr.z = packHalf2x16(new_rad.rg);
        hdr.w = packHalf2x16(vec2(new_rad.b, age));
        world_cache_slots[idx].w0 = hdr;
    } else {
        uint next_stale = stale + 1u;
        if (next_stale >= world_cache_evict_frames) {
            world_cache_slots[idx].w0 = uvec4(0u);
        } else {
            world_cache_slots[idx].w0.y = brick_hi | next_stale;
            // Keep pending world-edit invalidation armed until fresh samples arrive.
            if (force_reset) {
                world_cache_slots[idx].w1.w = world_cache_reset_bit;
            }
        }
    }
}

#else
void main() {}
#endif

#ifndef INCLUDE_POST_PROCESSING_SCENE_HISTORY
#define INCLUDE_POST_PROCESSING_SCENE_HISTORY

const uint taa_invalid = 0u;
const uint taa_sky = 1u;
const uint taa_opaque = 2u;
const uint taa_lod = 3u;
const uint taa_translucent = 4u;
const uint taa_lod_translucent = 5u;

struct TaaReceiver {
    vec3 view_pos;
    vec3 world_normal;
    vec2 unjittered_uv;
    uint kind;
};

struct TaaHistory {
    vec3 color;
    float age;
    float support;
};

bool taa_has_plane(uint kind) { return kind == taa_opaque || kind == taa_lod; }

float taa_pack_depth(TaaReceiver receiver) {
    // colortex15.g (32-bit float): low three mantissa bits encode the class.
    // Zero marks missing history. Sky has a class but no finite surface depth.
    if (receiver.kind == taa_invalid) {
        return 0.0;
    }
    float depth = receiver.kind == taa_sky ? 1.0 : -receiver.view_pos.z;
    return uintBitsToFloat((floatBitsToUint(depth) & ~7u) | receiver.kind);
}

TaaReceiver taa_receiver(ivec2 texel, ivec2 size, vec2 jitter, vec2 display_uv) {
    TaaReceiver receiver = TaaReceiver(vec3(0.0), vec3(0.0), display_uv, taa_invalid);
    mat4 projection_inverse = gbufferProjectionInverse;
    float depth = texelFetch(depthtex0, texel, 0).x;
    if (depth >= 0.0 && depth < 1.0) {
        float opaque = texelFetch(depthtex1, texel, 0).x;
        float before_hand = texelFetch(depthtex2, texel, 0).x;
        if (opaque < before_hand || (depth < hand_depth && depth < opaque)) {
            // Camera motion cannot reproject independently animated held items.
            return receiver;
        }
#ifndef TAAU
        // Transparent glass/ice/gel panes (colortex2.a >= 0.20, unlike water at
        // 0.0) transmit ~95% background light: reprojecting at the close glass
        // depth smears distant terrain/ocean/sky behind the window. Follow the
        // behind-glass background surface (depthtex1 + colortex1 normal / sky).
        if (depth < opaque && texelFetch(colortex2, texel, 0).a >= 0.20) {
            depth = opaque;
        }
#endif
        if (depth < 1.0) {
            receiver.kind = depth == opaque ? taa_opaque : taa_translucent;
        }
    }
    if (depth == 1.0) {
        receiver.kind = taa_sky;
#ifdef LOD_MOD_ACTIVE
        if (rtgi_in_bounds(texel, textureSize(lod_depth_tex, 0))) {
            float lod_depth = texelFetch(lod_depth_tex, texel, 0).x;
            if (lod_depth >= 0.0 && lod_depth < 1.0) {
                depth = lod_depth;
                projection_inverse = lod_projection_matrix_inverse;
                bool opaque = rtgi_in_bounds(texel, textureSize(lod_depth_tex_solid, 0))
                    && depth == texelFetch(lod_depth_tex_solid, texel, 0).x;
                receiver.kind = opaque ? taa_lod : taa_lod_translucent;
            }
        }
#endif
    } else if (receiver.kind == taa_invalid) {
        return receiver;
    }

    vec2 ndc = 2.0 * display_uv - 1.0;
    vec4 ray = projection_inverse * vec4(ndc, 0.0, 1.0);
    if (receiver.kind == taa_sky) {
        receiver.view_pos = ray.xyz;
        return receiver;
    }

    vec2 sample_center = vec2(texel) + 0.5;
    vec3 sample_view = rtgi_unproject(sample_center, depth, size, jitter, projection_inverse);
    receiver.view_pos = sample_view;
    if (taa_has_plane(receiver.kind)) {
        vec4 guide = texelFetch(colortex1, texel, 0);
#ifdef TAAU
        receiver.world_normal = decode_unit_vector(unpack_unorm_2x8(guide.a));
#else
        receiver.world_normal = decode_unit_vector(unpack_unorm_2x8(guide.z));
#endif
        vec3 view_normal = mat3(gbufferModelView) * receiver.world_normal;
        float denominator = dot(view_normal, ray.xyz);
        if (abs(denominator) > eps * length(ray.xyz)) {
            // Extend the sampled surface to the unjittered display ray.
            receiver.view_pos = ray.xyz * (dot(view_normal, sample_view) / denominator);
        }
        // At a grazing silhouette the plane can run far beyond its texel;
        // fall back to the raster sample rather than discarding history.
        if (abs(denominator) <= eps * length(ray.xyz)
            || abs(receiver.view_pos.z - sample_view.z) > 0.25 * -sample_view.z) {
            receiver.view_pos = sample_view;
            receiver.unjittered_uv = rtgi_raster_ndc(sample_center, size, jitter) * 0.5 + 0.5;
        }
    } else {
        receiver.unjittered_uv = rtgi_raster_ndc(sample_center, size, jitter) * 0.5 + 0.5;
    }
    if (receiver.view_pos.z >= 0.0 || !rtgi_finite(vec4(receiver.view_pos, 1.0))) {
        receiver.kind = taa_invalid;
    }
    return receiver;
}

bool taa_guide_matches(
    uint guide, TaaReceiver receiver, bool sky, bool has_plane,
    ivec2 tap, ivec2 size, mat4 projection, vec3 previous_view,
    vec3 previous_normal, float depth, float tolerance
) {
    if ((guide & 7u) != receiver.kind) {
        return false;
    }
    if (sky) {
        return true;
    }
    float tap_depth = uintBitsToFloat(guide & ~7u);
    if (!(tap_depth > 0.0) || isinf(tap_depth)) {
        return false;
    }
    float depth_error = abs(depth - tap_depth);
    if (depth_error <= tolerance) {
        return true;
    }
    if (has_plane) {
        vec2 tap_ndc = 2.0 * (vec2(tap) + 0.5) / vec2(size) - 1.0;
        vec3 tap_view;
        if (!rtgi_view_at_ndc(tap_ndc, -tap_depth, projection, tap_view)) {
            return false;
        }
        float plane_error = abs(dot(previous_normal, tap_view - previous_view));
        return plane_error <= tolerance;
    }
    return false;
}

TaaHistory taa_history(TaaReceiver receiver, vec2 display_uv, ivec2 size, out vec2 previous_uv) {
    TaaHistory history = TaaHistory(vec3(0.0), 0.0, 0.0);
    previous_uv = vec2(0.0);
    if (receiver.kind == taa_invalid) {
        return history;
    }

    vec3 camera_motion = camera_delta();
    if (dot(camera_motion, camera_motion) >= 256.0) {
        return history;
    }
    mat4 projection = gbufferPreviousProjection;
#ifdef LOD_MOD_ACTIVE
    if (receiver.kind == taa_lod || receiver.kind == taa_lod_translucent) {
        projection = lod_previous_projection_matrix;
    }
#endif
    bool sky = receiver.kind == taa_sky;
    bool stationary_camera = dot(camera_motion, camera_motion) == 0.0
        && gbufferModelView == gbufferPreviousModelView
        && gbufferProjection == gbufferPreviousProjection;
#if defined WORLD_OVERWORLD
    // A stationary sky uses the same unjittered display ray. Repeatedly
    // reprojecting and filtering it can diffuse high-contrast cloud edges.
    if (sky && gbufferModelView == gbufferPreviousModelView
        && gbufferProjection == gbufferPreviousProjection) {
        ivec2 pixel = ivec2(gl_FragCoord.xy);
        uint guide = floatBitsToUint(texelFetch(colortex15, pixel, 0).g);
        vec4 prev = texelFetch(colortex5, pixel, 0);
        if ((guide & 7u) == taa_sky && rtgi_finite(prev) && prev.a >= 1.0) {
            previous_uv = display_uv;
            return TaaHistory(max0(prev.rgb), pixel == ivec2(0) ? 1.0 : prev.a, 1.0);
        }
    }
#endif
    if (stationary_camera && !sky) {
        // Stationary camera: previous_view == receiver.view_pos and
        // previous_uv == display_uv, so only the center texel has bilinear
        // weight 1.0 and Catmull-Rom reduces exactly to that texel.
        ivec2 pixel = ivec2(gl_FragCoord.xy);
        uint guide = floatBitsToUint(texelFetch(colortex15, pixel, 0).g);
        bool has_plane = taa_has_plane(receiver.kind);
        float depth = -receiver.view_pos.z;
        float footprint = rtgi_view_footprint(depth, size, projection);
        float tolerance = has_plane
            ? max(0.08 + 0.025 * depth, 1.5 * footprint)
            : max(0.10 + 0.03 * depth, 2.0 * footprint);
        vec3 previous_normal = mat3(gbufferPreviousModelView) * receiver.world_normal;
        if (taa_guide_matches(guide, receiver, false, has_plane, pixel, size,
                              projection, receiver.view_pos, previous_normal,
                              depth, tolerance)) {
            vec4 prev = texelFetch(colortex5, pixel, 0);
            float age = pixel == ivec2(0) ? 1.0 : prev.a;
            if (rtgi_finite(prev) && age >= 1.0) {
                previous_uv = display_uv;
                return TaaHistory(max0(prev.rgb), age, 1.0);
            }
        }
    }
    vec3 previous_view = sky
        ? mat3(gbufferPreviousModelView) * (mat3(gbufferModelViewInverse) * receiver.view_pos)
        : transform(gbufferPreviousModelView,
                    transform(gbufferModelViewInverse, receiver.view_pos) + camera_motion);
    vec4 clip = projection * vec4(previous_view, sky ? 0.0 : 1.0);
    if (!rtgi_finite(clip) || clip.w <= 0.0
        || (!sky && (abs(clip.z) > clip.w || previous_view.z >= 0.0))) {
        return history;
    }
    previous_uv = clip.xy / clip.w * 0.5 + 0.5 + display_uv - receiver.unjittered_uv;
    if (any(lessThan(previous_uv, vec2(0.0))) || any(greaterThanEqual(previous_uv, vec2(1.0)))) {
        return history;
    }

    vec2 previous_pixel = previous_uv * vec2(size) - 0.5;
    ivec2 base = ivec2(floor(previous_pixel));
    vec2 fraction = fract(previous_pixel);
    vec3 previous_normal = mat3(gbufferPreviousModelView) * receiver.world_normal;
    bool has_plane = taa_has_plane(receiver.kind);
    float depth = -previous_view.z;
    float footprint = sky ? 0.0 : rtgi_view_footprint(depth, size, projection);
    // Scale tolerance with pixel footprint and relative depth so grazing
    // ground, grass blades, and distant terrain steps never falsely reset TAA,
    // while true foreground-over-background disocclusions are still rejected.
    float tolerance = has_plane
        ? max(0.08 + 0.025 * depth, 1.5 * footprint)
        : max(0.10 + 0.03 * depth, 2.0 * footprint);

    float matched_age = 0.0;
    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            ivec2 offset = ivec2(x, y);
            ivec2 tap = base + offset;
            float weight = rtgi_bilinear_weight(offset, fraction);
            if (weight <= 0.0 || !rtgi_in_bounds(tap, size)) {
                continue;
            }
            uint guide = floatBitsToUint(texelFetch(colortex15, tap, 0).g);
            if (!taa_guide_matches(guide, receiver, sky, has_plane, tap, size,
                                   projection, previous_view, previous_normal,
                                   depth, tolerance)) {
                continue;
            }
            vec4 sample_value = texelFetch(colortex5, tap, 0);
            if (tap == ivec2(0)) {
                sample_value.a = 1.0; // The corner alpha carries exposure.
            }
            if (!rtgi_finite(sample_value) || sample_value.a < 1.0) {
                continue;
            }
            history.color += weight * max0(sample_value.rgb);
            matched_age += weight * sample_value.a;
            history.support += weight;
        }
    }

    bool bilinear_confirmed = history.support >= 0.25;
    bool surface_confirmed = bilinear_confirmed;
    if (!surface_confirmed) {
        // Sub-pixel TAA jitter straddles geometric edges, silhouettes, and
        // thin foliage so the center guide alternates between foreground and
        // background. Admit history when a 3x3 neighbor confirms this surface
        // was already present on the previous frame (not a true disocclusion).
        ivec2 center_tap = ivec2(round(previous_pixel));
        float best_age = 0.0;
        int fb_n = 9 + int(frameCounter < -1);
        for (int k = 0; k < fb_n; ++k) {
            int dx = (k % 3) - 1;
            int dy = (k / 3) - 1;
            ivec2 nb = center_tap + ivec2(dx, dy);
            if (!rtgi_in_bounds(nb, size)) {
                continue;
            }
            uint nb_guide = floatBitsToUint(texelFetch(colortex15, nb, 0).g);
            if (taa_guide_matches(nb_guide, receiver, sky, has_plane, nb,
                                  size, projection, previous_view,
                                  previous_normal, depth, tolerance)) {
                vec4 nb_val = texelFetch(colortex5, nb, 0);
                float nb_age = nb == ivec2(0) ? 1.0 : nb_val.a;
                if (rtgi_finite(nb_val) && nb_age >= 1.0) {
                    surface_confirmed = true;
                    best_age = max(best_age, nb_age);
                }
            }
        }
        if (surface_confirmed) {
            matched_age = history.support > 0.0 ? (matched_age / history.support) : best_age;
            history.support = 1.0;
        } else {
            // Symmetric pinhole check: when sub-pixel jitter enters an isolated
            // 1-pixel gap in near foliage, all 3x3 previous neighbors held the
            // foreground leaf (none held the gap). If the surface that occupied
            // center_tap on the previous frame still surrounds this pixel in
            // current depthtex0, preserve history instead of hard-resetting TAA.
            ivec2 prev_c = clamp(center_tap, ivec2(0), size - 1);
            uint prev_guide = floatBitsToUint(texelFetch(colortex15, prev_c, 0).g);
            uint prev_kind = prev_guide & 7u;
            if (prev_kind == taa_opaque) {
                float prev_z = uintBitsToFloat(prev_guide & ~7u);
                if (prev_z > 0.0 && !isinf(prev_z)) {
                    float prev_fp = rtgi_view_footprint(prev_z, size, projection);
                    float prev_tol = max(0.08 + 0.025 * prev_z, 1.5 * prev_fp);
                    ivec2 cur_px = ivec2(gl_FragCoord.xy * taau_render_scale);
                    ivec2 active_lim = max(rtgi_active_size(size) - 1, ivec2(0));
                    bool m_l = false, m_r = false, m_d = false, m_u = false;
                    for (int dir = 0; dir < 4; ++dir) {
                        ivec2 off = dir == 0 ? ivec2(-1, 0)
                                  : dir == 1 ? ivec2(1, 0)
                                  : dir == 2 ? ivec2(0, -1)
                                             : ivec2(0, 1);
                        ivec2 nb_px = clamp(cur_px + off, ivec2(0), active_lim);
                        float d = texelFetch(depthtex0, nb_px, 0).x;
                        if (d > 0.0 && d < 1.0) {
                            vec2 zw = (2.0 * d - 1.0) * gbufferProjectionInverse[2].zw
                                + gbufferProjectionInverse[3].zw;
                            float nb_z = -zw.x / zw.y;
                            if (abs(nb_z - prev_z) <= prev_tol) {
                                if (dir == 0) m_l = true;
                                else if (dir == 1) m_r = true;
                                else if (dir == 2) m_d = true;
                                else m_u = true;
                            }
                        }
                    }
                    bool pinhole = stationary_camera
                        ? (m_l || m_r || m_d || m_u)
                        : ((m_l && m_r) || (m_d && m_u));
                    if (pinhole) {
                        vec4 prev_val = texelFetch(colortex5, prev_c, 0);
                        float prev_age = prev_c == ivec2(0) ? 1.0 : prev_val.a;
                        if (rtgi_finite(prev_val) && prev_age >= 1.0) {
                            surface_confirmed = true;
                            matched_age = prev_age;
                            history.support = 1.0;
                        }
                    }
                }
            }
        }
    } else {
        matched_age /= history.support;
        history.color /= history.support;
        history.support = 1.0;
    }

    if (surface_confirmed) {
        // Resample confirmed history with Catmull-Rom bicubic (mip 0) so
        // moving foliage and textures stay smooth without bilinear smearing.
        // Skip the 5-tap filter when previous_uv already lands on a texel center.
        if (all(lessThan(abs(fraction), vec2(1e-3)))) {
            if (!bilinear_confirmed) {
                vec4 center_val = texelFetch(colortex5, clamp(base, ivec2(0), size - 1), 0);
                if (!rtgi_finite(center_val)) {
                    history.support = 0.0;
                    return history;
                }
                history.color = max0(center_val.rgb);
            }
            history.age = matched_age;
            return history;
        }
        bool interior = all(greaterThan(previous_pixel, vec2(1.0)))
            && all(lessThan(previous_pixel, vec2(size - 2)));
        float taa_s = clamp01(TAA_STRENGTH);
        float taa_low = clamp01(1.0 - 2.0 * taa_s);
        float taa_high = clamp01(2.0 * taa_s - 1.0);
        vec3 resampled;
        if (interior && taa_high < 0.99) {
            float cr_sharp = mix(mix(0.50, 0.85, taa_low), 0.0, taa_high);
            vec3 cr = catmull_rom_filter_fast_rgb(colortex5, previous_uv, cr_sharp);
            if (taa_high > 0.01) {
                vec3 bilin = textureLod(colortex5, previous_uv, 0.0).rgb;
                resampled = mix(cr, bilin, taa_high);
            } else {
                resampled = cr;
            }
        } else {
            resampled = textureLod(colortex5, previous_uv, 0.0).rgb;
        }
        if (rtgi_finite(vec4(resampled, 0.0))) {
            history.color = max0(resampled);
        } else if (!bilinear_confirmed) {
            history.support = 0.0;
            return history;
        }
        history.age = matched_age;
    } else if (history.support > 0.0) {
        history.color /= history.support;
        history.age = matched_age;
    }
    return history;
}

#endif

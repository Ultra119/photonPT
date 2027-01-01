#ifndef INCLUDE_POST_PROCESSING_SCENE_HISTORY
#define INCLUDE_POST_PROCESSING_SCENE_HISTORY

// Temporal reprojection and anti-ringing Catmull-Rom history sampling with
// silhouette-gated dilation and normal-plane grazing validation.

const uint taa_invalid = 0u;
const uint taa_sky = 1u;
const uint taa_opaque = 2u;
const uint taa_lod = 3u;
const uint taa_translucent = 4u;
const uint taa_lod_translucent = 5u;
const uint taa_hand = 6u;

struct TaaReceiver {
    vec3 view_pos;
    vec3 world_normal;
    vec2 unjittered_uv;
    float nov;
    float geo_edge;
    uint kind;
    bool has_plane;
    bool is_entity;
    bool is_reactive_water;
};

struct TaaHistory {
    vec3 color_karis;
    float age;
    bool valid;
    bool stationary;
    bool disoccluded;
};

vec3 taa_karis_fwd(vec3 rgb, float exposure) {
    float luma_ev = dot(max0(rgb), luminance_weights_rec2020) * exposure;
    return max0(rgb) * rcp(1.0 + luma_ev);
}

vec3 taa_karis_inv(vec3 rgb, float exposure) {
    float luma_ev = dot(max0(rgb), luminance_weights_rec2020) * exposure;
    return max0(rgb) * rcp(max(1.0 - luma_ev, 1e-4));
}

float taa_pack_depth(TaaReceiver receiver) {
    // colortex15.g (32-bit float): low three mantissa bits encode surface class.
    // Zero marks invalid / hand (no temporal world history).
    if (receiver.kind == taa_invalid || receiver.kind == taa_hand) {
        return 0.0;
    }
    float depth = (receiver.kind == taa_sky) ? 1.0 : max(-receiver.view_pos.z, 1e-4);
    return uintBitsToFloat((floatBitsToUint(depth) & ~7u) | receiver.kind);
}

bool taa_is_hand_pixel(float d0, float d1, float d2) {
    return (d1 < d2) || (d0 < hand_depth && d0 < d1);
}

// Silhouette-gated 5-tap closest-depth dilation + normal-plane reconstruction
TaaReceiver taa_classify_and_dilate(
    ivec2 center_texel,
    ivec2 last_texel,
    ivec2 size,
    vec2 jitter,
    vec2 display_uv
) {
    TaaReceiver receiver = TaaReceiver(
        vec3(0.0), vec3(0.0, 1.0, 0.0), display_uv, 1.0, 0.0,
        taa_invalid, false, false, false
    );

    float d0 = texelFetch(depthtex0, center_texel, 0).x;
    float d1 = texelFetch(depthtex1, center_texel, 0).x;
    float d2 = texelFetch(depthtex2, center_texel, 0).x;

    if (d0 >= 0.0 && d0 < 1.0 && taa_is_hand_pixel(d0, d1, d2)) {
        receiver.kind = taa_hand;
        return receiver;
    }

    // Transparent glass/ice/gel panes (colortex2.a >= 0.20, unlike water at 0.0)
    // transmit ~95% background light: track behind-glass opaque/sky surface.
    bool is_glass = (d0 < d1) && (texelFetch(colortex2, center_texel, 0).a >= 0.20);
    float center_depth = is_glass ? d1 : d0;

    vec4 gbuf0 = texelFetch(colortex1, center_texel, 0);
    uint raw_mat = uint(round(255.0 * unpack_unorm_2x8(gbuf0.y).y));
    receiver.is_entity = (center_depth < 1.0) && material_mask_is_entity(raw_mat);
    receiver.is_reactive_water = (d0 < d1) && !is_glass;

    vec3 center_world_normal = receiver.is_reactive_water
        ? vec3(0.0, 1.0, 0.0)
        : decode_unit_vector(unpack_unorm_2x8(gbuf0.z));
    vec3 center_view_normal = mat3(gbufferModelView) * center_world_normal;
    bool center_has_plane_depth = (center_depth >= 0.0 && center_depth < 1.0);

    // 5-tap closest/farthest depth search (center + 4 diagonals)
    float min_depth = center_depth;
    ivec2 min_texel = center_texel;
    float max_depth = center_depth;
    ivec2 max_texel = center_texel;

    ivec2 d_tl = clamp(center_texel + ivec2(-1,  1), ivec2(0), last_texel);
    ivec2 d_tr = clamp(center_texel + ivec2( 1,  1), ivec2(0), last_texel);
    ivec2 d_bl = clamp(center_texel + ivec2(-1, -1), ivec2(0), last_texel);
    ivec2 d_br = clamp(center_texel + ivec2( 1, -1), ivec2(0), last_texel);

    float z_tl = is_glass ? texelFetch(depthtex1, d_tl, 0).x : texelFetch(depthtex0, d_tl, 0).x;
    float z_tr = is_glass ? texelFetch(depthtex1, d_tr, 0).x : texelFetch(depthtex0, d_tr, 0).x;
    float z_bl = is_glass ? texelFetch(depthtex1, d_bl, 0).x : texelFetch(depthtex0, d_bl, 0).x;
    float z_br = is_glass ? texelFetch(depthtex1, d_br, 0).x : texelFetch(depthtex0, d_br, 0).x;

    // Ignore held-item depth taps so hand silhouettes never drag world MVs
    if (z_tl >= hand_depth && z_tl < min_depth) { min_depth = z_tl; min_texel = d_tl; }
    if (z_tr >= hand_depth && z_tr < min_depth) { min_depth = z_tr; min_texel = d_tr; }
    if (z_bl >= hand_depth && z_bl < min_depth) { min_depth = z_bl; min_texel = d_bl; }
    if (z_br >= hand_depth && z_br < min_depth) { min_depth = z_br; min_texel = d_br; }

    if (z_tl > max_depth) { max_depth = z_tl; max_texel = d_tl; }
    if (z_tr > max_depth) { max_depth = z_tr; max_texel = d_tr; }
    if (z_bl > max_depth) { max_depth = z_bl; max_texel = d_bl; }
    if (z_br > max_depth) { max_depth = z_br; max_texel = d_br; }

    // Gate dilation by true plane discontinuity.
    // Also detect geometric block edges (both foreground & background sides of
    // silhouettes, 90-deg cube face creases, and alpha-cutout foliage) so flat
    // block interiors keep crisp 1-tap texture sharpness while edges get full
    // sub-pixel Blackman-Harris reconstruction.
    float best_depth = center_depth;
    ivec2 best_texel = center_texel;
    bool dilated = false;
    bool is_geo_edge = false;

    vec3 c_view_ref = vec3(0.0);
    float sil_tol_ref = 0.1;
    if (center_has_plane_depth) {
        c_view_ref = rtgi_unproject(vec2(center_texel) + 0.5, center_depth, size, jitter, gbufferProjectionInverse);
        float c_fp = rtgi_view_footprint(max(-c_view_ref.z, near), size, gbufferProjection);
        sil_tol_ref = max(0.08 + 0.02 * max(-c_view_ref.z, 0.0), 1.5 * c_fp);
    }

    if (min_texel != center_texel && min_depth < 1.0) {
        if (!center_has_plane_depth) {
            best_depth = min_depth;
            best_texel = min_texel;
            dilated = true;
            is_geo_edge = true;
        } else {
            vec3 m_view = rtgi_unproject(vec2(min_texel) + 0.5, min_depth, size, jitter, gbufferProjectionInverse);
            float plane_gap = abs(dot(center_view_normal, m_view - c_view_ref));
            if (plane_gap > sil_tol_ref) {
                best_depth = min_depth;
                best_texel = min_texel;
                dilated = true;
                is_geo_edge = true;
            }
        }
    }

    // Foreground side of a silhouette or 90-deg block-face crease / cutout plant
    if (!is_geo_edge && center_has_plane_depth) {
        uint dec_mat = material_mask_decode(raw_mat);
        bool is_cutout = (dec_mat >= 2u && dec_mat <= 7u) || dec_mat == 14u
            || dec_mat == 15u || dec_mat == 31u || dec_mat == 37u || dec_mat == 59u;
        if (is_cutout || max_depth >= 1.0) {
            is_geo_edge = true;
        } else if (max_texel != center_texel) {
            vec3 f_view = rtgi_unproject(vec2(max_texel) + 0.5, max_depth, size, jitter, gbufferProjectionInverse);
            if (abs(dot(center_view_normal, f_view - c_view_ref)) > sil_tol_ref) {
                is_geo_edge = true;
            }
        }
        if (!is_geo_edge && !receiver.is_reactive_water) {
            // Catch 90-deg internal cube creases (same depth, different face normal)
            float nz_c = gbuf0.z;
            float nz_r = texelFetch(colortex1, clamp(center_texel + ivec2( 1,  0), ivec2(0), last_texel), 0).z;
            float nz_l = texelFetch(colortex1, clamp(center_texel + ivec2(-1,  0), ivec2(0), last_texel), 0).z;
            float nz_u = texelFetch(colortex1, clamp(center_texel + ivec2( 0,  1), ivec2(0), last_texel), 0).z;
            float nz_d = texelFetch(colortex1, clamp(center_texel + ivec2( 0, -1), ivec2(0), last_texel), 0).z;
            if (nz_r != nz_c || nz_l != nz_c || nz_u != nz_c || nz_d != nz_c) {
                vec3 n_r = decode_unit_vector(unpack_unorm_2x8(nz_r));
                vec3 n_l = decode_unit_vector(unpack_unorm_2x8(nz_l));
                vec3 n_u = decode_unit_vector(unpack_unorm_2x8(nz_u));
                vec3 n_d = decode_unit_vector(unpack_unorm_2x8(nz_d));
                float min_ndot = min(
                    min(dot(center_world_normal, n_r), dot(center_world_normal, n_l)),
                    min(dot(center_world_normal, n_u), dot(center_world_normal, n_d))
                );
                if (min_ndot < 0.95) {
                    is_geo_edge = true;
                }
            }
        }
    }
    receiver.geo_edge = is_geo_edge ? 1.0 : 0.0;

    // Dilate strict entity/water reactive mask across true silhouette borders
    if (dilated) {
        vec4 best_gbuf = texelFetch(colortex1, best_texel, 0);
        uint best_mat = uint(round(255.0 * unpack_unorm_2x8(best_gbuf.y).y));
        if (material_mask_is_entity(best_mat)) {
            receiver.is_entity = true;
        }
        center_world_normal = decode_unit_vector(unpack_unorm_2x8(best_gbuf.z));
        center_view_normal = mat3(gbufferModelView) * center_world_normal;
        if (!is_glass) {
            float best_d1 = texelFetch(depthtex1, best_texel, 0).x;
            if (best_depth < best_d1 && texelFetch(colortex2, best_texel, 0).a < 0.20) {
                receiver.is_reactive_water = true;
            }
        }
    }

    mat4 projection_inverse = gbufferProjectionInverse;
    if (best_depth >= 0.0 && best_depth < 1.0) {
        receiver.kind = receiver.is_reactive_water ? taa_translucent : taa_opaque;
    } else if (best_depth >= 1.0) {
        receiver.kind = taa_sky;
#ifdef LOD_MOD_ACTIVE
        ivec2 lod_size = textureSize(lod_depth_tex, 0);
        if (rtgi_in_bounds(best_texel, lod_size)) {
            float lod_depth = texelFetch(lod_depth_tex, best_texel, 0).x;
            if (lod_depth >= 0.0 && lod_depth < 1.0) {
                best_depth = lod_depth;
                projection_inverse = lod_projection_matrix_inverse;
                bool lod_opaque = rtgi_in_bounds(best_texel, textureSize(lod_depth_tex_solid, 0))
                    && (lod_depth == texelFetch(lod_depth_tex_solid, best_texel, 0).x);
                receiver.kind = lod_opaque ? taa_lod : taa_lod_translucent;
                if (!lod_opaque) {
                    receiver.is_reactive_water = true;
                }
            }
        }
#endif
    } else {
        return receiver;
    }

    vec2 ndc = 2.0 * display_uv - 1.0;
    vec4 ray = projection_inverse * vec4(ndc, 0.0, 1.0);
    if (receiver.kind == taa_sky) {
        receiver.view_pos = ray.xyz;
        return receiver;
    }

    vec2 sample_center = vec2(best_texel) + 0.5;
    vec3 sample_view = rtgi_unproject(sample_center, best_depth, size, jitter, projection_inverse);
    receiver.view_pos = sample_view;
    bool is_water_plane = (receiver.kind == taa_translucent || receiver.kind == taa_lod_translucent);
    if (is_water_plane) {
        center_world_normal = vec3(0.0, 1.0, 0.0);
        center_view_normal = mat3(gbufferModelView) * center_world_normal;
    }
    receiver.world_normal = center_world_normal;
    receiver.has_plane = (receiver.kind == taa_opaque || receiver.kind == taa_lod || is_water_plane);

    // Measure grazing angle (NoV -> 0 at 170-179 deg view angles)
    if (receiver.has_plane) {
        vec3 view_dir = normalize_safe(-sample_view);
        receiver.nov = abs(dot(center_view_normal, view_dir));

        // Extend non-dilated planar surface onto the unjittered display ray so
        // grazing floors/walls keep exact frame-to-frame depth & UV stability.
        float denom = dot(center_view_normal, ray.xyz);
        bool extended = false;
        if (!dilated && abs(denom) > 1e-4 * length(ray.xyz)) {
            vec3 plane_view = ray.xyz * (dot(center_view_normal, sample_view) / denom);
            if (plane_view.z < 0.0 && abs(plane_view.z - sample_view.z) <= 0.35 * (-sample_view.z)) {
                receiver.view_pos = plane_view;
                receiver.unjittered_uv = display_uv;
                extended = true;
            }
        }
        if (!extended) {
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
    uint guide,
    TaaReceiver receiver,
    ivec2 tap,
    ivec2 size,
    mat4 projection,
    vec3 previous_view,
    vec3 previous_normal,
    float depth,
    float tolerance
) {
    uint g_kind = guide & 7u;
    if (g_kind == taa_invalid || g_kind == taa_hand) {
        return false;
    }
    if (receiver.kind == taa_sky) {
        return g_kind == taa_sky;
    }
    if (g_kind != receiver.kind) {
        return false;
    }
    float tap_depth = uintBitsToFloat(guide & ~7u);
    if (!(tap_depth > 0.0) || isinf(tap_depth)) {
        return false;
    }
    if (abs(depth - tap_depth) <= tolerance) {
        return true;
    }
    // Plane-distance fallback: essential at grazing angles (170-179 deg), where
    // Z changes by meters per pixel along a single flat block face while
    // perpendicular distance to the surface plane remains ~0.
    if (receiver.has_plane) {
        vec2 tap_ndc = 2.0 * (vec2(tap) + 0.5) / vec2(size) - 1.0;
        vec3 tap_view;
        if (rtgi_view_at_ndc(tap_ndc, -tap_depth, projection, tap_view)) {
            float plane_err = abs(dot(previous_normal, tap_view - previous_view));
            return plane_err <= tolerance;
        }
    }
    return false;
}

// Anti-ringing 5-tap Catmull-Rom evaluated in exposure-scaled Karis space and
// clamped to the local 5-tap [min, max] envelope (zero dark HDR halos, zero
// bilinear feedback blur in motion).
vec3 taa_sample_history_karis(
    sampler2D hist_tex,
    vec2 uv_prev,
    ivec2 size,
    float sharpness,
    float exposure,
    out bool ok
) {
    vec2 res = vec2(size);
    vec2 inv_res = rcp(res);
    vec2 pos = uv_prev * res;
    vec2 center_pos = floor(pos - 0.5) + 0.5;
    vec2 f = pos - center_pos;
    vec2 f2 = f * f;
    vec2 f3 = f * f2;

    vec2 w0 = -sharpness * f3 + 2.0 * sharpness * f2 - sharpness * f;
    vec2 w1 = (2.0 - sharpness) * f3 - (3.0 - sharpness) * f2 + 1.0;
    vec2 w2 = -(2.0 - sharpness) * f3 + (3.0 - 2.0 * sharpness) * f2 + sharpness * f;
    vec2 w3 = sharpness * f3 - sharpness * f2;

    vec2 w12 = w1 + w2;
    vec2 tc12 = clamp((center_pos + w2 / max(w12, vec2(1e-5))) * inv_res, 0.5 * inv_res, 1.0 - 0.5 * inv_res);
    vec2 tc0  = clamp((center_pos - 1.0) * inv_res, 0.5 * inv_res, 1.0 - 0.5 * inv_res);
    vec2 tc3  = clamp((center_pos + 2.0) * inv_res, 0.5 * inv_res, 1.0 - 0.5 * inv_res);

    vec3 c0 = textureLod(hist_tex, vec2(tc12.x, tc0.y),  0.0).rgb;
    vec3 c1 = textureLod(hist_tex, vec2(tc0.x,  tc12.y), 0.0).rgb;
    vec3 c2 = textureLod(hist_tex, vec2(tc12.x, tc12.y), 0.0).rgb;
    vec3 c3 = textureLod(hist_tex, vec2(tc3.x,  tc12.y), 0.0).rgb;
    vec3 c4 = textureLod(hist_tex, vec2(tc12.x, tc3.y),  0.0).rgb;

    if (!rtgi_finite(vec4(c0, 0.0)) || !rtgi_finite(vec4(c1, 0.0))
        || !rtgi_finite(vec4(c2, 0.0)) || !rtgi_finite(vec4(c3, 0.0))
        || !rtgi_finite(vec4(c4, 0.0))) {
        ok = false;
        return vec3(0.0);
    }

    vec3 k0 = taa_karis_fwd(c0, exposure);
    vec3 k1 = taa_karis_fwd(c1, exposure);
    vec3 k2 = taa_karis_fwd(c2, exposure);
    vec3 k3 = taa_karis_fwd(c3, exposure);
    vec3 k4 = taa_karis_fwd(c4, exposure);

    float l0 = w12.x * w0.y;
    float l1 = w0.x * w12.y;
    float l2 = w12.x * w12.y;
    float l3 = w3.x * w12.y;
    float l4 = w12.x * w3.y;

    vec3 cr = (k0 * l0 + k1 * l1 + k2 * l2 + k3 * l3 + k4 * l4) * rcp(l0 + l1 + l2 + l3 + l4);
    vec3 k_min = min(k2, min(min(k0, k1), min(k3, k4)));
    vec3 k_max = max(k2, max(max(k0, k1), max(k3, k4)));
    ok = true;
    return clamp(cr, k_min, k_max);
}

TaaHistory taa_sample_history(
    TaaReceiver receiver,
    ivec2 pixel,
    vec2 display_uv,
    ivec2 size,
    float taa_strength,
    float exposure,
    out vec2 previous_uv
) {
    TaaHistory history = TaaHistory(vec3(0.0), 0.0, false, false, false);
    previous_uv = display_uv;

    if (receiver.kind == taa_invalid || receiver.kind == taa_hand) {
        return history;
    }

    vec3 camera_motion = camera_delta();
    if (dot(camera_motion, camera_motion) >= 256.0) {
        return history;
    }

    bool sky = (receiver.kind == taa_sky);
    bool same_rot_proj = (gbufferModelView == gbufferPreviousModelView)
        && (gbufferProjection == gbufferPreviousProjection);
    bool stationary_camera = (dot(camera_motion, camera_motion) == 0.0) && same_rot_proj;
    history.stationary = stationary_camera || (sky && same_rot_proj);

    // Stationary path: integrate jittered sub-pixel edge coverage; reject only hand/invalid.
    if (history.stationary) {
        uint guide = floatBitsToUint(texelFetch(colortex15, pixel, 0).g);
        uint prev_kind = guide & 7u;
        bool kind_ok = (prev_kind != taa_invalid && prev_kind != taa_hand);
        if (sky) {
            kind_ok = kind_ok && (prev_kind == taa_sky || stationary_camera);
        }
        if (kind_ok) {
            vec4 prev = texelFetch(colortex5, pixel, 0);
            if (rtgi_finite(prev) && prev.a >= 1.0) {
                history.color_karis = taa_karis_fwd(prev.rgb, exposure);
                history.age = prev.a;
                history.valid = true;
                return history;
            }
        }
        return history;
    }

    mat4 projection = gbufferPreviousProjection;
#ifdef LOD_MOD_ACTIVE
    if (receiver.kind == taa_lod || receiver.kind == taa_lod_translucent) {
        projection = lod_previous_projection_matrix;
    }
#endif

    vec3 previous_view = sky
        ? mat3(gbufferPreviousModelView) * (mat3(gbufferModelViewInverse) * receiver.view_pos)
        : transform(gbufferPreviousModelView,
                    transform(gbufferModelViewInverse, receiver.view_pos) + camera_motion);
    vec4 clip = projection * vec4(previous_view, sky ? 0.0 : 1.0);
    if (!rtgi_finite(clip) || clip.w <= 0.0
        || (!sky && (abs(clip.z) > clip.w || previous_view.z >= 0.0))) {
        return history;
    }

    previous_uv = clip.xy / clip.w * 0.5 + 0.5 + (display_uv - receiver.unjittered_uv);
    if (any(lessThan(previous_uv, vec2(0.0))) || any(greaterThanEqual(previous_uv, vec2(1.0)))) {
        return history;
    }

    // 2x2 depth + plane-distance validation on colortex15.g
    vec2 prev_px = previous_uv * vec2(size) - 0.5;
    ivec2 base = ivec2(floor(prev_px));
    ivec2 max_p = size - 1;
    float depth = sky ? 1.0 : -previous_view.z;
    float footprint = sky ? 0.0 : rtgi_view_footprint(depth, size, projection);
    float tol = max(0.10 + 0.03 * depth, 2.0 * footprint);
    vec3 previous_normal = mat3(gbufferPreviousModelView) * receiver.world_normal;

    ivec2 p00 = clamp(base + ivec2(0, 0), ivec2(0), max_p);
    ivec2 p10 = clamp(base + ivec2(1, 0), ivec2(0), max_p);
    ivec2 p01 = clamp(base + ivec2(0, 1), ivec2(0), max_p);
    ivec2 p11 = clamp(base + ivec2(1, 1), ivec2(0), max_p);

    uint g00 = floatBitsToUint(texelFetch(colortex15, p00, 0).g);
    uint g10 = floatBitsToUint(texelFetch(colortex15, p10, 0).g);
    uint g01 = floatBitsToUint(texelFetch(colortex15, p01, 0).g);
    uint g11 = floatBitsToUint(texelFetch(colortex15, p11, 0).g);

    bool m00 = taa_guide_matches(g00, receiver, p00, size, projection, previous_view, previous_normal, depth, tol);
    bool m10 = taa_guide_matches(g10, receiver, p10, size, projection, previous_view, previous_normal, depth, tol);
    bool m01 = taa_guide_matches(g01, receiver, p01, size, projection, previous_view, previous_normal, depth, tol);
    bool m11 = taa_guide_matches(g11, receiver, p11, size, projection, previous_view, previous_normal, depth, tol);

    bool any_match = m00 || m10 || m01 || m11;
    if (!any_match) {
        // Hard-reset on sky <-> geometry transitions or hand occlusions;
        // on solid <-> solid thin grazing edges, flag soft disocclusion so
        // YCoCg variance clipping + fast alpha cleanly resolves without ±1px jitter snap.
        bool prev_has_sky = ((g00 & 7u) == taa_sky) || ((g10 & 7u) == taa_sky)
                         || ((g01 & 7u) == taa_sky) || ((g11 & 7u) == taa_sky);
        bool prev_has_hand = ((g00 & 7u) == taa_hand) || ((g10 & 7u) == taa_hand)
                          || ((g01 & 7u) == taa_hand) || ((g11 & 7u) == taa_hand);
        if (sky || prev_has_sky || prev_has_hand) {
            return history;
        }
        history.disoccluded = true;
    }

    vec2 frac = fract(prev_px);
    if (all(lessThan(abs(frac), vec2(1e-3)))) {
        vec4 c = texelFetch(colortex5, p00, 0);
        if (rtgi_finite(c) && c.a >= 1.0) {
            history.color_karis = taa_karis_fwd(c.rgb, exposure);
            history.age = history.disoccluded ? 1.0 : c.a;
            history.valid = true;
        }
        return history;
    }

    vec4 age_sample = textureLod(colortex5, previous_uv, 0.0);
    float age_est = rtgi_finite(age_sample) ? max(age_sample.a, 1.0) : 1.0;

    // Always use anti-ringing 5-tap Catmull-Rom in motion (avoid bilinear blur).
    bool interior = all(greaterThan(prev_px, vec2(1.0)))
        && all(lessThan(prev_px, vec2(size - 2)));

    if (interior) {
        float taa_low = clamp01(1.0 - 2.0 * taa_strength);
        float taa_high = clamp01(2.0 * taa_strength - 1.0);
        float cr_sharp = mix(mix(0.68, 0.92, taa_low), 0.45, taa_high);
        bool cr_ok;
        vec3 cr_k = taa_sample_history_karis(colortex5, previous_uv, size, cr_sharp, exposure, cr_ok);
        if (!cr_ok) {
            return history;
        }
        history.color_karis = cr_k;
    } else {
        if (!rtgi_finite(age_sample)) {
            return history;
        }
        history.color_karis = taa_karis_fwd(age_sample.rgb, exposure);
    }

    history.age = history.disoccluded ? 1.0 : age_est;
    history.valid = true;
    return history;
}

#endif // INCLUDE_POST_PROCESSING_SCENE_HISTORY

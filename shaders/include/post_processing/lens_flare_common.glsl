#if !defined INCLUDE_POST_PROCESSING_LENS_FLARE_COMMON
#define INCLUDE_POST_PROCESSING_LENS_FLARE_COMMON

// Multi-element 3D Snell ray-traced lens flare in bufferObject.12 (10,496 B).
// 8 sources (0: sun, 1: moon, 2..7: scene lights) x 16 two-bounce ghosts = 128 max.
// composite5_i fits 5x5 Snell bundles to inverse Jacobians; composite5_j evaluates analytically.

const int FLARE_MAX_SOURCES    = 8;
const int FLARE_GHOSTS_PER_SRC = 16;
const int FLARE_MAX_GHOSTS     = 128; // 8 * 16
const int FLARE_GRID           = 5;
const int FLARE_GRID_VERTS     = 25;  // 5 * 5

#ifdef LENS_FLARE_RW
layout(std430, binding = 12) buffer LensFlareBuffer {
#else
layout(std430, binding = 12) readonly buffer LensFlareBuffer {
#endif
    // Source descriptors (8 x 32 B = 256 B)
    // src_dir_vis[s] = (screen_uv.x, screen_uv.y, view_dir.z, visibility_weight)
    vec4 src_dir_vis[FLARE_MAX_SOURCES];
    // src_rgb_ang[s] = (radiance.r, radiance.g, radiance.b, off_axis_rad)
    vec4 src_rgb_ang[FLARE_MAX_SOURCES];

    // Ghost descriptors (128 x 80 B = 10,240 B)
    // ghost_aabb[g]        = (min_u, min_v, max_u, max_v); max_u < min_u -> inactive
    vec4 ghost_aabb[FLARE_MAX_GHOSTS];
    // ghost_center_disp[g] = (center_u, center_v, abbe_disp_u, abbe_disp_v)
    vec4 ghost_center_disp[FLARE_MAX_GHOSTS];
    // ghost_invJ[g]        = (invJ00, invJ01, invJ10, invJ11) mapping d(uv) -> stop_uv
    vec4 ghost_invJ[FLARE_MAX_GHOSTS];
    // ghost_clip[g]        = (barrel_clip_u, barrel_clip_v, barrel_clip_r, caustic_ring)
    vec4 ghost_clip[FLARE_MAX_GHOSTS];
    // ghost_tint[g]        = (airy_rgb.r, airy_rgb.g, airy_rgb.b, edge_softness)
    vec4 ghost_tint[FLARE_MAX_GHOSTS];
} lens_flare;

struct LensSurface {
    float z;       // Axial vertex position (mm, front element at z = 0)
    float R;       // Radius of curvature (mm, 0 = flat/stop, >0 convex to -z, <0 concave)
    float h;       // Clear semi-aperture radius (mm)
    float n_d;     // Refractive index AFTER surface at 587.6nm (1.0 = air)
    float abbe;    // Abbe number V_d of medium AFTER surface (0 = air)
    float coat_mul;// Relative coating thickness multiplier per interface (natural element variety)
    bool  is_stop; // True for the mechanical polygonal iris diaphragm
    bool  cyl_x;   // True for horizontal-power cylindrical anamorphic element
};

// Lens prescriptions: 0=Double-Gauss 50mm, 1=Cooke Speed Panchro 50mm, 2=Anamorphic 2x + Double-Gauss.
int lens_surface_count(uint design) {
    return 9;
}

float lens_sensor_z(uint design) {
    if (design == 1u) return 56.0;
    if (design == 2u) return 62.0;
    return 58.0;
}

float lens_entrance_radius(uint design, float f_stop) {
    return clamp(14.0 / max(f_stop, 1.2), 2.0, 14.0);
}

LensSurface lens_get_surface(uint design, int idx, float f_stop) {
    LensSurface s;
    s.z = 0.0; s.R = 0.0; s.h = 18.0; s.n_d = 1.0; s.abbe = 0.0;
    s.coat_mul = 1.0; s.is_stop = false; s.cyl_x = false;

    if (design == 1u) {
        // Cooke Speed Panchro 50mm f/2 (6-element, stop at 4)
        switch (idx) {
            case 0: s.z =  0.0; s.R =   48.0; s.h = 20.5; s.n_d = 1.620; s.abbe = 60.3; s.coat_mul = 0.92; break;
            case 1: s.z =  4.5; s.R =  175.0; s.h = 19.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.10; break;
            case 2: s.z =  5.5; s.R =   35.0; s.h = 18.0; s.n_d = 1.670; s.abbe = 38.0; s.coat_mul = 0.85; break;
            case 3: s.z = 10.8; s.R =   29.5; s.h = 15.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.16; break;
            case 4: s.z = 15.5; s.R =    0.0; s.h = clamp(11.5 / max(f_stop, 1.4), 1.2, 9.5); s.is_stop = true; break;
            case 5: s.z = 20.5; s.R =  -31.0; s.h = 15.5; s.n_d = 1.640; s.abbe = 34.0; s.coat_mul = 0.95; break;
            case 6: s.z = 26.0; s.R =  -42.0; s.h = 18.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.08; break;
            case 7: s.z = 27.2; s.R =   96.0; s.h = 19.0; s.n_d = 1.620; s.abbe = 60.3; s.coat_mul = 0.90; break;
            default: s.z = 32.0; s.R = -52.0; s.h = 19.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.05; break;
        }
        return s;
    }

    if (design == 2u) {
        // Anamorphic 2x front cylinder + Double-Gauss (9 interfaces, stop at 4)
        switch (idx) {
            case 0: s.z =  0.0; s.R = -110.0; s.h = 27.0; s.n_d = 1.620; s.abbe = 45.0; s.coat_mul = 0.92; s.cyl_x = true; break;
            case 1: s.z =  3.8; s.R =  145.0; s.h = 26.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.09; s.cyl_x = true; break;
            case 2: s.z =  9.0; s.R =   38.0; s.h = 23.0; s.n_d = 1.720; s.abbe = 29.5; s.coat_mul = 1.00; break;
            case 3: s.z = 14.5; s.R =   30.5; s.h = 20.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.88; break;
            case 4: s.z = 19.5; s.R =    0.0; s.h = clamp(12.0 / max(f_stop, 1.4), 1.2, 10.0); s.is_stop = true; break;
            case 5: s.z = 24.8; s.R =  -31.5; s.h = 20.0; s.n_d = 1.650; s.abbe = 33.8; s.coat_mul = 1.12; break;
            case 6: s.z = 30.5; s.R =  -42.0; s.h = 22.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.94; break;
            case 7: s.z = 31.8; s.R =   94.0; s.h = 23.0; s.n_d = 1.690; s.abbe = 54.7; s.coat_mul = 1.06; break;
            default: s.z = 36.8; s.R = -50.0; s.h = 23.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 0.97; break;
        }
        return s;
    }

    // Double-Gauss 50mm f/1.4 (stop at 4)
    switch (idx) {
        case 0: s.z =  0.0; s.R =   44.0; s.h = 21.0; s.n_d = 1.670; s.abbe = 47.0; s.coat_mul = 0.92; break;
        case 1: s.z =  4.8; s.R =  145.0; s.h = 20.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.10; break;
        case 2: s.z =  5.8; s.R =   33.0; s.h = 18.5; s.n_d = 1.720; s.abbe = 29.5; s.coat_mul = 0.86; break;
        case 3: s.z = 11.2; s.R =   27.5; s.h = 15.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.16; break;
        case 4: s.z = 16.0; s.R =    0.0; s.h = clamp(12.0 / max(f_stop, 1.2), 1.2, 10.0); s.is_stop = true; break;
        case 5: s.z = 21.2; s.R =  -28.5; s.h = 15.5; s.n_d = 1.650; s.abbe = 33.8; s.coat_mul = 0.95; break;
        case 6: s.z = 27.0; s.R =  -39.0; s.h = 18.5; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.08; break;
        case 7: s.z = 28.2; s.R =   88.0; s.h = 19.5; s.n_d = 1.690; s.abbe = 54.7; s.coat_mul = 0.90; break;
        default: s.z = 33.2; s.R = -48.0; s.h = 20.0; s.n_d = 1.000; s.abbe =  0.0; s.coat_mul = 1.04; break;
    }
    return s;
}

// Selected 2-bounce reflection pairs (b1 > b2, stop at 4).
ivec2 lens_get_ghost_pair(uint design, int g) {
    if (design == 2u) {
        // Anamorphic Front-Cylinder (0,1 = cylinder) + Double-Gauss (stop=4)
        switch (g) {
            case  0: return ivec2(1, 0); // Front cylinder pair
            case  1: return ivec2(3, 2);
            case  2: return ivec2(6, 5);
            case  3: return ivec2(8, 6);
            case  4: return ivec2(8, 5);
            case  5: return ivec2(8, 2);
            case  6: return ivec2(8, 3);
            case  7: return ivec2(6, 2);
            case  8: return ivec2(6, 1);
            case  9: return ivec2(2, 1);
            case 10: return ivec2(2, 0);
            case 11: return ivec2(8, 0);
            case 12: return ivec2(6, 3);
            case 13: return ivec2(5, 1);
            case 14: return ivec2(7, 6);
            default: return ivec2(8, 1);
        }
    }
    // Double-Gauss and Cooke Speed Panchro pairs
    switch (g) {
        case  0: return ivec2(3, 2);
        case  1: return ivec2(6, 5);
        case  2: return ivec2(8, 0);
        case  3: return ivec2(2, 0);
        case  4: return ivec2(3, 0);
        case  5: return ivec2(8, 6);
        case  6: return ivec2(8, 5);
        case  7: return ivec2(8, 2);
        case  8: return ivec2(8, 3);
        case  9: return ivec2(2, 1);
        case 10: return ivec2(3, 1);
        case 11: return ivec2(6, 0);
        case 12: return ivec2(6, 2);
        case 13: return ivec2(6, 3);
        case 14: return ivec2(6, 1);
        default: return ivec2(7, 6);
    }
}

// Cauchy chromatic glass refractive index n(lambda_nm) from (n_d, Abbe V_d)
float lens_glass_ior(float n_d, float abbe, float lambda_nm) {
    if (n_d <= 1.001 || abbe <= 1.0) {
        return 1.0;
    }
    // Exact d-line (587.6nm) dispersion slope scaled by Abbe V_d
    float ratio = (587.6 * 587.6) / (lambda_nm * lambda_nm);
    return n_d + ((n_d - 1.0) / abbe) * (ratio - 1.0) * 0.58;
}

// MgF2 single-layer Airy reflectance (reduces to unpolarized Fresnel when d_nm < 10).
float lens_thin_film_reflectance(
    float n0,
    float n2,
    float cos_i,
    float lambda_nm,
    float d_nm
) {
    float ci = clamp(abs(cos_i), 0.05, 1.0);
    float sin2_i = max0(1.0 - ci * ci);

    if (d_nm < 10.0) {
        // Unpolarized Fresnel for uncoated glass
        float eta = n0 / max(n2, 1.0);
        float sin2_t = eta * eta * sin2_i;
        if (sin2_t >= 1.0) return 1.0;
        float ct = sqrt(max0(1.0 - sin2_t));
        float rs = (n0 * ci - n2 * ct) / max(n0 * ci + n2 * ct, 1e-5);
        float rp = (n2 * ci - n0 * ct) / max(n2 * ci + n0 * ct, 1e-5);
        return clamp01(0.5 * (rs * rs + rp * rp));
    }

    // Single-layer MgF2 anti-reflective coating (n_c = 1.38)
    const float n1 = 1.38;
    float sin2_1 = (n0 / n1) * (n0 / n1) * sin2_i;
    float sin2_2 = (n0 / max(n2, 1.0)) * (n0 / max(n2, 1.0)) * sin2_i;
    if (sin2_1 >= 0.999 || sin2_2 >= 0.999) {
        return 0.65;
    }
    float c1 = sqrt(1.0 - sin2_1);
    float c2 = sqrt(1.0 - sin2_2);

    // Effective angle-dependent Fresnel amplitudes at n0->n1 and n1->n2
    float r1s = (n0 * ci - n1 * c1) / max(n0 * ci + n1 * c1, 1e-5);
    float r1p = (n1 * ci - n0 * c1) / max(n1 * ci + n0 * c1, 1e-5);
    float r2s = (n1 * c1 - n2 * c2) / max(n1 * c1 + n2 * c2, 1e-5);
    float r2p = (n2 * c1 - n1 * c2) / max(n2 * c1 + n1 * c2, 1e-5);

    // Optical path phase shift delta = (4 * pi / lambda) * n1 * d * cos(theta_1)
    float delta = (4.0 * pi / lambda_nm) * n1 * d_nm * c1;
    float cos_d = cos(delta);

    float r1s2 = r1s * r1s; float r2s2 = r2s * r2s;
    float Rs = (r1s2 + r2s2 + 2.0 * r1s * r2s * cos_d) / max(1.0 + r1s2 * r2s2 + 2.0 * r1s * r2s * cos_d, 1e-5);

    float r1p2 = r1p * r1p; float r2p2 = r2p * r2p;
    float Rp = (r1p2 + r2p2 + 2.0 * r1p * r2p * cos_d) / max(1.0 + r1p2 * r2p2 + 2.0 * r1p * r2p * cos_d, 1e-5);

    return clamp01(0.5 * (Rs + Rp));
}

// Evaluate RGB Airy reflectance at an optical interface for R=635nm, G=545nm, B=455nm
vec3 lens_thin_film_rgb(
    float n0_d, float abbe0,
    float n2_d, float abbe2,
    float cos_i,
    float d_nm
) {
    float rr = lens_thin_film_reflectance(lens_glass_ior(n0_d, abbe0, 635.0), lens_glass_ior(n2_d, abbe2, 635.0), cos_i, 635.0, d_nm);
    float rg = lens_thin_film_reflectance(lens_glass_ior(n0_d, abbe0, 545.0), lens_glass_ior(n2_d, abbe2, 545.0), cos_i, 545.0, d_nm);
    float rb = lens_thin_film_reflectance(lens_glass_ior(n0_d, abbe0, 455.0), lens_glass_ior(n2_d, abbe2, 455.0), cos_i, 455.0, d_nm);
    return vec3(rr, rg, rb);
}

#endif // INCLUDE_POST_PROCESSING_LENS_FLARE_COMMON

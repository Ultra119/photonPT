#if !defined INCLUDE_UTILITY_GEOMETRY
#define INCLUDE_UTILITY_GEOMETRY

#include "/include/utility/fast_math.glsl"

// Construct orthonormal basis around normal (Duff et al.)
mat3 build_orthonormal_basis(vec3 n) {
    float sign_z = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (sign_z + n.z);
    float b = n.x * n.y * a;
    vec3 b1 = vec3(1.0 + sign_z * n.x * n.x * a, sign_z * b, -sign_z * n.x);
    vec3 b2 = vec3(b, sign_z + n.y * n.y * a, -n.y);
    return mat3(b1, b2, n);
}

// Sphere/AABB intersection methods from https://www.scratchapixel.com

// Returns +-1
vec3 sign_non_zero(vec3 v) {
    return vec3(
        v.x >= 0.0 ? 1.0 : -1.0,
        v.y >= 0.0 ? 1.0 : -1.0,
        v.z >= 0.0 ? 1.0 : -1.0
    );
}

// Precision-preserving sphere intersection (Eric Haines / Ray Tracing Gems +
// Citardauq root formula): avoids catastrophic R^2 - R^2 and -b + sqrt(disc)
// cancellation at planetary radii (~6.37e6 m).
vec2 intersect_sphere(float mu, float r, float sphere_radius) {
    float perp = r * sqrt(max0(1.0 - mu * mu));
    float discriminant = (sphere_radius - perp) * (sphere_radius + perp);

    if (discriminant < 0.0) {
        return vec2(-1.0);
    }

    float b = r * mu;
    float s = sqrt(discriminant);
    float q = b >= 0.0 ? (-b - s) : (-b + s);
    if (abs(q) < eps) {
        return vec2(-s, s);
    }
    float c = (r - sphere_radius) * (r + sphere_radius);
    float t0 = q;
    float t1 = c / q;
    return t0 < t1 ? vec2(t0, t1) : vec2(t1, t0);
}

vec2 intersect_sphere(vec3 ray_origin, vec3 ray_dir, float sphere_radius) {
    float b = dot(ray_origin, ray_dir);
    vec3 closest = ray_origin - b * ray_dir;
    float c_len = length(closest);
    float discriminant = (sphere_radius - c_len) * (sphere_radius + c_len);

    if (discriminant < 0.0) {
        return vec2(-1.0);
    }

    float s = sqrt(discriminant);
    float q = b >= 0.0 ? (-b - s) : (-b + s);
    if (abs(q) < eps) {
        return vec2(-s, s);
    }
    float r_o = length(ray_origin);
    float c = (r_o - sphere_radius) * (r_o + sphere_radius);
    float t0 = q;
    float t1 = c / q;
    return t0 < t1 ? vec2(t0, t1) : vec2(t1, t0);
}

vec2 intersect_spherical_shell(
    float mu,
    float r,
    float inner_sphere_radius,
    float outer_sphere_radius
) {
    vec2 inner_sphere_dists = intersect_sphere(mu, r, inner_sphere_radius);
    vec2 outer_sphere_dists = intersect_sphere(mu, r, outer_sphere_radius);

    bool inner_sphere_intersected = inner_sphere_dists.y >= 0.0;
    bool outer_sphere_intersected = outer_sphere_dists.y >= 0.0;

    if (!outer_sphere_intersected) {
        return vec2(-1.0);
    }

    vec2 dists;
    dists.x = inner_sphere_intersected && inner_sphere_dists.x < 0.0
        ? inner_sphere_dists.y
        : max0(outer_sphere_dists.x);
    dists.y = inner_sphere_intersected && inner_sphere_dists.x > 0.0
        ? inner_sphere_dists.x
        : outer_sphere_dists.y;

    return dists;
}

vec2 intersect_spherical_shell(
    vec3 ray_origin,
    vec3 ray_dir,
    float inner_sphere_radius,
    float outer_sphere_radius
) {
    vec2 inner_sphere_dists
        = intersect_sphere(ray_origin, ray_dir, inner_sphere_radius);
    vec2 outer_sphere_dists
        = intersect_sphere(ray_origin, ray_dir, outer_sphere_radius);

    bool inner_sphere_intersected = inner_sphere_dists.y >= 0.0;
    bool outer_sphere_intersected = outer_sphere_dists.y >= 0.0;

    if (!outer_sphere_intersected) {
        return vec2(-1.0);
    }

    vec2 dists;
    dists.x = inner_sphere_intersected && inner_sphere_dists.x < 0.0
        ? inner_sphere_dists.y
        : max0(outer_sphere_dists.x);
    dists.y = inner_sphere_intersected && inner_sphere_dists.x > 0.0
        ? inner_sphere_dists.x
        : outer_sphere_dists.y;

    return dists;
}

vec2 intersect_cylindrical_shell(
    vec3 ray_origin,
    vec3 ray_dir,
    float inner_cylinder_radius,
    float outer_cylinder_radius
) {
    float len_o = length(ray_origin.xz);
    float rlen_d = rcp_length(ray_dir.xz);

    float t1 = (inner_cylinder_radius - len_o) * rlen_d;
    float t2 = (outer_cylinder_radius - len_o) * rlen_d;

    return vec2(t1, t2);
}

#endif // INCLUDE_UTILITY_GEOMETRY

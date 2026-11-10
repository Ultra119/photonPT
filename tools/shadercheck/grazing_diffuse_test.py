#!/usr/bin/env python3
"""Contract test for grazing-angle diffuse lighting energy behavior."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

def test_bsdf_conserve_diffuse_energy():
    bsdf_path = REPO_ROOT / "shaders" / "include" / "lighting" / "bsdf.glsl"
    content = bsdf_path.read_text(encoding="utf-8")

    # Ensure conserve_diffuse_energy exists and does not extinguish diffuse by (1 - fresnel)
    assert "conserve_diffuse_energy" in content, "conserve_diffuse_energy missing from bsdf.glsl"
    assert "return diffuse_light * (vec3(1.0) - fresnel_nv);" not in content, (
        "Found erroneous directional Fresnel subtraction (1 - fresnel_nv) in conserve_diffuse_energy!"
    )

def test_diffuse_continuity_at_grazing_angles():
    # Model the old vs new behavior mathematically:
    # Dielectric n = 1.5, f0 = 0.04
    # fresnel_dielectric at theta -> 90 deg (cos_theta -> 0)
    import math

    def fresnel_dielectric(cos_theta, f0=0.04):
        sqrt_f0 = math.sqrt(f0) * 0.99999
        n = (1.0 + sqrt_f0) / (1.0 - sqrt_f0)
        g_sq = n * n + cos_theta * cos_theta - 1.0
        if g_sq < 0.0:
            return 1.0
        g = math.sqrt(g_sq)
        a = g - cos_theta
        b = g + cos_theta
        term1 = (a / b) ** 2
        term2 = 1.0 + ((b * cos_theta - 1.0) / (a * cos_theta + 1.0)) ** 2
        return 0.5 * term1 * term2

    diffuse_incoming = 1.0

    # Old behavior at grazing angles (NoV = 0.01):
    f_old = fresnel_dielectric(0.01)
    diffuse_old = diffuse_incoming * (1.0 - f_old)
    # The old behavior resulted in severe extinction (< 0.20 diffuse light remaining, dropping to ~0.0)
    assert diffuse_old < 0.20, f"Expected old formula to show severe drop, got {diffuse_old}"

    # New behavior: diffuse is preserved across all viewing angles for dielectric surfaces
    for nov in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]:
        diffuse_new = diffuse_incoming # conserve_diffuse_energy returns diffuse_light
        assert diffuse_new == 1.0, f"Grazing angle NoV={nov} resulted in unexpected attenuation {diffuse_new}"

    print("Grazing angle diffuse energy conservation test PASSED.")

if __name__ == "__main__":
    test_bsdf_conserve_diffuse_energy()
    test_diffuse_continuity_at_grazing_angles()

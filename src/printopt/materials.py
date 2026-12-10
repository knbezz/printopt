"""Material data: the manufacturer's data sheet, and the numbers the strength check uses for
parts as printed, from an independent test (see NOTES.md). Comments say which values are
assumed."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    """A printed material.

    The data sheet's values come along the layers (XY) and across them (Z), measured on its own
    test bars. The `printed_*` values are for parts as they come off the printer: those are the
    ones the analysis uses.

    Units: density g/cm^3, moduli and strengths MPa, elongation %, impact kJ/m^2.
    """

    name: str
    density: float
    modulus_xy: float
    modulus_z: float
    tensile_xy: float
    tensile_z: float
    elongation_xy: float
    elongation_z: float
    bending_strength_xy: float
    bending_strength_z: float
    impact_xy: float
    impact_z: float
    heat_deflection_c: float
    max_overhang_deg: float
    max_bridge_mm: float       # the longest span it prints in mid-air between two walls
    source: str
    printed_modulus: float     # stiffness as printed: the same along and across the layers
    printed_along: float       # tensile strength along the layers, as printed
    printed_apart: float       # tensile strength across them (layers pulled apart), as printed
    printed_source: str
    poisson: float = 0.35      # assumed, typical for PLA; not on the sheet

    @property
    def modulus(self) -> float:
        """Stiffness for the analysis, MPa: the same in every direction."""
        return self.printed_modulus

    @property
    def strength_along(self) -> float:
        """Tensile strength along the layers, MPa."""
        return self.printed_along

    @property
    def strength_apart(self) -> float:
        """Strength against pulling the layers apart, MPa."""
        return self.printed_apart

    @property
    def strength_sliding(self) -> float:
        """Strength against layers sliding over each other (interlayer shear), MPa.
        No open test measures it: estimated from the pull-apart strength the way von Mises
        relates shear to tension (divide by the square root of 3)."""
        return self.strength_apart / math.sqrt(3)


# Data sheet: Bambu Lab, "PLA Basic Technical Data Sheet V2.0". Its test bars were printed at
# 220 C nozzle, 200 mm/s, 100% infill, then annealed and dried at 55 C for 8 h.
# As printed: Chavez, Nevarez, Baez Avila and Drach (New Mexico State University), "Mechanical
# Performance and Internal Porosity of 3D Printed PLA Across Varying Parameters", Solid Freeform
# Fabrication Symposium 2025. PLA Basic on a P1S with Bambu Studio's defaults (0.20 mm layers,
# 0.42 mm lines, 220 C nozzle), 100% infill, not annealed. ASTM D638 bars, five each way: flat
# 34.1 MPa (yield) and 2336 MPa stiff, upright 29.8 MPa (broke between layers) and 2354 MPa.
PLA_BASIC = Material(
    name="Bambu PLA Basic",
    density=1.24,
    modulus_xy=2680,
    modulus_z=2160,
    tensile_xy=39,
    tensile_z=35,
    elongation_xy=12.2,
    elongation_z=7.5,
    bending_strength_xy=76,
    bending_strength_z=68,
    impact_xy=26.6,
    impact_z=13.8,
    heat_deflection_c=54,
    max_overhang_deg=55,
    max_bridge_mm=30,
    source="Bambu Lab PLA Basic Technical Data Sheet V2.0",
    printed_modulus=2340,
    printed_along=34,
    printed_apart=30,
    printed_source="Chavez et al., Solid Freeform Fabrication Symposium 2025 (PLA Basic on a P1S)",
)

# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The size classes and tuning of the Ginoux dust emission scheme in GOCART2G.

Fortran reference: MPAS-GOCART2G
  DU2G_instance.F90     all bin parameters (radii, densities, source_fraction)
https://github.com/PACE-DAAQ/MPAS-GOCART2G
"""

from .types import DustSource, SizeClass

# Bin parameters — source: DU2G_instance.F90
#
# Effective particle radius per bin [m]
# Source: DU2G_instance.F90, L26  particle_radius_microns = (0.73,1.4,2.4,4.5,8.0)
#
# Bin radius boundaries [m]
# Source: DU2G_instance.F90, L28-30
#
# Per-bin scaling factor [-]
# Source: DU2G_instance.F90, L43  source_fraction = (0.1,0.25,0.25,0.25,0.25)
# Note: sums to 1.1, not 1.0. In GOCART2G, sfra is not used inside the
# emission formula itself — per-bin variation comes from du_src + ipoint.
# These reproduce the Fortran values exactly as a reference baseline.
#
# (QUACS: the particle bulk density per bin, particle_density =
# (2500,2650,2650,2650,2650) in DU2G_instance.F90, L33, is not part of the size classes.
# The scheme uses the density of the dust that the aerosol has in each size class.)
_SIZE_CLASSES = (
    SizeClass(0.1e-6, 1.0e-6, effective_radius=0.73e-6, source_fraction=0.1),
    SizeClass(1.0e-6, 1.8e-6, effective_radius=1.4e-6, source_fraction=0.25),
    SizeClass(1.8e-6, 3.0e-6, effective_radius=2.4e-6, source_fraction=0.25),
    SizeClass(3.0e-6, 6.0e-6, effective_radius=4.5e-6, source_fraction=0.25),
    SizeClass(6.0e-6, 10.0e-6, effective_radius=8.0e-6, source_fraction=0.25),
)

# Empirical scaling constant
# Source: DU2G_instance.F90, L42
#   Ch_DU = (0.3, 0.3, 0.11, 0.11, 0.11, 0.088) for resolutions a-f.
# This uses the coarsest-resolution value as a conservative standalone default.
#
# (QUACS: GOCART2G multiplies Ch_DU by 1.0e-9 before it is used: in GEOS-ESM/GOCART,
# `self%Ch_DU = self%Ch_DU * 1.0e-9` in DU2G_GridCompMod.F90, and in MPAS-GOCART2G,
# `self%Ch_DU = 0.65e-09`. The original Python implementation of this scheme used 0.088
# without the factor, which gives fluxes of several kg m-2 s-1.)
_EMISSION_COEFFICIENT = 0.088e-9

GOCART2G = DustSource(_SIZE_CLASSES, _EMISSION_COEFFICIENT)

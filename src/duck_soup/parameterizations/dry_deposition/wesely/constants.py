# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Constants used in the Wesely dry deposition parameterization.

NOTE: At least some of these could become shared across the parameterization set.
"""

WATER_KG_MOL = 0.018  # molecular weight of water, which diffusivities are relative to
LARGE = 1.0e36  # a resistance that lets nothing through [s m-1]
VONKAR = 0.4  # von Karman constant
GRAV = 9.80665  # m s-2
R_DRY = 287.04  # gas constant of dry air [J kg-1 K-1]
RIC = 0.2  # critical Richardson number
ROVCP = R_DRY / 1004.0
P00 = 1.0e5  # reference pressure [Pa]
TMELT = 273.15  # K

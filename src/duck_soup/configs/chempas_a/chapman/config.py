# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""CheMPAS configuration for simplified Chapman chemistry with Wesely dry deposition,
using MICM."""

from duck_soup.configs.chempas_a.chapman.mechanism import (
    TRACKED_SPECIES_VARS,
    chapman,
    initial_composition,
    photo_bomb,
    wesely,
)
from duck_soup.configs.chempas_a.chapman.mpas import MAPPING, tracers

# The parameterizations to run at each CheMPAS hook, in order.
hooks = {
    "initial_conditions": [initial_composition],
    "before_dynamics": [photo_bomb, wesely, chapman],
}

# How MPAS provides the variables that the parameterizations use
mapping = {**MAPPING, **tracers(TRACKED_SPECIES_VARS)}

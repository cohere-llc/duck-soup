# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Helper functions for the Ginoux dust emission parameterization

These functions validate the configuration and prepare data for use in the
Ginoux parameterization.
"""

import math
from types import SimpleNamespace

import numpy as np

from duck_soup.common import variables

from .types import DustSource

# The variables that the scheme reads
INPUTS = (
    variables.wind_speed_10m,
    variables.soil_wetness,
    variables.is_land,
    variables.lake_fraction,
    variables.dust_source_erodibility,
    variables.air_mass_density,
    variables.layer_thickness,
    variables.time_step,
)


def validate(source: DustSource) -> None:
    """Raises a `ValueError` that lists everything that is wrong with `source`.

    The validation checks that:
    - there is at least one size class
    - the radii of each size class are positive, and in order
    - the scaling factors are not negative
    """
    problems: list[str] = []
    if not source.size_classes:
        problems.append("`size_classes` must have at least one size class")
    for index, size_class in enumerate(source.size_classes):
        label = f"size class {index}"
        if not 0.0 < size_class.min_radius < size_class.max_radius < math.inf:
            problems.append(
                f"{label}: needs radii with 0 < `min_radius` < `max_radius`"
            )
        if not 0.0 < size_class.effective_radius < math.inf:
            problems.append(f"{label}: `effective_radius` must be greater than 0")
        if not 0.0 <= size_class.source_fraction < math.inf:
            problems.append(f"{label}: `source_fraction` must not be negative")
    if not 0.0 <= source.emission_coefficient < math.inf:
        problems.append("`emission_coefficient` must not be negative")
    if problems:
        raise ValueError(
            "The Ginoux dust emission scheme cannot be set up:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )


def tables(source: DustSource) -> SimpleNamespace:
    """Returns the arrays that the calculations use, indexed by size class, by the names
    that the calculations use for them."""
    classes = source.size_classes
    return SimpleNamespace(
        radius=np.array([c.effective_radius for c in classes], dtype=np.float64),
        radius_lower=np.array([c.min_radius for c in classes], dtype=np.float64),
        radius_upper=np.array([c.max_radius for c in classes], dtype=np.float64),
        s_p=np.array([c.source_fraction for c in classes], dtype=np.float64),
        C=float(source.emission_coefficient),
    )

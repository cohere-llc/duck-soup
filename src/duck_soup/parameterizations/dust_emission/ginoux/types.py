# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Data types for the Ginoux dust emission scheme.

The scheme emits dust in size classes of its own. They are not the sections or modes of
an aerosol: the aerosol that takes the dust places the particles of each size class in
whichever of its sections and modes hold particles of those radii.

Other size classes or another tuning of the scheme can be used by defining an instance
of `DustSource`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SizeClass:
    """A range of particle radii that dust is emitted in."""

    min_radius: float
    """Smallest radius of the particles [m]"""

    max_radius: float
    """Largest radius of the particles [m]"""

    effective_radius: float
    """Effective particle radius [m]

    The dry-soil threshold wind speed of the size class is calculated for a particle of
    this radius.
    """

    source_fraction: float
    """Scaling factor of the emission flux of the size class [-] (`s_p`)

    This is a per-bin scaling factor, not strictly a fractional partition: the factors
    of the size classes do not have to add up to 1.
    """


@dataclass(frozen=True)
class DustSource:
    """The size classes that dust is emitted in, and the tuning of the emissions."""

    size_classes: tuple[SizeClass, ...]
    """The size classes, from the smallest particles to the largest"""

    emission_coefficient: float
    """Empirical scaling constant [kg s^2 m^-5] (`C`)

    In GOCART2G this is resolution-dependent. Select the appropriate value for your
    target grid resolution.
    """

# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Wesely scheme for dry deposition.

The enums `Seasons` and `LandCoverTypes` are defined as [FILL IN]

A different set of land-cover types and /or seasons can be used by defining
an instance `LandCoverSet[MyLandCoverTypesEnum, MySeasonsEnum]` populated
with the data for your seasons and land cover types.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, auto


class Seasons(StrEnum):
    """Wesely seasons"""

    SUMMER = auto()
    """Mid-summer with lush vegetation"""

    AUTUMN = auto()
    """Autumn with unharvested crops"""
    
    LATE_AUTUMN = auto()
    """Late autumn after frost, no snow"""
    
    WINTER = auto()
    """Winter, snow on ground, subfreezing"""
    
    SPRING = auto()
    """Transitional spring with partially green short annuals"""


class LandCoverTypes(StrEnum):
    """Wesely land cover types"""

    URBAN = auto()
    """Urban land"""

    AGRICULTURAL = auto()
    """Agricultural land"""

    RANGE = auto()
    """Range land"""

    DECIDUOUS = auto()
    """Deciduous forest"""

    CONIFEROUS = auto()
    """Coniferous forest"""

    MIXED_FOREST = auto()
    """Mixed forest including wetland"""

    WATER = auto()
    """Water (salt and fresh)"""

    BARREN = auto()
    """Barren land, mostly desert"""

    WETLAND = auto()
    """Non-forested wetland"""

    MIXED_RANGE = auto()
    """Mixed agricultural and range land"""

    ROCKY = auto()
    """Rocky open areas with low growing shrubs"""


@dataclass(frozen=True)
class SeasonalValues[SNS=Seasons, T=float]:
    """Values of a property for each season."""

    value: dict[SNS, T]


class Reference(StrEnum):
    """Marks a species as one of the two gases that the reference tables of a
    `LandCoverSet` were measured for.
    """

    SOLUBLE = auto()
    """The gas of the `*_solube` tables (SO2 in the Wesely scheme)"""

    REACTIVE = auto()
    """The gas of the `*_reactive` tables (O3 in the Wesely scheme)"""


@dataclass(frozen=True)
class WetLeaf:
    """Resistance of the leaves of the upper canopy to a reference gas when they are
    wet, and the surface is above freezing. [s/m]

    With `dry_leaf_pathway`, the gas is also taken up as on a dry leaf, at a third of
    the rate: `1 / (1 / limit + 1 / (3 * upper_canopy_leaf_resistance))`. Without it,
    the resistance is `limit`.
    """

    limit: float
    dry_leaf_pathway: bool = True


@dataclass(frozen=True)
class SoilUptake[LCT = LandCoverTypes, SNS = Seasons]:
    """Uptake by soil microbes, in place of the ground surface resistance.
    
    Species like H2 and CO are deposited almost entirely by soil microbial
    consumption. This is different from the resistance framework used for other
    gases. The deposition rate depends on soil moisture in a non-linear way:
        Too dry -> no microbes active.
        Too wet -> oxygen limited. 
    The quadratic formula:
    ```
    dv_soil = h2_c[lt] + soilw * (h2_b[lt] + soilw * h2_a[lt])
    ```
    is a polynomial fit to measured soil uptake vs soil moisture.
    """

    coefficients: dict[LCT, tuple[float, float, float]]
    """Polynomial coefficients (`a`, `b`, `c`) for each land cover type"""

    resistance_factor: float = 1.0
    """Scales the resistance of the soil to this gas"""

    log_soil_moisture: frozenset[LCT] = frozenset()
    """Land cover types whose polynomial is in the logarithm of the soil moisture"""

    inactive_seasons: frozenset[SNS] = frozenset()
    """Seasons in which the soil takes up none of the gas"""


@dataclass(frozen=True)
class LamarqueUptake[LCT = LandCoverTypes, SNS = Seasons]:
    """Empirical stomatal uptake, in place of the stomatal and mesophyll resistances.
    
    Lamarque empirical update coefficients (`c0`, `k`) are used to apply the
    J.F. Lamarque (JFL) modification in the CAM code for uptake, based on empirical
    observations.

    PAN (peroxyacetyl nitrate) has very low solubility (H* ~ 2.9 M/atm) AND
    low reactivity (f0 = 0.1). The standard Wesely formula gives unrealistically
    high Rc. But measurements show PAN does deposit, particularly on moist vegetated
    surfaces. The special exponential saturation formula is:
    ```
    Rsmx = 1 / (c0 * (1 - exp(-k * dewm * rs * drat * 1e-2)))
    ```
    At high stomatal resistance, PAN deposition reaches a maximum set by `c0`. 
    The `k` parameter controls how fast it saturates. This is purely empirical,
    fitted to match observations.
    """

    coefficients: dict[LCT, tuple[float, float]]
    """Coefficients (`c0`, `k`) for each land cover type"""

    inactive_seasons: frozenset[SNS] = frozenset()
    """Seasons in which the standard formula is used"""


@dataclass(frozen=True)
class Species[LCT=LandCoverTypes, SNS=Seasons]:
    """Properties of a chemical species for the Wesely scheme.

    The scheme also uses these properties of the definition of the species:
    * `molecular_weight_kg_mol` [kg mol-1]
    * `effective_Henrys_Law_Constant`: a function of the surface temperature [K]
      that returns [M atm-1].
    """

    reactivity: float
    """Reactivity factor (0-1) [dimensionless].
    
    How chemically reactive the gas is, specifically toward biological surfaces.
    1 = highly reactive (e.g., O3)
    """

    mesophyll_resistance: bool = True
    """This flag should be set to `False` for the two reference gases
    (SO2 and O3 in Wesely).
    """

    reference: Reference | None = None
    """Flag indicating this species is one of the two reference species.
    
    Define exactly two species with one of each of:
    * `Reference.SOLUBLE`
    * `Reference.REACTIVE`
    """

    dew: WetLeaf | None = None
    """Wet leaf resistance of reference gases for dew (no rain).
    
    Define only for the two reference gases.
    """

    rain: WetLeaf | None = None
    """Wet leaf resistance of reference gases for rain.
    
    Define only for the two reference gases.
    """

    wet_leaf_overrides: dict[LCT, float] | None = None
    """Fixed wet-leaf resistance overrides [s/m]"""
    
    soil_uptake: SoilUptake[LCT, SNS] | None = None
    """Parameters for uptake by soil microbes."""

    lamarque_uptake: LamarqueUptake[LCT, SNS] | None = None
    """Lamarque uptake parameters for PAN."""

    velocity_factor: float = 1.0
    """Tuning parameter for correcting known scheme bias."""


@dataclass(frozen=True)
class LandCoverSet[LCT=LandCoverTypes, SNS=Seasons]:
    """Physical properties of the Wesely scheme for a collection of land cover
    types"""

    minimum_stomatal_resistance: dict[LCT, SeasonalValues[SNS]]
    """Minimum stomatal resistence [s/m]
    
    The resistance to gas diffusion through leaf pores (stomata) when they are
    maximally open (sunny, warm summer day). When they close (night, winter,
    drought), resistance shoots up to near-infinite. Depends on both what kind
    of vegetation it is AND what season it is.
    """
    
    upper_canopy_leaf_resistance: dict[LCT, SeasonalValues[SNS]]
    """Resistance of leaves in the upper canopy. [s/m]
    
    The resistance to gas uptake through the outer surface of leaves (cuticle)
    not through stomata, but through the waxy leaf coating. In autumn/winter,
    this value increases dramatically (leaves fall, cuticle dries out)
    so values go from 2000 to 9000 or 1e36.
    """

    canopy_aerodynamic_resistance: dict[LCT, SeasonalValues[SNS]]
    """ Aerodynamic resistance to lower canopy [s/m]
    
    Once a gas molecule makes it down through the turbulent air above the canopy (Ra)
    and through the quasi-laminar layer (Rb), it still has to diffuse through the canopy
    air space to reach the lower canopy surfaces and ground.
    
    This resistance is large for dense forests and zero for water and desert because
    there's no canopy. This resistance doesn't depend much on season, canopy
    aerodynamics are controlled by canopy structure (height, density) not by leaf
    phenology.
    """

    roughness_length: dict[LCT, SeasonalValues[SNS]]
    """Roughness length [m]
    
    The aerodynamic roughness length [m], the height at which wind speed
    theoretically goes to zero due to surface friction. It characterizes how
    rough the surface is. Roughness order:
        forest > agricultural >  desert > water 
    It also changes with season: Crops grow in summer and harvested in fall
    and frozen/bare in winter
    Roughness length feeds directly into the aerodynamic resistance calculation:
    rougher surfaces (large z0) create more turbulence -> lower Ra ->
    faster deposition.
    """

    ground_resistance_soluble: dict[LCT, SeasonalValues[SNS]]
    """Ground surface resistance for the soluble reference species.

    The ground surface resistance depends on the chemical nature of the gas. The
    ground absorbs SO2 and O3 through different mechanisms:
      - SO2 dissolves in soil water (acid rain chemistry)
      - O3 reacts with soil organic matter
    Wesely defined one table refrence for SO2 and one for O3. For any other gas,
    you interpolate between these two extremes using Henry's Law (H*) and
    reactivity (f0), as:
    ```
        Rgs_gas = cts + 1 / (H* / (1e5 * rgss) + f0 / rgso)
    ```
    """
    
    ground_resistance_reactive: dict[LCT, SeasonalValues[SNS]]
    """Ground surface resistance for the reactive reference species.
    
    The ground surface resistance depends on the chemical nature of the gas. The
    ground absorbs SO2 and O3 through different mechanisms:
      - SO2 dissolves in soil water (acid rain chemistry)
      - O3 reacts with soil organic matter
    Wesely defined one table refrence for SO2 and one for O3. For any other gas,
    you interpolate between these two extremes using Henry's Law (H*) and
    reactivity (f0), as:
    ```
        Rgs_gas = cts + 1 / (H* / (1e5 * rgss) + f0 / rgso)
    ```
    """

    lower_canopy_resistance_soluble: dict[LCT, SeasonalValues[SNS]]
    """Lower canopy resistance for the soluble reference species [s/m]"""

    lower_canopy_resistance_reactive: dict[LCT, SeasonalValues[SNS]]
    """Lower canopy resistance for the reactive reference species [s/m]"""

    open_water: frozenset[LCT]

    season_by_month: dict[int, SNS]
    """Dictionary mapping months (1-12) to Northern Hemisphere `Seasons`.
    
    Southern Hemisphere seasons are estimated as offset by 6 months.
    """

    snow_season: SNS | None = None
    """Defines the snowy `Season` (`Season.WINTER` in Wesely)."""

    snow_depth_threshold: float = 0.01
    """Minimum snow depth to consider a surface snowy [m]."""

# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Helper functions for the Wesely dry deposition parameterization

These functions validate the configuration and prepare data for use in the
Wesely parameterization.
"""

import inspect
import math
from collections.abc import Mapping
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
from quacs.variables import Definition, is_definition

from duck_soup.common import variables

from .constants import WATER_KG_MOL
from .types import LandCoverSet, Reference, Species

# The tables of a `LandCoverSet` with a value for each land cover type and season, by the
# names that the calculations use for them.
_SEASONAL = {
    "ri": "minimum_stomatal_resistance",
    "rlu": "upper_canopy_leaf_resistance",
    "rac": "canopy_aerodynamic_resistance",
    "z0": "roughness_length",
    "rgss": "ground_resistance_soluble",
    "rgso": "ground_resistance_reactive",
    "rcls": "lower_canopy_resistance_soluble",
    "rclo": "lower_canopy_resistance_reactive",
}

# The variables that the scheme reads
INPUTS = (
    variables.air_temperature,
    variables.air_pressure,
    variables.wind_speed,
    variables.specific_humidity,
    variables.layer_thickness,
    variables.surface_temperature,
    variables.surface_pressure,
    variables.surface_downward_shortwave_flux,
    variables.snow_depth,
    variables.soil_moisture,
    variables.precipitation_rate,
    variables.land_cover,
    variables.latitude,
    variables.month,
)


def depositing_species(module: ModuleType) -> list[Definition]:
    """Returns the variable definitions in `module` that have a `wesely` property."""
    return [
        d for _, d in inspect.getmembers(module, is_definition) if hasattr(d, "wesely")
    ]


def loss_rate_name(species: Definition) -> str:
    """Returns the name of the variable for the dry deposition loss rate of a species.

    This is MICM's name for the rate of a first-order loss reaction called
    `dry_deposition_<species>`.
    """
    return f"LOSS.dry_deposition_{species.name}"


def _seasons(land_cover: LandCoverSet[Any, Any]) -> list[Any]:
    """Every season of the set that `land_cover` uses, in the order of the tables."""
    return list(type(next(iter(land_cover.season_by_month.values()))))


def validate(
    species: list[Definition],
    land_cover: LandCoverSet[Any, Any],
    categories: Mapping[int, Any],
) -> None:
    """Raises a `ValueError` that lists everything the scheme needs and was not given.

    The validation checks that:
    - each land cover type is associated with a non-negative index
    - each month is mapped to a season
    - species included in the calculations have the required data and functions
    - per-species configurations have valid combinations of optional parameters set
    - seasonal data has a value for every season
    """
    problems: list[str] = []
    if not categories or any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in categories
    ):
        problems.append(
            "`categories` must give a land cover type for category numbers >= 0"
        )
    if set(land_cover.season_by_month) != set(range(1, 13)):
        problems.append("the land cover `season_by_month` needs every month, 1 to 12")
    if problems:
        raise ValueError(_message(problems))

    seasons = _seasons(land_cover)
    covers = set(categories.values())
    for field in _SEASONAL.values():
        table = getattr(land_cover, field)
        for cover in sorted(covers, key=str):
            values = table[cover].value if cover in table else {}
            if missing := [str(season) for season in seasons if season not in values]:
                problems.append(
                    f"the land cover `{field}` has no value for '{cover}' in {missing}"
                )

    names = [definition.name for definition in species]
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        problems.append(f"these species were given more than once: {repeated}")
    for definition in species:
        label = f"species '{definition.name}'"
        wesely = getattr(definition, "wesely", None)
        if not isinstance(wesely, Species):
            problems.append(
                f"{label}: `wesely` must be a wesely `Species`, not {wesely!r}"
            )
            continue
        weight = getattr(definition, "molecular_weight_kg_mol", None)
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or weight <= 0.0
        ):
            problems.append(f"{label}: needs `molecular_weight_kg_mol` > 0 [kg mol-1]")
        henry = getattr(definition, "effective_Henrys_Law_Constant", None)
        if not callable(henry):
            problems.append(
                f"{label}: needs `effective_Henrys_Law_Constant`, a function of the "
                f"surface temperature [K] that returns [M atm-1]"
            )
        else:
            try:
                value = float(henry(298.0))
            except Exception as error:  # noqa: BLE001
                reason = str(error).strip().splitlines()[0]
                problems.append(
                    f"{label}: `effective_Henrys_Law_Constant(298.0)` failed: {reason}"
                )
            else:
                if not (math.isfinite(value) and value > 0.0):
                    problems.append(
                        f"{label}: `effective_Henrys_Law_Constant(298.0)` is {value}"
                    )
        if isinstance(wesely.reactivity, bool) or not 0.0 <= wesely.reactivity <= 1.0:
            problems.append(f"{label}: `reactivity` must be between 0 and 1")
        if wesely.velocity_factor <= 0.0:
            problems.append(f"{label}: `velocity_factor` must be greater than 0")
        if wesely.reference is not None and (wesely.dew is None or wesely.rain is None):
            problems.append(f"{label}: a reference gas needs `dew` and `rain`")
        if wesely.reference is None and (
            wesely.dew is not None
            or wesely.rain is not None
            or wesely.wet_leaf_overrides
        ):
            problems.append(
                f"{label}: `dew`, `rain` and `wet_leaf_overrides` are only used for a "
                f"reference gas. Set `reference`."
            )
        for field, uptake in (
            ("soil_uptake", wesely.soil_uptake),
            ("lamarque_uptake", wesely.lamarque_uptake),
        ):
            if uptake is None:
                continue
            if missing := sorted(
                str(cover) for cover in covers - set(uptake.coefficients)
            ):
                problems.append(f"{label}: `{field}` has no coefficients for {missing}")
    if problems:
        raise ValueError(_message(problems))


def _message(problems: list[str]) -> str:
    return "The Wesely dry deposition scheme cannot be set up:\n" + "\n".join(
        f"  - {problem}" for problem in problems
    )


def tables(
    species: list[Definition],
    land_cover: LandCoverSet[Any, Any],
    categories: Mapping[int, Any],
) -> SimpleNamespace:
    """Returns the arrays that the calculations use.

    The land cover arrays are indexed by the host application's category number, then
    by season. The species arrays are indexed by the position of the species in
    `species`. `known` says which category numbers have an associated land cover type.
    """
    seasons = _seasons(land_cover)
    wesely = [definition.wesely for definition in species]
    ncat, nsea, nspe = max(categories) + 1, len(seasons), len(species)

    def seasonal(table: Mapping[Any, Any]) -> np.ndarray:
        out = np.zeros((ncat, nsea))
        for index, cover in categories.items():
            out[index] = [table[cover].value[season] for season in seasons]
        return out

    def coefficients(uptakes: list[Any], width: int) -> np.ndarray:
        out = np.zeros((nspe, ncat, width))
        for i, uptake in enumerate(uptakes):
            if uptake is not None:
                for index, cover in categories.items():
                    out[i, index] = uptake.coefficients[cover]
        return out

    def active(uptakes: list[Any]) -> np.ndarray:
        return np.array(
            [
                [
                    uptake is not None and season not in uptake.inactive_seasons
                    for season in seasons
                ]
                for uptake in uptakes
            ],
            dtype=np.bool_,
        ).reshape(nspe, nsea)

    soil = [w.soil_uptake for w in wesely]
    lamarque = [w.lamarque_uptake for w in wesely]
    by_month = land_cover.season_by_month
    known = np.zeros(ncat, dtype=np.bool_)
    water = np.zeros(ncat, dtype=np.bool_)
    wet_override = np.full((nspe, ncat), np.nan)
    soil_log = np.zeros((nspe, ncat), dtype=np.bool_)
    for index, cover in categories.items():
        known[index] = True
        water[index] = cover in land_cover.open_water
        for i, w in enumerate(wesely):
            wet_override[i, index] = (w.wet_leaf_overrides or {}).get(cover, np.nan)
            soil_log[i, index] = (
                soil[i] is not None and cover in soil[i].log_soil_moisture
            )

    return SimpleNamespace(
        **{
            name: seasonal(getattr(land_cover, field))
            for name, field in _SEASONAL.items()
        },
        known=known,
        water=water,
        # The season of each month, in the northern and then the southern hemisphere
        season_of=np.array(
            [
                [seasons.index(by_month[month]) for month in range(1, 13)],
                [
                    seasons.index(by_month[(month + 5) % 12 + 1])
                    for month in range(1, 13)
                ],
            ]
        ),
        snow_season=-1
        if land_cover.snow_season is None
        else seasons.index(land_cover.snow_season),
        snow_threshold=float(land_cover.snow_depth_threshold),
        reactivity=np.array([w.reactivity for w in wesely], dtype=np.float64),
        # The diffusivity of water vapor relative to that of the species
        diffusivity=np.sqrt(
            np.array([d.molecular_weight_kg_mol for d in species], dtype=np.float64)
            / WATER_KG_MOL
        ),
        velocity_factor=np.array([w.velocity_factor for w in wesely], dtype=np.float64),
        mesophyll=np.array([w.mesophyll_resistance for w in wesely], dtype=np.bool_),
        reference=np.array(
            [
                {None: 0, Reference.SOLUBLE: 1, Reference.REACTIVE: 2}[w.reference]
                for w in wesely
            ]
        ),
        # For dew and then rain
        wet_limit=np.array(
            [
                [np.nan if leaf is None else leaf.limit for leaf in (w.dew, w.rain)]
                for w in wesely
            ]
        ).reshape(nspe, 2),
        wet_parallel=np.array(
            [
                [leaf is not None and leaf.dry_leaf_pathway for leaf in (w.dew, w.rain)]
                for w in wesely
            ],
            dtype=np.bool_,
        ).reshape(nspe, 2),
        wet_override=wet_override,
        has_soil=np.array([uptake is not None for uptake in soil], dtype=np.bool_),
        soil=coefficients(soil, 3),
        soil_factor=np.array([1.0 if u is None else u.resistance_factor for u in soil]),
        soil_log=soil_log,
        soil_active=active(soil),
        has_lamarque=np.array(
            [uptake is not None for uptake in lamarque], dtype=np.bool_
        ),
        lamarque=coefficients(lamarque, 2),
        lamarque_active=active(lamarque),
    )

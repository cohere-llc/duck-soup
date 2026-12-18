# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Mapping between QUACS parameterization variables and MPAS variables"""

import math
from collections.abc import Iterable

from quacs import Mapped, PerCell, define, element
from quacs.accessors import lower, upper
from quacs.variables import Definition

from duck_soup.common import variables

from . import fields
from .land_cover import BARREN, LAKE
from .soil import POROSITY

GAS_CONSTANT = 8.31446261815324  # J mol-1 K-1
VAPOR_TO_DRY_AIR_GAS_CONSTANT = 461.6 / 287.0  # R_v / R_d, as in MPAS
MM_TO_M = 1.0e-3


def air_temperature(theta_m: float, exner: float, qv: float) -> float:
    return theta_m / (1.0 + VAPOR_TO_DRY_AIR_GAS_CONSTANT * qv) * exner


def air_pressure(pressure_base: float, pressure_p: float) -> float:
    return pressure_base + pressure_p


def air_density(pressure: float, temperature: float) -> float:
    return pressure / (GAS_CONSTANT * temperature)


def dry_air_density(rho_zz: float, zz: float) -> float:
    return rho_zz * zz


def specific_humidity(qv: float) -> float:
    return qv / (1.0 + qv)


def layer_thickness(top: float, bottom: float) -> float:
    return top - bottom


def top_soil_layer(moisture: float) -> float:
    return moisture


def precipitation_rate(grid_scale: float, convective: float, time_step: float) -> float:
    return MM_TO_M * (grid_scale + convective) / time_step


def air_mass_density(dry_air_density: float, qv: float) -> float:
    return dry_air_density * (1.0 + qv)


def soil_wetness(moisture: float, soil_category: int) -> float:
    """The soil moisture as a fraction of what the soil holds when it is saturated."""
    return min(moisture / POROSITY[soil_category], 1.0)


def lake_fraction(land_cover: int) -> float:
    """MPAS has the dominant land cover of a column, so a column is all lake or has
    none."""
    return 1.0 if land_cover == LAKE else 0.0


def dust_source_erodibility(land_cover: int, vegetation_percent: float) -> float:
    """A stand-in for the source function of Ginoux et al. (2001), which MPAS does not
    have: the fraction of barren land that has no vegetation.

    The source function is a static dataset, derived from the topography, that MPAS
    would read with its other static fields.
    """
    if land_cover != BARREN:
        return 0.0
    return min(max(1.0 - 0.01 * vegetation_percent, 0.0), 1.0)


def concentration(
    mixing_ratio: float, dry_air_density: float, molar_mass: float
) -> float:
    return mixing_ratio * dry_air_density / molar_mass


def mixing_ratio(
    concentration: float, mixing_ratio: float, dry_air_density: float, molar_mass: float
) -> float:
    return concentration * molar_mass / dry_air_density


def per_volume(per_mass: float, dry_air_density: float) -> float:
    return per_mass * dry_air_density


def per_mass(per_volume: float, per_mass: float, dry_air_density: float) -> float:
    return per_volume / dry_air_density


MAPPING = {
    # The same property in the same units, under another name
    variables.latitude: "latCell",
    variables.time_step: "config_dt",
    variables.month: "quacs_month",
    variables.surface_temperature: "skintemp",
    variables.surface_downward_shortwave_flux: "swdnb",
    variables.snow_depth: "snowh",
    variables.land_cover: "ivgtyp",
    variables.is_land: "landmask",
    # Calculated from MPAS fields as they are read
    variables.air_temperature: Mapped(
        air_temperature, [fields.theta_m, fields.exner, fields.qv]
    ),
    variables.air_pressure: Mapped(
        air_pressure, [fields.pressure_base, fields.pressure_p]
    ),
    variables.air_density: Mapped(
        air_density, [variables.air_pressure, variables.air_temperature]
    ),
    variables.dry_air_density: Mapped(dry_air_density, [fields.rho_zz, fields.zz]),
    variables.wind_speed: Mapped(
        math.hypot, [fields.uReconstructZonal, fields.uReconstructMeridional]
    ),
    variables.specific_humidity: Mapped(specific_humidity, [fields.qv]),
    variables.layer_thickness: Mapped(
        layer_thickness, [upper(fields.zgrid), lower(fields.zgrid)]
    ),
    variables.soil_moisture: Mapped(top_soil_layer, [element(fields.smois, 0)]),
    variables.precipitation_rate: Mapped(
        precipitation_rate, [fields.rainncv, fields.raincv, variables.time_step]
    ),
    variables.air_mass_density: Mapped(
        air_mass_density, [variables.dry_air_density, fields.qv]
    ),
    variables.wind_speed_10m: Mapped(math.hypot, [fields.u10, fields.v10]),
    variables.soil_wetness: Mapped(
        soil_wetness, [element(fields.smois, 0), fields.isltyp]
    ),
    variables.lake_fraction: Mapped(lake_fraction, [variables.land_cover]),
    variables.dust_source_erodibility: Mapped(
        dust_source_erodibility, [variables.land_cover, fields.vegfra]
    ),
}


def tracers(amounts: Iterable[Definition]) -> dict[Definition, Mapped]:
    """The mapping of each amount per volume of air to an MPAS tracer of the same name.

    MPAS transports amounts per mass of dry air. The parameterizations use amounts per
    volume of air:
    - the concentration of a species [mol m-3] is held as its mass mixing ratio in dry
      air [kg kg-1]. The definition needs a `molecular_weight_kg_mol`;
    - a number of particles per volume [m-3] is held as the number per mass of dry air
      [kg-1].

    A tracer is transported if its variable is. Raises `ValueError` for a variable
    with other units.
    """
    mapping = {}
    for definition in amounts:
        if definition.units == "mol m-3":
            tracer = define(
                definition.name,
                PerCell[float],
                units="kg kg-1",
                description=f"Mass mixing ratio of {definition.name} in dry air",
            )
            mapping[definition] = Mapped(
                concentration,
                [tracer, variables.dry_air_density, definition.molecular_weight_kg_mol],
                write=mixing_ratio,
                to=tracer,
            )
        elif definition.units == "m-3":
            tracer = define(
                definition.name,
                PerCell[float],
                units="kg-1",
                description=f"{definition.name} per mass of dry air",
            )
            mapping[definition] = Mapped(
                per_volume,
                [tracer, variables.dry_air_density],
                write=per_mass,
                to=tracer,
            )
        else:
            raise ValueError(
                f"MPAS can hold amounts in mol m-3 and m-3 as tracers, but "
                f"'{definition.name}' is in {definition.units}."
            )
    return mapping

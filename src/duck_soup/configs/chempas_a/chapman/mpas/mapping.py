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


def concentration(
    mixing_ratio: float, dry_air_density: float, molar_mass: float
) -> float:
    return mixing_ratio * dry_air_density / molar_mass


def mixing_ratio(
    concentration: float, mixing_ratio: float, dry_air_density: float, molar_mass: float
) -> float:
    return concentration * molar_mass / dry_air_density


MAPPING = {
    # The same property in the same units, under another name
    variables.latitude: "latCell",
    variables.time_step: "config_dt",
    variables.month: "quacs_month",
    variables.surface_temperature: "skintemp",
    variables.surface_downward_shortwave_flux: "swdnb",
    variables.snow_depth: "snowh",
    variables.land_cover: "ivgtyp",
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
}


def tracers(species: Iterable[Definition]) -> dict[Definition, Mapped]:
    """The mapping of each species to an MPAS tracer of the same name.

    MPAS holds a tracer as a mass mixing ratio in dry air [kg kg-1]. The parameterizations
    use concentrations [mol m-3]. A tracer is transported if its species is.
    """
    mapping = {}
    for definition in species:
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
    return mapping

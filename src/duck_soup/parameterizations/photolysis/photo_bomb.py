# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""A stand-in for a real photolysis rate constant calculator."""

import math

from quacs import PerCell, QuacsState, VariableSpec, define
from quacs.accessors import Variable
from quacs.variables import Definition

from duck_soup.common import variables

# Variables needed to calculate photolysis with PhotoBomb
INPUTS = (
    variables.latitude,
    variables.air_pressure,
)


class PhotoBomb:
    """Sets toy photolysis rates in every grid cell.

    The sun is overhead at the equator, at every longitude and all the time. The rates
    fall with the cosine of the latitude, and with pressure: they are `oxygen_rate` and
    `ozone_rate` [s-1] at the top of the atmosphere, and smaller by a factor of e for
    every `pressure_scale` [Pa] below it.

    `species` should have one entry for each photolysis reaction keyed on the name
    passed to `mechanism_configuration.Photolysis()` with values of the rate constant
    at the top of the atmosphere.
    """

    name = "photo-bomb"

    def __init__(
        self,
        reactions: dict[str, float],
        pressure_scale: float = 3000.0,
    ) -> None:
        self.rate_constants: dict[str, tuple[Definition, float]] = {
            name: (
                define(
                    f"photolysis_{name}",
                    PerCell[float],
                    units="s-1",
                    description=f"Photolysis rate constant of {name}",
                    hook_scoped=True,
                    is_rate_constant=True,
                    expected_range=(0, 1),
                ),
                rc,
            )
            for name, rc in reactions.items()
        }
        self._pressure_scale = pressure_scale

    def register_variables(self) -> list[VariableSpec]:
        return [
            *(v.read_only() for v in INPUTS),
            *(pair[0].own() for pair in self.rate_constants.values()),
        ]

    def run(self, state: QuacsState) -> None:
        def set_rates(
            rate_constant: Variable,
            latitude: variables.latitude,
            air_pressure: variables.air_pressure,
            top_of_atmosphere_rate_constant: float,
            pressure_scale: float,
        ) -> None:
            sunlight = max(math.cos(latitude.get()), 0.0)
            sunlight *= math.exp(-air_pressure.get() / pressure_scale)
            rate_constant.set(top_of_atmosphere_rate_constant * sunlight)

        for pair in self.rate_constants.values():
            state.for_each_cell(
                set_rates,
                rate_constant=pair[0],
                top_of_atmosphere_rate_constant=pair[1],
                pressure_scale=self._pressure_scale,
            )

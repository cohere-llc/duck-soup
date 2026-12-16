# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Sets initial values for gas-phase chemical species."""

from collections.abc import Mapping

from quacs import QuacsState, VariableSpec
from quacs.accessors import Variable
from quacs.variables import Definition

from duck_soup.common import variables


class InitialComposition:
    """Sets the concentration that each species starts from, in every grid cell.

    `mass_mixing_ratios` gives the mass mixing ratio in dry air [kg kg-1] for the
    variable definition of each species. It is the same in every grid cell, and the
    concentration follows from the density of the air. Each definition needs a
    `molecular_weight_kg_mol`. A species that is not given is left as it is.

    The chemistry owns the species, so the host application creates them as zero. This
    parameterization runs once, before the first time step.
    """

    name = "initial_composition"

    def __init__(self, mass_mixing_ratios: Mapping[Definition, float]) -> None:
        self._mass_mixing_ratios = dict(mass_mixing_ratios)

    def register_variables(self) -> list[VariableSpec]:
        return [
            variables.dry_air_density.read_only(),
            *(definition.update() for definition in self._mass_mixing_ratios),
        ]

    def run(self, state: QuacsState) -> None:
        def fill(
            species: Variable, dry_air_density: Variable, moles_per_kg_of_air: float
        ) -> None:
            species.set(moles_per_kg_of_air * dry_air_density.get())

        for definition, mass_mixing_ratio in self._mass_mixing_ratios.items():
            state.for_each_cell(
                fill,
                definition,
                variables.dry_air_density,
                mass_mixing_ratio / definition.molecular_weight_kg_mol,
            )

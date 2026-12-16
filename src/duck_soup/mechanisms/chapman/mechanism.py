# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Toy Chapman mechanism for MICM solves.

The simplified mechanism includes:

    O2 + light -> O + O
    O + O2 + M -> O3 + M
    O3 + light -> O + O2
    O + O3     -> O2 + O2

The mechanism has been expanded to include dry deposition of several gases using the
Wesely parameterization.
"""

import inspect
from collections.abc import Iterable
from typing import Any

import musica.mechanism_configuration as mc
from quacs.micm import MicmChemistry
from quacs.variables import Definition

from duck_soup.common import variables

from . import species
from .species import O2, O3, O

PER_MOLE = 6.02214076e23 * 1.0e-6  # cm3 molecule-1 to m3 mol-1

# third-body species (parameterized by MICM as air density)
M = mc.Species(name="M", is_third_body=True)


def is_micm_species(obj: Any) -> bool:
    return isinstance(obj, mc.Species)


micm_species = {s.name: s for _, s in inspect.getmembers(species, is_micm_species)}

# Phase definitions
gas = mc.Phase(name="gas", species=[*micm_species.values(), M])


def get_mechanism(dry_deposition: list[Any]) -> Any:
    return mc.Mechanism(
        name="Chapman",
        species=[*micm_species.values(), M],
        phases=[gas],
        reactions=[
            mc.Photolysis(
                name=O2.name, reactants=[O2], products=[(O, 2)], gas_phase=gas
            ),
            mc.Arrhenius(
                name="O+O2",
                A=6.0e-34 * PER_MOLE**2,
                B=-2.4,
                reactants=[O, O2, M],
                products=[O3, M],
                gas_phase=gas,
            ),
            mc.Photolysis(
                name=O3.name, reactants=[O3], products=[O, O2], gas_phase=gas
            ),
            mc.Arrhenius(
                name="O+O3",
                A=8.0e-12 * PER_MOLE,
                C=-2060.0,
                reactants=[O, O3],
                products=[(O2, 2)],
                gas_phase=gas,
            ),
            *dry_deposition,
        ],
    )


class Chapman(MicmChemistry):
    def __init__(
        self,
        name: str,
        *,
        photolysis_rate_constants: Iterable[Definition],
        dry_deposition_rate_constants: Iterable[Definition],
        dry_deposition_reactions: list[Any],
    ) -> None:
        super().__init__(
            get_mechanism(dry_deposition_reactions),
            species={key: species.host_variables.get(key) for key in micm_species},
            rate_parameters={
                **photolysis_rate_constants,
                **dry_deposition_rate_constants,
            },
            temperature=variables.air_temperature,
            pressure=variables.air_pressure,
            air_density=variables.air_density,
            time_step=variables.time_step,
            name=name,
        )

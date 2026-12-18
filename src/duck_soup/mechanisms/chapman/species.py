# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Species definitions for the Chapman mechanism."""

from collections.abc import Callable

import musica.mechanism_configuration as mc
import numpy as np
from quacs import PerCell, VariableSpec

from duck_soup.common.chemistry import host_species
from duck_soup.parameterizations.dry_deposition.wesely import (
    LamarqueUptake,
    Reference,
    WetLeaf,
    soil_uptake,
)
from duck_soup.parameterizations.dry_deposition.wesely import LandCoverTypes as LCT
from duck_soup.parameterizations.dry_deposition.wesely import Seasons as SNS
from duck_soup.parameterizations.dry_deposition.wesely import Species as Wesely

host_variables: dict[str, VariableSpec] = {}


def tracked(variable: VariableSpec) -> mc.Species:
    host_variables[variable.name] = variable
    return host_species(variable)


# -------------------------------------------------------------------------
# Common property calculation functions
# -------------------------------------------------------------------------


def van_t_hoff(
    ref_value: float, dH: float, ref_temp: float = 298.0
) -> Callable[(...), float]:
    """Generates a van't Hoff function.

    `ref_value` is the value of the calculated property at the reference temperature `ref_temp`.
    `dH` is the standard enthalpy change
    """

    def calc(temperature: float) -> float:
        return ref_value * np.exp(dH * (1.0 / temperature - 1.0 / ref_temp))

    return calc


# -------------------------------------------------------------------------
# Short-lived species (not tracked across time steps)
# -------------------------------------------------------------------------

O = mc.Species(name="atomic_oxygen")


# -------------------------------------------------------------------------
# Long-lived species (registered as per-cell variables with the host model)
# -------------------------------------------------------------------------


class oxygen(PerCell[float], mc.Species):
    """Molecular oxygen concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.0319988  # kg mol-1
    transported = True


O2 = tracked(oxygen.own())


class ozone(PerCell[float], mc.Species):
    """Ozone concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.0479982  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(1.13e-2, 2300.0)
    wesely = Wesely(
        reactivity=1.0,
        mesophyll_resistance=False,
        reference=Reference.REACTIVE,
        dew=WetLeaf(3000.0),
        rain=WetLeaf(1000.0),
    )


O3 = tracked(ozone.own())


class sulfur_dioxide(PerCell[float], mc.Species):
    """Sulfur dioxide concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.064066  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(1.23e5, 3120.0)
    wesely = Wesely(
        reactivity=0.0,
        mesophyll_resistance=False,
        reference=Reference.SOLUBLE,
        dew=WetLeaf(100.0, dry_leaf_pathway=False),
        rain=WetLeaf(5000.0),
        wet_leaf_overrides={LCT.URBAN: 50.0},
        velocity_factor=2.0,
    )


SO2 = tracked(sulfur_dioxide.own())


class hydrogen(PerCell[float], mc.Species):
    """Molecular hydrogen concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.002016  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(7.8e-4, 500.0)
    wesely = Wesely(
        reactivity=0.0,
        soil_uptake=soil_uptake(0.5),
    )


H2 = tracked(hydrogen.own())


class carbon_monoxide(PerCell[float], mc.Species):
    """Carbon monoxide concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.02801  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(9.7e-4, 1300.0)
    wesely = Wesely(
        reactivity=0.0,
        soil_uptake=soil_uptake(1.0),
    )


CO = tracked(carbon_monoxide.own())


class peroxy_acetyl_nitrate(PerCell[float], mc.Species):
    """Peroxyacetyl nitrate (C2H3NO5) concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.12105  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(2.9, 5900.0)
    wesely = Wesely(
        reactivity=0.1,
        lamarque_uptake=LamarqueUptake(
            coefficients={
                LCT.URBAN: (
                    0.0,
                    0.0,
                ),
                LCT.AGRICULTURAL: (
                    0.006,
                    0.01,
                ),
                LCT.RANGE: (
                    0.002,
                    0.005,
                ),
                LCT.DECIDUOUS: (
                    0.009,
                    0.004,
                ),
                LCT.CONIFEROUS: (
                    0.015,
                    0.003,
                ),
                LCT.MIXED_FOREST: (
                    0.006,
                    0.005,
                ),
                LCT.WATER: (
                    0.0,
                    0.0,
                ),
                LCT.BARREN: (
                    0.0,
                    0.0,
                ),
                LCT.WETLAND: (
                    0.0,
                    0.0,
                ),
                LCT.MIXED_RANGE: (
                    0.002,
                    0.075,
                ),
                LCT.ROCKY: (
                    0.002,
                    0.002,
                ),
            },
            inactive_seasons=frozenset({SNS.WINTER}),
        ),
    )


PAN = tracked(peroxy_acetyl_nitrate.own())


class nitrogen_dioxide(PerCell[float], mc.Species):
    """Nitrogen dioxide concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.046  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(6.4e-3, 2500.0)
    wesely = Wesely(
        reactivity=0.1,
    )


NO2 = tracked(nitrogen_dioxide.own())


class nitrogen_monoxide(PerCell[float], mc.Species):
    """Nitrogen monoxide concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.03  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(1.9e-3, 1480.0)
    wesely = Wesely(
        reactivity=0.0,
    )


NO = tracked(nitrogen_monoxide.own())


class nitric_acid(PerCell[float], mc.Species):
    """Nitric acid (HNO3) concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.063  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(2.1e5, 8700.0)
    wesely = Wesely(
        reactivity=0.0,
    )


HNO3 = tracked(nitric_acid.own())


class hydrogen_peroxide(PerCell[float], mc.Species):
    """Hydrogen peroxide (H2O2) concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.034
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(8.3e4, 7400.0)
    wesely = Wesely(
        reactivity=1.0,
    )


H2O2 = tracked(hydrogen_peroxide.own())


class formaldehyde(PerCell[float], mc.Species):
    """Formaldehyde (CH2O) concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.03  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(3.2e3, 7200.0)
    wesely = Wesely(
        reactivity=0.0,
    )


CH2O = tracked(formaldehyde.own())


class methyl_hydroperoxide(PerCell[float], mc.Species):
    """Methyl hydroperoxide (CH3OOH) concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.048  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(3.1e2, 5200.0)
    wesely = Wesely(
        reactivity=0.1,
    )


CH3OOH = tracked(methyl_hydroperoxide.own())


class ammonia(PerCell[float], mc.Species):
    """Ammonia (NH3) concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.017
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(5.8e4, 4085.0)
    wesely = Wesely(
        reactivity=0.0,
    )


NH3 = tracked(ammonia.own())


class methane(PerCell[float], mc.Species):
    """Methane (CH4) concentration"""

    units = "mol m-3"
    molecular_weight_kg_mol = 0.016  # kg mol-1
    transported = True
    effective_Henrys_Law_Constant = van_t_hoff(1.3e-3, 1700.0)
    wesely = Wesely(
        reactivity=0.0,
        soil_uptake=soil_uptake(50.0),
    )


CH4 = tracked(methane.own())

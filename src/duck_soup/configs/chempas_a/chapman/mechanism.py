# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Chemical mechanism and associated rate parameter calculations for the CheMPAS-A Chapman
configuration
"""

import inspect
from typing import Any

import musica.mechanism_configuration as mc
from duck_soup.mechanisms.chapman import species
from duck_soup.mechanisms.chapman.mechanism import Chapman, gas
from duck_soup.parameterizations.dry_deposition.wesely import (
    WESELY_DATA,
    WeselyDeposition,
    depositing_species,
    loss_rate_name,
)
from duck_soup.parameterizations.photolysis.photo_bomb import PhotoBomb
from duck_soup.parameterizations.util.initial_composition import InitialComposition
from quacs.variables import is_definition

from .mpas import MODIS_TO_WESELY

TRACKED_SPECIES_VARS = [definition for _, definition in inspect.getmembers(species, is_definition)]

def is_micm_species(obj: Any) -> bool:
    return isinstance(obj, mc.Species)

MICM_SPECIES = {s.name: s for s, _ in inspect.getmembers(species, is_micm_species)}

# The mass mixing ratios [kg kg-1] that the chemistry starts from, in every grid cell
INITIAL_COMPOSITION = {
    species.oxygen: 0.2314,
    species.ozone: 1.0e-7,
    species.sulfur_dioxide: 1.0e-9,
    species.hydrogen: 3.5e-8,
    species.carbon_monoxide: 1.0e-7,
    species.peroxy_acetyl_nitrate: 1.0e-9,
    species.nitrogen_dioxide: 1.0e-9,
    species.nitrogen_monoxide: 1.0e-10,
    species.nitric_acid: 1.0e-9,
    species.hydrogen_peroxide: 1.0e-9,
    species.formaldehyde: 1.0e-9,
    species.methyl_hydroperoxide: 1.0e-9,
    species.ammonia: 1.0e-9,
    species.methane: 1.0e-6,
}

initial_composition = InitialComposition(INITIAL_COMPOSITION)

# ----------------------------------------------
# PhotoBomb
# ----------------------------------------------

# Photolysis rate constant parameters
# The values are the rate constants at the top of the atmosphere [s-1]
PHOTO_PARAMS = {
    species.oxygen.name: 1.0e-10,
    species.ozone.name: 5.0e-4,
}

photo_bomb = PhotoBomb(PHOTO_PARAMS)

# ----------------------------------------------
# Wesley dry deposition
# ----------------------------------------------

# dry deposition reactions
dry_deposition_species = depositing_species(species)
dry_deposition = {
    definition: mc.FirstOrderLoss(
        name=loss_rate_name(definition).removeprefix("LOSS."),
        reactants=[MICM_SPECIES[definition.name]],
        gas_phase=gas,
    )
    for definition in dry_deposition_species
}

# Map to MPAS land use types (MODIFIED_IGBP_MODIS_NOAH)
wesely = WeselyDeposition(
    dry_deposition_species,
    WESELY_DATA,
    MODIS_TO_WESELY,    
)

# ----------------------------------------------
# MICM: Chapman
# ----------------------------------------------

chapman = Chapman(
    "chapman",
    photolysis_rate_constants=[pair[0] for pair in photo_bomb.rate_constants],
    dry_deposition=dry_deposition,
)

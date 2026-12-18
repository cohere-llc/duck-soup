# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Chemical mechanism and associated rate parameter calculations for the CheMPAS-A Chapman
configuration
"""

import inspect
from typing import Any

import musica.mechanism_configuration as mc
from quacs.variables import is_definition

from duck_soup.mechanisms.chapman import species
from duck_soup.mechanisms.chapman.aerosol import dust, mineral
from duck_soup.mechanisms.chapman.mechanism import Chapman, gas
from duck_soup.parameterizations.dry_deposition.wesely import (
    WESELY_DATA,
    WeselyDeposition,
    depositing_species,
    loss_reaction_name,
)
from duck_soup.parameterizations.dust_emission.ginoux import (
    GOCART2G,
    GinouxDustEmission,
)
from duck_soup.parameterizations.photolysis.photo_bomb import PhotoBomb
from duck_soup.parameterizations.util.initial_composition import InitialComposition

from .mpas import MODIS_TO_WESELY

TRACKED_SPECIES_VARS = [
    definition for _, definition in inspect.getmembers(species, is_definition)
]


def is_micm_species(obj: Any) -> bool:
    return isinstance(obj, mc.Species)


MICM_SPECIES = {s.name: s for _, s in inspect.getmembers(species, is_micm_species)}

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
photo_rate_constants = {
    f"PHOTO.{name}": pair[0] for name, pair in photo_bomb.rate_constants.items()
}

# ----------------------------------------------
# Wesley dry deposition
# ----------------------------------------------

# dry deposition reactions
dry_deposition_rate_constants = {
    loss_reaction_name(definition): definition
    for definition in depositing_species(species)
}
dry_deposition_reactions = [
    mc.FirstOrderLoss(
        name=loss_reaction_name(definition).removeprefix("LOSS."),
        reactants=[MICM_SPECIES[definition.name]],
        gas_phase=gas,
    )
    for definition in dry_deposition_rate_constants.values()
]

# Map to MPAS land use types (MODIFIED_IGBP_MODIS_NOAH)
wesely = WeselyDeposition(
    dry_deposition_rate_constants.values(),
    WESELY_DATA,
    MODIS_TO_WESELY,
)

# ----------------------------------------------
# Aerosol
# ----------------------------------------------

# The dust is held in a section for each size class that the dust source emits. The
# parameterizations do not depend on this choice: the aerosol could hold the dust in
# other sections, or in modes.
DUST_SECTIONS = [
    mc.UniformSection(
        name=f"bin_{i + 1}",
        phases=[mineral],
        min_radius=size_class.min_radius,
        max_radius=size_class.max_radius,
    )
    for i, size_class in enumerate(GOCART2G.size_classes)
]

# ----------------------------------------------
# MICM: Chapman
# ----------------------------------------------

try:
    chapman = Chapman(
        "chapman",
        photolysis_rate_constants=photo_rate_constants,
        dry_deposition_rate_constants=dry_deposition_rate_constants,
        dry_deposition_reactions=dry_deposition_reactions,
        aerosol_representations=DUST_SECTIONS,
    )
except Exception as err:
    print(err)
    raise

# The variables that hold the state of the aerosol, which the chemistry owns
AEROSOL_VARS = chapman.aerosol.variables

# ----------------------------------------------
# Ginoux dust emission
# ----------------------------------------------

# The dust that is emitted is added to the mineral phase of the aerosol.
ginoux = GinouxDustEmission(chapman.aerosol, mineral, {dust: 1.0}, GOCART2G)

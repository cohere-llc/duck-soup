# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Data types for the Wesely dry deposition scheme."""

from ._helpers import depositing_species
from .land_data import WESELY_DATA, soil_uptake
from .types import (
    LamarqueUptake,
    LandCoverSet,
    LandCoverTypes,
    Reference,
    SeasonalValues,
    Seasons,
    SoilUptake,
    Species,
    WetLeaf,
)
from .wesely import WeselyDeposition, loss_reaction_name

__all__ = [
    "WESELY_DATA",
    "LamarqueUptake",
    "LandCoverSet",
    "LandCoverTypes",
    "Reference",
    "SeasonalValues",
    "Seasons",
    "SoilUptake",
    "Species",
    "WeselyDeposition",
    "WetLeaf",
    "depositing_species",
    "loss_reaction_name",
    "soil_uptake",
]

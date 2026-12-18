# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Aerosol species and phases for the Chapman mechanism.

A configuration chooses the sections or modes that carry the phases, and gives them to
`Chapman` as `aerosol_representations`.
"""

import musica.mechanism_configuration as mc

# Mineral dust, as one species. The amounts of the aerosol are in moles, so the species
# needs a molecular weight. This is that of quartz (SiO2).
dust = mc.Species(name="dust", molecular_weight_kg_mol=0.0600843)

# The particle density is that of GOCART2G for all but its smallest dust bin, for
# which it has 2500 kg m-3.
mineral = mc.Phase(
    name="mineral",
    species=[mc.PhaseSpecies(dust, density_kg_m3=2650.0)],
)

species = [dust]
phases = [mineral]

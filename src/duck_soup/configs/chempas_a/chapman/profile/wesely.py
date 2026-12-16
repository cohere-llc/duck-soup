# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Profiles the Wesely dry deposition parameterization.

Run inside the `quacs-toy` container with:
    /usr/local/quacs-venv/bin/python duck-soup/src/duck-soup/configs/chempas-a/chapman/profile/wesely.py
"""

from __future__ import annotations

import numpy as np
from quacs.profiler import ProfileReport, SimpleHost, profile
from quacs.variables import requested_variables

from duck_soup.common import variables
from duck_soup.configs.chempas_a.chapman.mechanism import wesely
from duck_soup.parameterizations.dry_deposition.wesely import LandCoverTypes

# Use one level since this only calculates at the surface
NLEVELS = 1
SAMPLES = 50

# The compiled run needs many columns, or the time to start each operation hides the
# time per column. The interpreted run takes the same time per column for any number.
INTERPRETED_COLUMNS = 200
COMPILED_COLUMNS = 20_000

# Set the range of land cover types to the default Wesely set
CATEGORIES = dict(enumerate(LandCoverTypes))
RANGES = {
    var.name: (
        (0, len(CATEGORIES) - 1)
        if var.definition == variables.land_cover
        else var.definition.range
    )
    for var in requested_variables(wesely)
}


def run(ncolumns: int, compiled: bool) -> ProfileReport:
    return profile(
        wesely, SimpleHost(ncolumns, NLEVELS, compiled), RANGES, samples=SAMPLES
    )


interpreted = run(INTERPRETED_COLUMNS, compiled=False)
compiled = run(COMPILED_COLUMNS, compiled=True)

print("Interpreted")
print(interpreted)
print("\nCompiled")
print(compiled)

for name, means in interpreted.ending_means.items():
    np.testing.assert_allclose(compiled.ending_means[name], means, rtol=1e-12)
print(
    f"\nThe two runs give the same results. Compiled is "
    f"{interpreted.mean / compiled.mean:.1f} times as fast as interpreted."
)

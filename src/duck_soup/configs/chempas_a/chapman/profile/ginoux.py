# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Profiles the Ginoux dust emission parameterization.

Run inside the `duck-soup` container with:
    /usr/local/quacs-venv/bin/python duck-soup/src/duck_soup/configs/chempas_a/chapman/profile/ginoux.py
"""

from __future__ import annotations

import numpy as np
from quacs.profiler import ProfileReport, SimpleHost, profile

from duck_soup.configs.chempas_a.chapman.mechanism import AEROSOL_VARS, ginoux

# Use one level since this only calculates at the surface
NLEVELS = 1
SAMPLES = 50

# The compiled run needs many columns, or the time to start each operation hides the
# time per column. The interpreted run takes the same time per column for any number.
INTERPRETED_COLUMNS = 200
COMPILED_COLUMNS = 20_000

# The amount of dust that the aerosol starts with in each section [mol m-3]
RANGES = {definition.name: (0.0, 1.0e-6) for definition in AEROSOL_VARS}


def run(ncolumns: int, compiled: bool) -> ProfileReport:
    return profile(
        ginoux, SimpleHost(ncolumns, NLEVELS, compiled), RANGES, samples=SAMPLES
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

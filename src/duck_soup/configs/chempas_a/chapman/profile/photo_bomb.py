# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Profiles the PhotoBomb parameterization.

Run inside the `quacs-toy` container with:
    /usr/local/quacs-venv/bin/python duck-soup/src/duck-soup/configs/chempas-a/chapman/profile/photo_bomb.py
"""

from __future__ import annotations

import numpy as np
from quacs.profiler import ProfileReport, SimpleHost, profile
from quacs.variables import requested_variables

from duck_soup.configs.chempas_a.chapman.mechanism import photo_bomb

NLEVELS = 30
SAMPLES = 50

INTERPRETED_COLUMNS = 200
COMPILED_COLUMNS = 20_000

RANGES = {
    var.name: var.definition.range
    for var in requested_variables(photo_bomb)
}


def run(ncolumns: int, compiled: bool) -> ProfileReport:
    return profile(
        photo_bomb, SimpleHost(ncolumns, NLEVELS, compiled), RANGES, samples=SAMPLES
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

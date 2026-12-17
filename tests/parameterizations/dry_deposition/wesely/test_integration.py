# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Integration test of the Wesely dry deposition parameterization.

The parameterization is run by the QUACS profiler for a sample of surface conditions.
The loss rate constants it sets are compared with those of the original implementation
of the scheme, `wesely_original.py`, for the same conditions.

Run from the repository root with:
    uv run pytest tests/parameterizations/dry_deposition/wesely/integration.py
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from quacs.profiler import ProfileReport, SimpleHost, profile

from duck_soup.common import variables
from duck_soup.mechanisms.chapman import species
from duck_soup.parameterizations.dry_deposition.wesely import (
    WESELY_DATA,
    LandCoverTypes,
    WeselyDeposition,
)


def _load_original() -> ModuleType:
    """Loads the original implementation, which is kept next to this file."""
    path = Path(__file__).with_name("wesely_original.py")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


original = _load_original()

SAMPLES = 500

# The species that are deposited, with the name of each in the original scheme
ORIGINAL_NAMES = {
    species.ozone: "O3",
    species.sulfur_dioxide: "SO2",
    species.nitrogen_dioxide: "NO2",
    species.nitrogen_monoxide: "NO",
    species.nitric_acid: "HNO3",
    species.hydrogen_peroxide: "H2O2",
    species.carbon_monoxide: "CO",
    species.formaldehyde: "CH2O",
    species.methyl_hydroperoxide: "CH3OOH",
    species.peroxy_acetyl_nitrate: "PAN",
    species.ammonia: "NH3",
    species.hydrogen: "H2",
    species.methane: "CH4",
}

# The land cover categories of the host application are the land cover types of the
# scheme, numbered from 0. This is the land use index of the original scheme.
CATEGORIES = dict(enumerate(LandCoverTypes))

# The ranges to sample, where they differ from the expected range of a variable.
RANGES = {
    variables.land_cover.name: (0, len(CATEGORIES) - 1),
    # The lowest grid cell must be above the roughness length of the surface, so the
    # pressure of its air is kept below the pressure at the surface. The grid cell is
    # then centered at least 25 m above the surface.
    variables.air_pressure.name: (9.60e4, 9.85e4),
    variables.surface_pressure.name: (9.90e4, 1.01e5),
    # The scheme takes other paths with and without snow, dew and rain. These ranges
    # give each of them a good share of the samples: snow deeper than 0.01 m in 1 of 5,
    # and rain faster than 1e-7 m s-1 in 1 of 2.
    variables.snow_depth.name: (0.0, 0.0125),
    variables.precipitation_rate.name: (0.0, 2.0e-7),
    variables.specific_humidity.name: (1.0e-4, 2.0e-2),
}

# The variable that gives the value of each argument of `wesely_gas` in the original
# scheme. The arguments for the land cover, month, and latitude are converted in
# `original_rate_constants`.
ORIGINAL_ARGUMENTS = {
    "sfc_temp": variables.surface_temperature,
    "air_temp": variables.air_temperature,
    "pressure_sfc": variables.surface_pressure,
    # The parameterization uses the air of the lowest grid cell.
    "pressure_10m": variables.air_pressure,
    "wind_speed": variables.wind_speed,
    "spec_hum": variables.specific_humidity,
    "solar_flux": variables.surface_downward_shortwave_flux,
    "snow": variables.snow_depth,
    "soilw": variables.soil_moisture,
    "rain": variables.precipitation_rate,
    # The loss rate constant is the deposition velocity divided by this height.
    "box_height_m": variables.layer_thickness,
}


@pytest.fixture(scope="module")
def wesely() -> WeselyDeposition:
    return WeselyDeposition(list(ORIGINAL_NAMES), WESELY_DATA, CATEGORIES)


@pytest.fixture(scope="module", params=[False, True], ids=["interpreted", "compiled"])
def report(request: pytest.FixtureRequest, wesely: WeselyDeposition) -> ProfileReport:
    """The profile of the parameterization, without and with Numba compilation.

    The domain is one grid cell, so the mean of a rate constant over the domain is the
    rate constant in the grid cell at the surface.
    """
    host = SimpleHost(ncolumns=1, nlevels=1, compiled=request.param)
    return profile(wesely, host, RANGES, samples=SAMPLES)


def original_rate_constants(report: ProfileReport, name: str) -> np.ndarray:
    """Returns the loss rate constant [s-1] of a species from the original scheme, for
    the conditions that each sample of a profile started from."""
    start = report.starting_values
    land_use = np.eye(original.N_LANDUSE)
    return np.array(
        [
            original.wesely_gas(
                name,
                frac_landuse=land_use[start[variables.land_cover.name][sample]],
                month=int(start[variables.month.name][sample]),
                lat=math.degrees(start[variables.latitude.name][sample]),
                **{
                    argument: float(start[variable.name][sample])
                    for argument, variable in ORIGINAL_ARGUMENTS.items()
                },
            )["k"]
            for sample in range(SAMPLES)
        ]
    )


def compare(report: ProfileReport, wesely: WeselyDeposition, rtol: float) -> None:
    """Checks the rate constant of every species against the original scheme."""
    for definition, name in ORIGINAL_NAMES.items():
        rate_constant = wesely.rate_constants[definition.name]
        np.testing.assert_allclose(
            report.ending_means[rate_constant.name],
            original_rate_constants(report, name),
            rtol=rtol,
            equal_nan=False,
            err_msg=f"The loss rate constants of {definition.name} ({name}) differ.",
        )


def test_rate_constants_match_the_original_scheme(
    report: ProfileReport, wesely: WeselyDeposition
) -> None:
    # The definitions of some species have a more precise molecular weight than the
    # original scheme uses. That of hydrogen differs the most, by 0.8%, which changes
    # its diffusivity by 0.4%.
    compare(report, wesely, rtol=5.0e-3)


def test_rate_constants_match_exactly_for_the_same_molecular_weights(
    report: ProfileReport, wesely: WeselyDeposition, monkeypatch: pytest.MonkeyPatch
) -> None:
    for definition, name in ORIGINAL_NAMES.items():
        gas = dataclasses.replace(
            original.SPECIES_TABLE[name],
            mol_wt=1.0e3 * definition.molecular_weight_kg_mol,
        )
        monkeypatch.setitem(original.SPECIES_TABLE, name, gas)
    compare(report, wesely, rtol=1.0e-12)

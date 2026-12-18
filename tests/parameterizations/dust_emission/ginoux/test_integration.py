# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Integration test of the Ginoux dust emission parameterization.

The parameterization is run by the QUACS profiler for a sample of surface conditions, on
aerosols that hold their particles in sections and in modes. The dust it adds to the
aerosol is compared with the emission flux of the original implementation of the scheme,
`ginoux_original.py`, for the same conditions.

Run from the repository root with:
    uv run pytest tests/parameterizations/dust_emission/ginoux/test_integration.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import musica.mechanism_configuration as mc
import numpy as np
import pytest
from quacs.profiler import ProfileReport, SimpleHost, profile

from duck_soup.common import variables
from duck_soup.common.aerosol import AerosolState
from duck_soup.parameterizations.dust_emission.ginoux import (
    GOCART2G,
    DustSource,
    GinouxDustEmission,
    SizeClass,
)


def _load_original() -> ModuleType:
    """Loads the original implementation, which is kept next to this file."""
    path = Path(__file__).with_name("ginoux_original.py")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


original = _load_original()

SAMPLES = 300
BINS = len(original.RADIUS_DEFAULT)

# The dust is clay and silt, with the particle densities that the original scheme has
# for its first bin and for its other bins.
clay = mc.Species(name="clay", molecular_weight_kg_mol=0.25816)
silt = mc.Species(name="silt", molecular_weight_kg_mol=0.06008)
SPECIES = (clay, silt)
DENSITY = {clay: 2500.0, silt: 2650.0}  # kg m-3
mineral = mc.Phase(
    name="mineral",
    species=[mc.PhaseSpecies(s, density_kg_m3=DENSITY[s]) for s in SPECIES],
)

# The mole fraction of each species in the dust that is emitted, and the mean molecular
# weight of that dust [kg mol-1]
COMPOSITION = {clay: 0.2, silt: 0.8}
MEAN_WEIGHT = sum(x * s.molecular_weight_kg_mol for s, x in COMPOSITION.items())

# The ranges to sample, where they differ from the expected range of a variable. They
# give each path of the scheme a good share of the samples: the wind is below the
# threshold wind speed of some bin in about 1 of 4, and the soil is too wet in 1 of 6.
RANGES = {
    variables.wind_speed_10m.name: (0.0, 10.0),
    variables.soil_wetness.name: (0.0, 0.6),
    variables.air_mass_density.name: (0.9, 1.3),
    variables.layer_thickness.name: (20.0, 100.0),
    variables.time_step.name: (60.0, 600.0),
}

# The ranges of the amount of a species that a section or mode starts with [mol m-3],
# where it has some and where it has none. The profiler needs a range with a width.
SOME = (1.0e-9, 1.0e-8)
NONE = (0.0, 1.0e-30)


def sections() -> list[Any]:
    """A section for each bin of the original scheme."""
    return [
        mc.UniformSection(
            name=f"bin_{i + 1}",
            phases=[mineral],
            min_radius=float(original.RADIUS_LOWER[i]),
            max_radius=float(original.RADIUS_UPPER[i]),
        )
        for i in range(BINS)
    ]


def single_moment_mode() -> list[Any]:
    return [
        mc.SingleMomentMode(
            name="dust",
            phases=[mineral],
            geometric_mean_radius=1.0e-6,
            geometric_standard_deviation=2.0,
        )
    ]


def two_moment_mode() -> list[Any]:
    return [
        mc.TwoMomentMode(
            name="dust", phases=[mineral], geometric_standard_deviation=2.0
        )
    ]


def amount_name(representation: str, species: Any) -> str:
    """The name of the variable for the amount of a species in a section or mode."""
    return f"{representation}.{mineral.name}.{species.name}"


def run(
    representations: list[Any], amounts: dict[str, tuple[float, float]], compiled: bool
) -> tuple[GinouxDustEmission, ProfileReport]:
    """Profiles the parameterization on an aerosol with the given sections or modes.

    The domain is one grid cell, so the mean of a variable over the domain is its value
    in the grid cell at the surface.
    """
    mechanism = mc.Mechanism(
        name="dust",
        version=mc.Version(1, 2, 0),
        species=list(SPECIES),
        phases=[mineral],
        reactions=[],
        aerosol=mc.Aerosol(representations=representations),
    )
    ginoux = GinouxDustEmission(AerosolState(mechanism), mineral, COMPOSITION)
    host = SimpleHost(ncolumns=1, nlevels=1, compiled=compiled)
    report = profile(ginoux, host, {**RANGES, **amounts}, samples=SAMPLES)
    assert all(function.compiles for function in report.functions)
    return ginoux, report


def starting_density(report: ProfileReport, representation: str) -> np.ndarray:
    """Returns the density [kg m-3] of the dust that a section or mode started with in
    each sample."""
    mass = sum(
        report.starting_values[amount_name(representation, s)]
        * s.molecular_weight_kg_mol
        for s in SPECIES
    )
    volume = sum(
        report.starting_values[amount_name(representation, s)]
        * s.molecular_weight_kg_mol
        / DENSITY[s]
        for s in SPECIES
    )
    return np.asarray(mass / volume)


def original_fluxes(report: ProfileReport, rhop: np.ndarray) -> np.ndarray:
    """Returns the emission flux [kg m-2 s-1] of each bin from the original scheme, for
    the conditions that each sample of a profile started from: `[sample, bin]`.

    `rhop` is the particle density [kg m-3] of each bin in each sample:
    `[sample, bin]`.
    """
    start = report.starting_values

    def field(variable: Any, sample: int) -> np.ndarray:
        """The value of a variable in a sample, on a grid of one cell."""
        return np.array([[start[variable.name][sample]]])

    fluxes = np.empty((SAMPLES, BINS))
    for sample in range(SAMPLES):
        thresholds = original.threshold_velocity(
            original.RADIUS_DEFAULT,
            rhop[sample],
            field(variables.air_mass_density, sample),
        )
        # The original scheme takes one threshold wind speed for every bin, so it is
        # called for each bin with the threshold of that bin.
        for b in range(BINS):
            fluxes[sample, b] = original.dust_emission(
                w10m=field(variables.wind_speed_10m, sample),
                u_t=thresholds[:, :, b],
                gwet=field(variables.soil_wetness, sample),
                oro=np.where(field(variables.is_land, sample), original.LAND, 0.0),
                frlake=field(variables.lake_fraction, sample),
                S=field(variables.dust_source_erodibility, sample),
                s_p=original.SP_DEFAULT,
                C=GOCART2G.emission_coefficient,
            )[0, 0, b]
    # The comparison is only worth making if dust is emitted in many of the samples.
    assert (fluxes > 0.0).any(axis=1).mean() > 0.2
    assert (fluxes == 0.0).any(axis=1).mean() > 0.2
    return fluxes


def expected_amounts(report: ProfileReport, fluxes: np.ndarray) -> np.ndarray:
    """Returns the amount of dust [mol m-3] that each bin should add to the grid cell at
    the surface in a time step, for the fluxes of the original scheme: `[sample, bin]`.
    """
    start = report.starting_values
    time_step = start[variables.time_step.name]
    layer_thickness = start[variables.layer_thickness.name]
    return fluxes * (time_step / layer_thickness)[:, np.newaxis] / MEAN_WEIGHT


def added(report: ProfileReport, name: str) -> np.ndarray:
    """Returns how much a variable grew by in each sample."""
    return np.asarray(report.ending_means[name] - report.starting_values[name])


def compare(actual: np.ndarray, expected: np.ndarray, what: str) -> None:
    # The absolute tolerance is for the rounding of the amounts that the dust is added
    # to, which are about 1e-7 mol m-3.
    np.testing.assert_allclose(
        actual, expected, rtol=1.0e-11, atol=1.0e-21, err_msg=f"{what} differs."
    )


def compare_sections(
    ginoux: GinouxDustEmission, report: ProfileReport, rhop: np.ndarray
) -> None:
    """Checks the dust that was added to each section against the original scheme."""
    fluxes = original_fluxes(report, rhop)
    amounts = expected_amounts(report, fluxes)
    for b in range(BINS):
        for species, fraction in COMPOSITION.items():
            name = amount_name(f"bin_{b + 1}", species)
            compare(added(report, name), fraction * amounts[:, b], name)
    # The mean over the domain of the flux variable is the mean of the bins.
    np.testing.assert_allclose(
        report.ending_means[ginoux.emission_flux.name],
        fluxes.mean(axis=1),
        rtol=1.0e-11,
    )


@pytest.fixture(params=[False, True], ids=["interpreted", "compiled"])
def compiled(request: pytest.FixtureRequest) -> bool:
    """Whether the functions of the parameterization are compiled by Numba."""
    return bool(request.param)


def test_emissions_match_the_original_scheme_for_its_particle_densities(
    compiled: bool,
) -> None:
    # The first section starts with clay only, and the others with silt only, so the
    # density of the dust in each is the particle density of the original scheme.
    amounts = {}
    for b in range(BINS):
        fine = b == 0
        amounts[amount_name(f"bin_{b + 1}", clay)] = SOME if fine else NONE
        amounts[amount_name(f"bin_{b + 1}", silt)] = NONE if fine else SOME
    ginoux, report = run(sections(), amounts, compiled)

    for b in range(BINS):
        np.testing.assert_allclose(
            starting_density(report, f"bin_{b + 1}"),
            original.RHOP_DEFAULT[b],
            rtol=1.0e-14,
        )
    rhop = np.tile(original.RHOP_DEFAULT, (SAMPLES, 1))
    compare_sections(ginoux, report, rhop)


def test_emissions_match_the_original_scheme_for_the_density_of_the_dust(
    compiled: bool,
) -> None:
    # Every section starts with clay and silt, in another proportion in each sample.
    amounts = {
        amount_name(f"bin_{b + 1}", species): SOME
        for b in range(BINS)
        for species in SPECIES
    }
    ginoux, report = run(sections(), amounts, compiled)

    rhop = np.stack(
        [starting_density(report, f"bin_{b + 1}") for b in range(BINS)], axis=1
    )
    assert rhop.max() - rhop.min() > 50.0
    compare_sections(ginoux, report, rhop)


@pytest.mark.parametrize(
    "mode", [single_moment_mode, two_moment_mode], ids=["single-moment", "two-moment"]
)
def test_emissions_match_the_original_scheme_for_an_aerosol_with_a_mode(
    mode: Any, compiled: bool
) -> None:
    amounts = {amount_name("dust", species): SOME for species in SPECIES}
    number = "dust.NUMBER_CONCENTRATION"
    if mode is two_moment_mode:
        amounts[number] = (1.0e4, 1.0e6)
    _, report = run(mode(), amounts, compiled)

    # The dust of every bin has the density of the dust in the mode, and is added to
    # the mode.
    rhop = np.tile(starting_density(report, "dust")[:, np.newaxis], (1, BINS))
    fluxes = original_fluxes(report, rhop)
    total = expected_amounts(report, fluxes).sum(axis=1)
    for species, fraction in COMPOSITION.items():
        name = amount_name("dust", species)
        compare(added(report, name), fraction * total, name)
    if mode is two_moment_mode:
        emitting = total > 1.0e-12
        assert (added(report, number)[emitting] > 0.0).all()
        assert (added(report, number)[total == 0.0] == 0.0).all()


def test_source_that_cannot_be_used_is_explained() -> None:
    aerosol = AerosolState(
        mc.Mechanism(
            name="dust",
            version=mc.Version(1, 2, 0),
            species=list(SPECIES),
            phases=[mineral],
            reactions=[],
            aerosol=mc.Aerosol(representations=sections()),
        )
    )
    source = DustSource(
        size_classes=(
            SizeClass(1.0e-6, 0.5e-6, effective_radius=0.0, source_fraction=-0.1),
        ),
        emission_coefficient=-1.0,
    )
    with pytest.raises(ValueError) as error:
        GinouxDustEmission(aerosol, mineral, COMPOSITION, source)
    message = str(error.value)
    assert "The Ginoux dust emission scheme cannot be set up" in message
    assert "size class 0: needs radii with 0 < `min_radius` < `max_radius`" in message
    assert "size class 0: `effective_radius` must be greater than 0" in message
    assert "size class 0: `source_fraction` must not be negative" in message
    assert "`emission_coefficient` must not be negative" in message

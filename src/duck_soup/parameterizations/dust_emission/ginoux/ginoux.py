# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Dust Emission Scheme: Ginoux et al. (2001) / GOCART

References:
    Ginoux, P., et al. (2001). Sources and distributions of dust aerosols
    simulated with the GOCART model. J. Geophys. Res., 106, 20255-20273.
    https://doi.org/10.1029/2000JD000053

    Marticorena, B. and Bergametti, G. (1995). Modeling the atmospheric
    dust cycle: 1. Design of a soil-derived dust emission scheme.
    J. Geophys. Res., 100, 16415-16430.
    https://doi.org/10.1029/95JD00690

    Fortran reference: MPAS-GOCART2G
      DU2G_GridCompMod.F90  subroutine DustEmissionGOCART2G_revised (L728-L825)
      DU2G_instance.F90     all bin parameters (radii, densities, source_fraction)
    https://github.com/PACE-DAAQ/MPAS-GOCART2G

Physics summary (Ginoux et al. 2001, Eq. 1):
    F_p = C * S * s_p * (1 - frlake) * w10m^2 * max(w10m - u_thresh, 0)

    where u_thresh is the moisture-adjusted threshold (Ginoux 2001):
        u_thresh = max(0, u_t * (1.2 + 0.2 * log10(max(gwet, 1e-3))))

    Emission is zeroed over ocean/sea-ice (oro != 1), over lakes (frlake),
    and when soil moisture is too high (gwet >= 0.5).

    The dry-soil threshold u_t is computed per bin from particle physics
    via threshold_velocity() following Marticorena & Bergametti (1995).

(QUACS: the bins of the scheme are the size classes of a `DustSource`. The dust that is
emitted in each size class is added to an aerosol, which places the particles in its own
sections or modes.)
"""

import math
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Annotated, Any

from quacs import PerSurfaceCell, QuacsState, VariableSpec, define
from quacs.accessors import Column, Variable

from duck_soup.common import variables
from duck_soup.common.aerosol import AerosolState, Particles

from ._helpers import INPUTS, tables, validate
from .constants import GRAV
from .gocart_data import GOCART2G
from .types import DustSource


# ---------------------------------------------------------------------------
# Threshold velocity: Marticorena & Bergametti (1995)
# ---------------------------------------------------------------------------
def threshold_velocity(radius: float, rhop: float, rhoa: float) -> float:
    """
    Compute the dry-soil threshold wind speed of a size bin in a grid cell.

    Follows Marticorena & Bergametti (1995), as implemented in GOCART2G
    DustEmissionGOCART2G_revised (DU2G_GridCompMod.F90, L800-L802).

    In the fine-dust range (0.73-8 um), threshold DECREASES with particle
    size. Cohesive inter-particle forces dominate small particles, making
    them harder to lift. The classic Marticorena U-curve minimum is near
    ~100 um (sand); all GOCART bins are well below that inflection point.

    Parameters
    ----------
    radius : effective particle radius of the bin [m]
    rhop   : particle density of the bin [kg/m^3]
    rhoa   : near-surface air density [kg/m^3]

    Returns
    -------
    u_t : dry-soil threshold wind speed [m/s]
    """
    d = 2.0 * radius  # diameter [m]

    u_t = (
        0.13
        * math.sqrt(rhop * GRAV * d / rhoa)
        * math.sqrt(1.0 + 6.0e-7 / (rhop * GRAV * d**2.5))
        / math.sqrt(1.928 * (1331.0 * (100.0 * d) ** 1.56 + 0.38) ** 0.092 - 1.0)
    )
    return u_t


# ---------------------------------------------------------------------------
# Core parameterization: called at every model time step
# ---------------------------------------------------------------------------
def dust_emission(
    w10m: float,
    u_t: float,
    gwet: float,
    oro: bool,
    frlake: float,
    S: float,
    s_p: float,
    C: float,
) -> float:
    """
    Compute dust emission flux: Ginoux et al. (2001), Eq. 1.

    Physics (GOCART2G / DustEmissionGOCART2G_revised):

        u_thresh = max(0, u_t * (1.2 + 0.2 * log10(max(gwet, 1e-3))))
        F_p = C * S * (1 - frlake) * s_p * w10m^2 * max(w10m - u_thresh, 0)

    Emission is zero over non-land cells and when gwet >= 0.5.

    Parameters
    ----------
    w10m   : 10-m wind speed [m/s]
    u_t    : dry-soil threshold wind speed [m/s], from threshold_velocity()
    gwet   : gravimetric soil moisture [-]
    oro    : land-water mask (QUACS: True = land)
    frlake : lake fraction [-]
    S      : source erodibility factor [-]
    s_p    : scaling factor of the bin [-]
    C      : scaling constant [kg s^2 m^-5]

    Returns
    -------
    F_p : dust emission flux of the bin [kg m^-2 s^-1]
    """
    # --- soil moisture adjusted threshold (Ginoux 2001) ----------------------
    gwet_clamped = max(gwet, 1.0e-3)
    u_thresh = max(u_t * (1.2 + 0.2 * math.log10(gwet_clamped)), 0.0)

    # --- combined emission mask: land, not too wet, wind above threshold -----
    emit_mask = oro and (gwet < 0.5) and (w10m > u_thresh)

    # --- wind excess and lake fraction correction ----------------------------
    wind_excess = w10m - u_thresh if emit_mask else 0.0  # [m/s]
    lake_factor = 1.0 - frlake  # [-]

    # --- emission flux -------------------------------------------------------
    base_flux = C * S * lake_factor * w10m**2 * wind_excess  # [kg m^-2 s^-1]
    F_p = base_flux * s_p

    return F_p  # [kg m^-2 s^-1]


def _kernel(t: SimpleNamespace, molecular_weight: float) -> Callable[..., None]:
    """Returns the function that emits dust at the surface of a column.

    `molecular_weight` is the mean molecular weight of the dust that is emitted
    [kg mol-1].
    """
    # Bin parameters (QUACS: from the size classes of the `DustSource`)
    radius = t.radius  # effective particle radius per bin [m]
    radius_lower, radius_upper = t.radius_lower, t.radius_upper  # bin boundaries [m]
    s_p = t.s_p  # per-bin scaling factor [-]
    C = t.C  # empirical scaling constant [kg s^2 m^-5]
    n_bins = radius.size

    def emit(
        column: Column,
        dust: Particles,
        emission_flux: Variable,
        wind_speed_10m: variables.wind_speed_10m,
        soil_wetness: variables.soil_wetness,
        is_land: variables.is_land,
        lake_fraction: variables.lake_fraction,
        erodibility: variables.dust_source_erodibility,
        air_density: variables.air_mass_density,
        layer_thickness: variables.layer_thickness,
        time_step: Annotated[float, variables.time_step],
    ) -> None:
        # The column starts at the surface, so these are for the lowest grid cell. Host
        # applications may hold single precision values.
        w10m = float(wind_speed_10m.get())
        gwet = float(soil_wetness.get())
        oro = is_land.get()
        frlake = float(lake_fraction.get())
        S = float(erodibility.get())
        rhoa = float(air_density.get())

        for n in range(n_bins):
            # (QUACS: the particle density of the bin is that of the dust that the aerosol
            # has with the radii of the bin, or of new dust where it has none.)
            rhop = dust.density(radius_lower[n], radius_upper[n])
            u_t = threshold_velocity(radius[n], rhop, rhoa)
            F_p = dust_emission(w10m, u_t, gwet, oro, frlake, S, s_p[n], C)
            emission_flux.set(F_p, n)

        # QUACS runtime converts to tendency: dx/dt = F_p / (rho_air * dz)
        # (QUACS: the aerosol holds amounts per volume of air [mol m-3], so the dust
        # emitted in the time step is F_p * dt / (dz * molecular weight). It is added
        # after the flux of every bin is known, so that the dust added in one bin does
        # not change the particle density that another bin is calculated with.)
        per_flux = time_step / (float(layer_thickness.get()) * molecular_weight)
        for n in range(n_bins):
            dust.add_particles(
                emission_flux.get(n) * per_flux, radius_lower[n], radius_upper[n]
            )

    return emit


class GinouxDustEmission:
    """Adds the dust that the wind lifts from the surface to an aerosol, in the grid cell
    at the surface.

    `aerosol`: the state of the aerosol that the dust is added to.
    `phase`: the phase of the aerosol that the dust is added to, or its name.
    `composition`: the mole fraction of each species of the phase in the dust that is
                   emitted, by the species or its name.
    `source`: the size classes that the dust is emitted in, and the tuning of the
              emissions.

    The scheme does not use the sections or modes of the aerosol. The aerosol places
    the dust of each size class in the sections or modes that take particles of those
    radii, so it must take particles of every radius of the size classes.

    `emission_flux` is the variable for the emission flux of each size class
    [kg m-2 s-1], in the order of the size classes of `source`. It is a hook-scoped
    variable.

    Raises `ValueError` if `source` cannot be used, or the aerosol cannot take the dust.
    """

    name = "ginoux"

    def __init__(
        self,
        aerosol: AerosolState,
        phase: Any,
        composition: Mapping[Any, float],
        source: DustSource = GOCART2G,
    ) -> None:
        validate(source)
        self.tables = tables(source)
        self._dust = aerosol.particles(phase, composition)
        self.emission_flux = define(
            "dust_emission_flux",
            PerSurfaceCell[float],
            units="kg m-2 s-1",
            description="Dust emission flux for each size class",
            hook_scoped=True,
            extra_dimension=len(source.size_classes),
        )
        self._kernel = _kernel(self.tables, self._dust.molecular_weight)

    def register_variables(self) -> list[VariableSpec]:
        return [
            *(definition.read_only() for definition in INPUTS),
            *self._dust.update(),
            self.emission_flux.own(),
        ]

    def run(self, state: QuacsState) -> None:
        state.for_each_column(
            self._kernel, dust=self._dust, emission_flux=self.emission_flux
        )

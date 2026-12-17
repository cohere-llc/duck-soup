# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Wesely parameterization for dry deposition rates

Python implementation of the Wesely (1989) gas dry deposition scheme, as in CAM
(mo_drydep.F90). The aerodynamic resistance follows Walcek et al. (1986).
"""

import math
from collections.abc import Callable, Iterable, Mapping
from types import SimpleNamespace
from typing import Annotated, Any

from quacs import PerCell, QuacsState, VariableSpec, define
from quacs.accessors import Column, Variable
from quacs.variables import Definition

from duck_soup.common import variables

from ._helpers import INPUTS, loss_reaction_name, tables, validate
from .constants import GRAV, LARGE, P00, R_DRY, RIC, ROVCP, TMELT, VONKAR
from .types import LandCoverSet


def _physics(t: SimpleNamespace) -> tuple[Callable[..., int], Callable[..., float]]:
    """Compiles the calculations of the scheme, with the tables as constants.

    Returns a function for the season, and one for the deposition velocity [m s-1].
    """
    # -----------
    # WESELY LOOKUP TABLES
    # Table 1 from Wesely, Atmos. Environment, 1989, p1293
    # Table 2 from Sheih et al. and Walcek et al. (1986)
    # ---------
    # (QUACS: each table is indexed by [land cover category of the host application,
    # season]. The values and their full descriptions are in the `LandCoverSet`, in the
    # field named after each table below.)

    # LARGE = 1.0e36: effectively infinite resistance = zero deposition.
    # It's a pragmatic choice from the original Fortran
    # Physically: when ri = 1e36 for urban land in summer, it means urban surfaces have no
    # stomata. There's no biological uptake pathway. Correct , cities don't photosynthesize.

    # ri: minimum stomatal resistance [s/m]
    ri = t.ri  # minimum_stomatal_resistance

    # rlu: resistance of leaves in upper canopy [s/m]
    rlu = t.rlu  # upper_canopy_leaf_resistance

    # rac: aerodynamic resistance to lower canopy [s/m]
    rac = t.rac  # canopy_aerodynamic_resistance

    # roughness lengths z0 [m] per season * land type (from Wesely/Walcek)
    z0 = t.z0  # roughness_length

    # rgss & rgso : ground surface resistance for SO2 and O3 [s/m]
    # Wesely defined one table refrence for SO2 and one for O3,
    # Then for any other gas, you interpolate between these two extremes using Henry's Law
    # (H*) and reactivity (f0).
    # as: Rgs_gas = cts + 1 / (H* / (1e5 * rgss) + f0 / rgso)

    # rgss: ground surface resistance for SO2 [s/m]
    # enforce minimum of 1 s/m
    # original Wesely table has rgss = 0 for water and wetland, but 0 resistance would give
    # unphysical infinite Vd in the formula
    # (QUACS: the minimum is applied where rgss is used, in `surface_resistance`.)
    rgss = t.rgss  # ground_resistance_soluble

    # rgso: ground surface resistance for O3 [s/m]
    rgso = t.rgso  # ground_resistance_reactive

    # rcls: lower canopy resistance for SO2 [s/m]
    rcls = t.rcls  # lower_canopy_resistance_soluble

    # rclo: lower canopy resistance for O3 [s/m]
    rclo = t.rclo  # lower_canopy_resistance_reactive

    known, water = t.known, t.water

    # SEASON DETERMINATION
    # Based on month and hemisphere (simplified from CAM index_season_lai)
    season_of, snow_season, snow_threshold = (
        t.season_of,
        t.snow_season,
        t.snow_threshold,
    )

    # GAS SPECIES TABLE
    # Effective Henry's Law coefficients and reactivity factors
    # Source: seq_drydep_mod.F90, extended from Wesely (1989)
    # (QUACS: these are indexed by species, and come from the species definitions.)
    #
    # f0 (reactivity) : reactivity factor (dimensionless,0-1); 1 = highly reactive like O3
    #                   How chemically reactive the gas is, specifically toward biological
    #                   surfaces.
    # drat (diffusivity) : diffusivity ratio D_H2O/D_x = sqrt(M_species / M_H2O)
    #                      it tells you how fast this gas diffuses relative to water vapor.
    #                      used in Rb and Rsmx
    #                      D_H2O/D_x = sqrt(M_x / M_H2O)  [Wesely 1989, Table 2 footnote].
    reactivity, diffusivity, velocity_factor = (
        t.reactivity,
        t.diffusivity,
        t.velocity_factor,
    )
    mesophyll, reference = t.mesophyll, t.reference
    wet_limit, wet_parallel, wet_override = t.wet_limit, t.wet_parallel, t.wet_override

    # Soil moisture tables for H2 and CO deposition (from Sanderson et al. 2003)
    # The quadratic formula: dv_soil = h2_c[lt] + soilw * (h2_b[lt] + soilw * h2_a[lt])
    # is a polynomial fit to measured soil uptake vs soil moisture. These coefficients are
    # per land type
    # (QUACS: h2_a, h2_b and h2_c are soil[i, c, 0], soil[i, c, 1] and soil[i, c, 2], from
    # the `soil_uptake` of species `i`.)
    has_soil, soil, soil_factor = t.has_soil, t.soil, t.soil_factor
    soil_log, soil_active = t.soil_log, t.soil_active

    # PAN special parameters (JFL modification)
    # The special exponential saturation formula is:
    # Rsmx = 1 / (c0 * (1 - exp(-k * dewm * rs * drat * 1e-2)))
    # at high stomatal resistance, PAN deposition reaches a maximum set by c0.
    # The k parameter controls how fast it saturates.
    # This is purely empirical, fitted to match observations.
    # (QUACS: c0_pan and k_pan are lamarque[i, c, 0] and lamarque[i, c, 1], from the
    # `lamarque_uptake` of species `i`.)
    has_lamarque, lamarque, lamarque_active = (
        t.has_lamarque,
        t.lamarque,
        t.lamarque_active,
    )

    def season_index(month, latitude, snow_depth):
        """Determine Wesely season index from month, latitude and snow.

        month      : 1-12
        latitude   : latitude, positive = Northern Hemisphere
        snow_depth : snow depth [m]
        """
        # Wesely's 5 seasons don't map to calendar seasons, they map to vegetation states.
        # Midsummer (season 0) means lush, actively photosynthesizing vegetation.
        # Late autumn (season 2) means dead leaves but no snow.
        if month < 1 or month > 12:
            raise ValueError("The month must be from 1 to 12.")
        # Snow check first: If snow depth >0.01 m (1 cm), override everything -> winter
        # (season 3).
        # Snow covers all vegetation, ground is frozen, nothing is photosynthesizing
        # The 0.01 m threshold comes from CAM, it's the min meaningful snow depth that
        # actually affects surface properties.
        # (QUACS: the threshold and the season are the `snow_depth_threshold` and
        # `snow_season` of the `LandCoverSet`.)
        if snow_season >= 0 and snow_depth > snow_threshold:
            return snow_season  # winter/snow regardless of month
        # Southern Hemisphere: shift by 6 months to flip seasons
        # In the Southern Hemisphere, July is winter, January is summer.
        # This is a simplification, real models use LAI (leaf area index) data to determine
        # season per grid cell.
        # Our code uses this simple month/lat approach as a reasonable standalone
        # approximation.
        return season_of[0 if latitude >= 0.0 else 1, month - 1]

    def aerodynamics(c, s, wind, t_air, p_air, q, t_sfc, p_sfc):
        """Compute aerodynamic resistance Ra [s/m] and friction velocity u* [m/s] for
        land cover category `c` in season `s`.

        Based on Walcek et al. (1986) and Monin-Obukhov similarity theory
        Translated from drydep_xactive in mo_drydep.F90

        Method: Walcek et al.(1986)/Wesely (1989)
        - Richardson number stability
        - Per-land-type u* calculation
        - Monin-Obukhov length for stability correction

        wind  : wind speed at lowest level [m/s]
        t_air : air temperature at lowest level [K]
        p_air : pressure at lowest level [Pa]
        q     : specific humidity [kg/kg]
        t_sfc : surface temperature [K]
        p_sfc : surface pressure [Pa]
        """
        # von Karman constant (0.4 everywhere on Earth) in turbulence theory, appears in the
        # logarithmic wind profile: u(z) = (u*/κ) * ln(z/z0).
        # ROVCP = R_dry / Cp is dry adiabatic lapse rate factor to compute potential
        # temperature (T corrected for P): θ = T × (P0/P)^(R/Cp).
        # RIC = 0.2: The critical Richardson number above which turbulence is completely
        # suppressed.
        # If Ri > 0.2, the atmosphere is so stable that wind shear can't maintain turbulence.
        # This caps our Ri calculation to prevent mathematical issues.

        va = max(0.01, wind)
        moist = 1.0 + 0.61 * q

        # Virtual potential temperatures
        tha = t_air * (P00 / p_air) ** ROVCP * moist  # of air at lowest level
        thg = t_sfc * (P00 / p_sfc) ** ROVCP * moist  # of the ground surface

        # Potential temperature removes the effect of compression. as you go up, pressure
        # drops, air expands and cools.
        # Potential temperature is what the temperature would be at reference pressure
        # P0=100,000 Pa.
        # "Virtual" means corrected for moisture. Moist air is lighter than dry air and The
        # (1 + 0.61*q) factor accounts for this.
        # Without it you'd be comparing temperatures of different air densities.
        # Why do we care? We need to know if the atmosphere is stable or unstable
        # whether the air near the ground is buoyant (warmer than above= unstable,
        # convective mixing) or suppressed (cooler than above= stable, laminar).
        #     If tha > thg: air is warmer than surface -> stable (surface is cold, doesn't
        #                   heat air)
        #     If tha < thg: surface is warmer -> unstable (heated air rises, mixing enhanced)

        # Height of lowest level from hypsometric equation
        z = max(-R_DRY / GRAV * t_air * moist * math.log(p_air / p_sfc), 1.0)

        # it converts pressure difference between surface and lowest level to an actual
        # height.
        # pressure decreases approximately exponentially with height. The scale height is
        # H = RT/g ~ 8.5 km.
        # we need it to compute the Richardson number (stability measure) which requires
        # knowing the vertical distance over which T and wind change.

        # Richardson number ( the ratio of buoyancy forces to inertial (wind) forces)
        # Caps Richardson number at 0.2, above this, turbulence collapses and the log-law
        # breaks down mathematically
        ribn = min(z * GRAV * (tha - thg) / thg / (va * va), RIC)
        # A boolean variable used throughout the rest of the function to choose between
        # stable and unstable eq.
        unstable = ribn < 0.0

        # Ri < 0: surface warmer than air -> unstable -> buoyancy-driven mixing -> LOWER Ra
        #         (more turbulent transport)
        # Ri > 0: surface cooler than air -> stable -> mixing suppressed -> HIGHER
        # Ri = 0: neutral conditions

        # Grid-averaged roughness length (geometric mean weighted by land fraction)
        # (QUACS: each column has one land cover category, so this is the roughness length
        # of that category.)
        z0_c = z0[c, s]
        if z <= z0_c:
            raise ValueError(
                "The lowest grid cell is not above the roughness length of the surface."
            )

        # Grid-average u*u (assumed constant across land types — Walcek 1986)
        # Friction velocity computation: cvarb = k / ln(z/z0) -> how strongly the surface
        # slows down the wind
        # The Businger-Dyer stability functions:
        # the 9.4, 7.4, 4.7 coefficients from the 1968 Kansas field experiments, universal
        # constants in surface-layer meteorology
        cvar = VONKAR / math.log(z / z0_c)
        if unstable:
            b = 9.4 * cvar**2 * math.sqrt(abs(ribn) * z / z0_c)
            ustar = cvar * va * math.sqrt(1.0 - 9.4 * ribn / (1.0 + 7.4 * b))
        else:
            ustar = cvar * va / (1.0 + 4.7 * ribn)
        uustar = va * ustar

        # The product u×u* is assumed constant across all land types (Walcek et al. 1986
        # assumption).
        # simplification is that even though different land types have different roughness,
        # the total turbulent momentum flux is the same.

        # Per-land-type u*, Ra (From Monin-Obukhov similarity theory)
        if water[c]:
            # water — dynamic z0 (Charnock relation)
            # Iterative: start with grid-average ustar
            ustar = math.sqrt(max(0.0, uustar * cvar))
            z0_c = 0.016 * ustar**2 / GRAV + 1.5e-5 / (9.1 * max(ustar, 1.0e-6))
        z0_c = max(z0_c, 1.0e-6)
        cvar = VONKAR / math.log(z / z0_c)
        b = 9.4 * cvar**2 * math.sqrt(abs(ribn) * z / z0_c)

        # Monin-Obukhov length (xmol)
        hvar = (va / 0.74) * (tha - thg) * cvar**2
        if unstable:
            ustar = math.sqrt(
                max(0.0, cvar * uustar * math.sqrt(1.0 - 9.4 * ribn / (1.0 + 7.4 * b)))
            )
            h = hvar * (1.0 - 9.4 * ribn / (1.0 + 5.3 * b))
        else:
            ustar = math.sqrt(max(0.0, cvar * uustar / (1.0 + 4.7 * ribn)))
            h = hvar / (1.0 + 4.7 * ribn) ** 2
        if abs(h) < 1.0e-10:
            h = 1.0e-10
        xmol = thg * ustar**2 / (VONKAR * GRAV * h)

        # Stability correction for Ra (psih)
        zovl = z / xmol
        if xmol < 0.0:  # unstable
            zovl = max(-1.0, zovl)
            psih = math.exp(
                0.598 + 0.39 * math.log(-zovl) - 0.09 * math.log(-zovl) ** 2
            )
        else:  # stable
            psih = -5.0 * min(1.0, zovl)
        ra = max(0.0, (VONKAR - psih * cvar) / (max(ustar, 1.0e-6) * VONKAR * cvar))
        return ra, ustar

    def surface_resistance(i, c, s, heff, t_sfc, p_sfc, q, solar, rain, soilw):
        """Compute bulk surface (canopy) resistance Rc for a gas species
        following Wesely (1989) parallel pathway resistance network:

            Rc = 1 /(1/Rsmx +1/Rlu +1/(Rdc+Rcl)+1/(Rac+Rgs))

        where:
            Rsmx = stomatal + mesophyll resistance
            Rlu  = upper canopy cuticular resistance
            Rdc  = lower canopy aerodynamic resistance
            Rcl  = lower canopy resistance
            Rac  = in-canopy aerodynamic resistance (from table)
            Rgs  = ground surface resistance

        Special cases: O3, SO2 (no mesophyll), H2/CO (soil moisture),
                       PAN (exponential formula), dew/rain (x3 stomatal)

        Translated from species_loop1/2/3 in drydep_xactive (mo_drydep.F90)

        i     : species index
        c     : land cover category of the host application
        s     : Wesely season index
        heff  : effective Henry's Law [M/atm]
        t_sfc : surface temperature [K]
        p_sfc : surface pressure [Pa]
        q     : specific humidity [kg/kg]
        solar : shortwave at surface [W/m2]
        rain  : rainfall rate [m/s]
        soilw : soil moisture fraction

        Returns Rc [s/m]
        """
        tc = t_sfc - TMELT  # Celsius

        # Detect surface dew: occurs when surface specific humidity >= saturation.
        # From drydep_xactive in mo_drydep.F90.
        dew = False
        if t_sfc >= TMELT:
            es = 611.0 * math.exp(5414.77 * tc / (TMELT * t_sfc))
            ws = 0.622 * es / (p_sfc - es)
            dew = ws / (1.0 + ws) <= q
        # Detect dew and rain
        wet = dew or rain > 1.0e-7

        # Dew/rain multiplier for stomatal resistance
        dewm = 3.0 if wet else 1.0

        # Stomatal resistance multiplier (solar/temperature dependent), Jarvis (1976)
        # multiplicative stomatal model
        # The full stomatal resistance is Rst = ri[season,lt] * crs
        if t_sfc > TMELT and t_sfc < 313.15:
            crs = (1.0 + (200.0 / (solar + 0.1)) ** 2) * (
                400.0 / max(tc * (40.0 - tc), 1.0)
            )
        else:
            crs = LARGE  # no stomatal uptake outside temp range

        # Solar radiation term: (1 + (200/(solar+0.1))^2)-
        # High solar (400 W/m2) -> small multiplier (crs)-> LOW resistance -> stomata OPEN
        # Low solar (10 W/m)) -> large multiplier -> HIGH resistance -> stomata CLOSED
        # Temperature term: 400/(tc *(40-tc)). This parabolic temperature response peaks at
        # 20C and goes to zero at 0C and 40C
        # — matching known plant physiology.

        # Lower canopy aerodynamic resistance (solar dependent)
        # slope = 0.0: flat terrain assumption
        # (QUACS: so the slope term, / (1.0 + 1000.0 * slope), is left out.)
        rdc = 100.0 * (1.0 + 1000.0 / (solar + 10.0))

        # Frost correction factor
        cts = 1000.0 * math.exp(-tc - 4.0)
        f0, drat = reactivity[i], diffusivity[i]

        # Ground resistance (Henry's law + reactivity weighted)
        rgsx = cts + 1.0 / (
            heff / (1.0e5 * max(rgss[c, s], 1.0)) + f0 / max(rgso[c, s], 1.0)
        )

        # Special: H2, CO, CH4 — soil moisture dependent
        # (QUACS: the species with a `soil_uptake`.)
        if has_soil[i]:
            # urban, water, desert, winter: rgsx = LARGE
            # (QUACS: the coefficients of urban, water and desert are zero, and winter is
            # one of the `inactive_seasons`.)
            rgsx = LARGE
            if soil_active[i, s]:
                sw = max(0.1, min(soilw, 0.3))
                if soil_log[i, c]:  # range land (QUACS: `log_soil_moisture`)
                    sw = math.log(sw)
                dv = soil[i, c, 2] + sw * (soil[i, c, 1] + sw * soil[i, c, 0])
                if dv > 0.0:
                    # fact_h2 = {"CO": 1.0, "H2": 0.5, "CH4": 50.0}
                    # (QUACS: the `resistance_factor` of the species.)
                    rgsx = soil_factor[i] / (dv * 1.0e-4)
                # else: no soil uptake for this land type

        # water — no canopy resistances
        rsmx = LARGE
        rlux = LARGE
        rclx = LARGE
        if not water[c]:
            # Stomatal + mesophyll (Rsmx)
            rs = ri[c, s] * crs
            rsmx = dewm * rs * drat

            # Mesophyll resistance (Rm). inside the leaf
            # no mesophyll resistance for O3 and SO2
            # for other gases Rm = 1 / (H*/3000 + 100 * f0)
            # the more soluble (high H*) or reactive (high f0) the gas, the lower Rm.
            # constants 3000 and 100 are empirical fitting parameters.
            # (QUACS: `mesophyll_resistance` of the species.)
            if mesophyll[i]:
                rsmx += 1.0 / (heff / 3000.0 + 100.0 * f0)

            # Special: PAN stomatal (JFL modification)
            # (QUACS: the species with a `lamarque_uptake`. It is not used in winter, which
            # is one of the `inactive_seasons`.)
            if has_lamarque[i] and lamarque_active[i, s]:
                dv = lamarque[i, c, 0] * (
                    1.0 - math.exp(-lamarque[i, c, 1] * dewm * rs * drat * 1.0e-2)
                )
                if dv > 0.0:
                    rsmx = 1.0 / dv

            # Lower canopy resistance (Rcl)
            rclx = cts + 1.0 / (
                heff / (1.0e5 * max(rcls[c, s], 1.0)) + f0 / max(rclo[c, s], 1.0)
            )

            # Upper canopy cuticular resistance (Rlu)
            rlux = cts + rlu[c, s] / (1.0e-5 * heff + f0)

            # Special O3 dew/rain corrections to Rlu
            #     has_dew  : rlux = 3000.0 * rlu[s, lt] / (1000.0 + rlu[s, lt])
            #     has_rain : rlux = 3000.0 * rlu[s, lt] / (1000.0 + 3.0 * rlu[s, lt])
            #     rclx = cts + rclo[s, lt]
            # Special SO2 dew/rain corrections
            #     has_dew  : rlux = 100.0
            #     has_rain : rlux = 15.0 * rlu[s, lt] / (5.0 + 3.0e-3 * rlu[s, lt])
            #     rclx = cts + rcls[s, lt]
            # (QUACS: the species with a `reference`: 1 for SO2 and 2 for O3 in Wesely. The
            # formulas above are the `dew` and `rain` of each species. They are either
            # `limit`, or 1 / (1 / limit + 1 / (3 * rlu)) with `dry_leaf_pathway`.)
            if reference[i] != 0:
                if wet and t_sfc > TMELT:
                    k = 0 if dew else 1
                    rlux = wet_limit[i, k]
                    if wet_parallel[i, k]:
                        rlux = 1.0 / (1.0 / wet_limit[i, k] + 1.0 / (3.0 * rlu[c, s]))
                rclx = cts + (rcls[c, s] if reference[i] == 1 else rclo[c, s])
                rlux = cts + rlux
                # SO2 on urban land with dew
                # (QUACS: the `wet_leaf_overrides` of the species.)
                if wet and not math.isnan(wet_override[i, c]):
                    rlux = wet_override[i, c]

        # In-canopy aerodynamic resistance from table: rac
        # 4 Parallel pathway Rc (Wesely eq.)
        rc = 1.0 / (
            1.0 / max(rsmx, 1.0)  # Stomatal pathway
            + 1.0 / max(rlux, 1.0)  # Cuticular pathway
            + 1.0 / (rdc + max(rclx, 1.0))  # Lower canopy pathway
            + 1.0 / (rac[c, s] + max(rgsx, 1.0))  # Ground pathway
        )
        # Enforce min Rc of 10 s/m. prevents unrealistically fast deposition (Vd > ~10 cm/s)
        # -unphysical.
        return max(10.0, rc)

    def velocity(
        i, c, s, heff, wind, t_air, p_air, q, t_sfc, p_sfc, solar, rain, soilw
    ):
        """Compute Wesely (1989) gas dry deposition velocity for a single species.

        This is the  CAM implementation translated to Python.

        i     : species index
        c     : land cover category of the host application
        s     : Wesely season index
        heff  : Henry's Law coefficient at sfc_temp [M/atm]
                Henry's Law constant changes with temperature. Gases become less soluble
                as temperature increases
        wind  : wind speed at lowest level [m/s]
        t_air : air temperature at lowest level [K]
        p_air : pressure at lowest level [Pa]
        q     : specific humidity [kg/kg]
        t_sfc : surface temperature [K]
        p_sfc : surface pressure [Pa]
        solar : shortwave at surface [W/m2]
        rain  : rainfall rate [m/s]
        soilw : soil moisture fraction [0-1]

        Returns Vd : deposition velocity [m/s]
        """
        if c < 0 or c >= known.size or not known[c]:
            raise ValueError(
                "A column has a land cover category with no Wesely land cover type."
            )

        # Ra and Rb
        ra, ustar = aerodynamics(c, s, wind, t_air, p_air, q, t_sfc, p_sfc)

        # Quasi-laminar resistance coefficient (diffusivity-dependent)
        # Sc^(2/3) approximation from boundary layer theory (Brutsaert 1979, Massman 1999).
        # (QUACS: crb = (VONKAR / 2.0) * drat**0.666 and
        # rb = (2.0 / (VONKAR * max(ustar, 1e-6))) * crb, as one expression.)
        rb = diffusivity[i] ** 0.666 / max(ustar, 1.0e-6)

        # Rc, full Wesely parallel pathways
        rc = surface_resistance(i, c, s, heff, t_sfc, p_sfc, q, solar, rain, soilw)

        # Special post-processing from CAM
        # MPAN = PAN / 3
        # Special: SO2 * 2 bias correction (JFL empirical fix in CAM) - Wesely scheme
        # underpredicts SO2 dep over the US and Europe relative to meas.
        # (QUACS: the `velocity_factor` of the species.)
        return velocity_factor[i] / (ra + rb + rc)

    return season_index, velocity


def _kernel(
    henry: Callable[..., float],
    season_index: Callable[..., int],
    velocity: Callable[..., float],
) -> Callable[..., None]:
    """Returns the function that sets the loss rate of one species for a column."""

    def deposit(
        column: Column,
        loss_rate_constant: Variable,
        air_temperature: variables.air_temperature,
        air_pressure: variables.air_pressure,
        wind_speed: variables.wind_speed,
        specific_humidity: variables.specific_humidity,
        layer_thickness: variables.layer_thickness,
        surface_temperature: variables.surface_temperature,
        surface_pressure: variables.surface_pressure,
        shortwave: variables.surface_downward_shortwave_flux,
        snow_depth: variables.snow_depth,
        soil_moisture: variables.soil_moisture,
        precipitation_rate: variables.precipitation_rate,
        land_cover: variables.land_cover,
        latitude: variables.latitude,
        month: Annotated[int, variables.month],
        species_index: int,
    ) -> None:
        # The column starts at the surface, so these are for the lowest grid cell. Host
        # applications may hold single precision values.
        t_sfc = float(surface_temperature.get())
        season = season_index(month, float(latitude.get()), float(snow_depth.get()))
        vd = velocity(
            species_index,
            land_cover.get(),
            season,
            henry(t_sfc),
            float(wind_speed.get()),
            float(air_temperature.get()),
            float(air_pressure.get()),
            float(specific_humidity.get()),
            t_sfc,
            float(surface_pressure.get()),
            float(shortwave.get()),
            float(precipitation_rate.get()),
            float(soil_moisture.get()),
        )
        loss_rate_constant.set(vd / float(layer_thickness.get()))

    return deposit


class WeselyDeposition:
    """Sets the rate constant [s-1] for each dry deposition reaction in the grid
    cell at the surface, for a chemistry solver to apply. The rate constants are zero
    everywhere else.

    `species`: the variable definitions of the species that are deposited. Each needs
               a `wesely` property, `molecular_weight_kg_mol`, and
               `effective_Henrys_Law_Constant`.
    `land_cover`: the properties of the land cover types.
    `categories`: the land cover type of `land_cover` for each land cover category
                  number of the host application.

    `rate_constants` has the loss rate constant variable for each reaction, by the
    name of the reaction. They are hook-scoped variables, named by `loss_reaction_name`.

    Raises `ValueError` if a species or the land cover is missing something that the
    scheme uses.
    """

    name = "wesely"

    def __init__(
        self,
        species: Iterable[Definition],
        land_cover: LandCoverSet[Any, Any],
        categories: Mapping[int, Any],
    ) -> None:
        self._species = list(species)
        validate(self._species, land_cover, categories)
        self.tables = tables(self._species, land_cover, categories)
        season_index, velocity = _physics(self.tables)
        self.rate_constants: dict[str, Definition] = {
            definition.name: define(
                loss_reaction_name(definition),
                PerCell[float],
                units="s-1",
                description=f"Dry deposition loss rate constant for {definition.name}",
                hook_scoped=True,
                is_rate_constant=True,
                expected_range=(0, 1),
            )
            for definition in self._species
        }
        self._kernels = [
            _kernel(definition.effective_Henrys_Law_Constant, season_index, velocity)
            for definition in self._species
        ]

    def register_variables(self) -> list[VariableSpec]:
        return [
            *(definition.read_only() for definition in INPUTS),
            *(rc.own() for rc in self.rate_constants.values()),
        ]

    def run(self, state: QuacsState) -> None:
        for index, (kernel, rate_constant) in enumerate(
            zip(self._kernels, self.rate_constants.values(), strict=True)
        ):
            state.for_each_column(
                kernel, loss_rate_constant=rate_constant, species_index=index
            )

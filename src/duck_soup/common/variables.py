# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Variables used by the Chapman parameterizations."""

from quacs import PerCell, PerColumn, PerDomain, PerSurfaceCell

from duck_soup.common.constants import GAS_CONSTANT, PI

_temperature_range = (180, 350)
_pressure_range = (1, 105000)


class latitude(PerColumn[float]):
    """Latitude"""

    units = "rad"
    expected_range = (-PI / 2, PI / 2)


class time_step(PerDomain[float]):
    """Model time step"""

    units = "s"
    expected_range = (1, 3600)


class air_temperature(PerCell[float]):
    """Air temperature"""

    units = "K"
    expected_range = _temperature_range


class air_pressure(PerCell[float]):
    """Air pressure"""

    units = "Pa"
    expected_range = _pressure_range


class air_density(PerCell[float]):
    """Amount of air per volume"""

    units = "mol m-3"
    expected_range = (
        p / (t * GAS_CONSTANT) for p, t in zip(_pressure_range, _temperature_range)
    )


class air_mass_density(PerCell[float]):
    """Mass of air per volume"""

    units = "kg m-3"
    expected_range = (1e-10, 2)


class dry_air_density(PerCell[float]):
    """Mass of dry air per volume"""

    units = "kg m-3"
    expected_range = (1e-10, 2)


class wind_speed(PerCell[float]):
    """Horizontal wind speed"""

    units = "m s-1"
    expected_range = (0, 100)


class wind_speed_10m(PerSurfaceCell[float]):
    """Horizontal wind speed 10 m above the surface"""

    units = "m s-1"
    expected_range = (0, 50)


class specific_humidity(PerCell[float]):
    """Mass of water vapor per mass of moist air"""

    units = "kg kg-1"
    expected_range = (1e-10, 0.99)


class layer_thickness(PerCell[float]):
    """Height of a grid cell, from its lower to its upper interface"""

    units = "m"
    expected_range = (5, 50000)


class surface_temperature(PerSurfaceCell[float]):
    """Temperature of the ground or water surface"""

    units = "K"
    expected_range = (180, 350)


class surface_pressure(PerSurfaceCell[float]):
    """Air pressure at the surface"""

    units = "Pa"
    expected_range = (500, 105000)


class surface_downward_shortwave_flux(PerSurfaceCell[float]):
    """Downward shortwave radiation at the surface"""

    units = "W m-2"
    expected_range = (0, 1000)


class snow_depth(PerSurfaceCell[float]):
    """Depth of the snow on the ground"""

    units = "m"
    expected_range = (0, 10)


class soil_moisture(PerSurfaceCell[float]):
    """Volume of water per volume of soil, near the top of the soil"""

    units = "m3 m-3"
    expected_range = (0, 1)


class soil_wetness(PerSurfaceCell[float]):
    """Wetness of the soil near its top, from 0 for dry soil to 1 for saturated soil"""

    units = "1"
    expected_range = (0, 1)


class precipitation_rate(PerSurfaceCell[float]):
    """Rate of rainfall at the surface, as a depth of water per time"""

    units = "m s-1"
    expected_range = (0, 1e-3)


class land_cover(PerSurfaceCell[int]):
    """Land cover category of the surface, as the host application numbers them"""

    units = "1"


class is_land(PerSurfaceCell[bool]):
    """Whether the surface is land, and not ocean or sea ice"""

    units = "1"


class lake_fraction(PerSurfaceCell[float]):
    """Fraction of the surface that is covered by lakes"""

    units = "1"
    expected_range = (0, 1)


class dust_source_erodibility(PerSurfaceCell[float]):
    """How readily the surface gives up dust to the wind, from 0 for a surface that is
    not a source of dust to 1 for the strongest sources"""

    units = "1"
    expected_range = (0, 1)


class month(PerDomain[int]):
    """Month of the year, from 1 to 12"""

    units = "1"
    expected_range = (1, 12)

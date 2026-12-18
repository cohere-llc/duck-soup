# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""MPAS fields that are only used to derive the variables that parameterizations use."""

from quacs import HOST_SIZED, PerCell, PerInterface, PerSurfaceCell


class theta_m(PerCell[float]):
    """Moist potential temperature: theta * (1 + q_v * R_v / R_d)"""

    units = "K"


class exner(PerCell[float]):
    """Exner function"""

    units = "1"


class pressure_base(PerCell[float]):
    """Base-state pressure"""

    units = "Pa"


class pressure_p(PerCell[float]):
    """Pressure minus the base-state pressure"""

    units = "Pa"


class rho_zz(PerCell[float]):
    """Dry air density divided by the vertical metric term"""

    units = "kg m-3"


class zz(PerCell[float]):
    """Vertical metric term, d(zeta)/dz"""

    units = "1"


class qv(PerCell[float]):
    """Water vapor mass mixing ratio in dry air"""

    units = "kg kg-1"


class uReconstructZonal(PerCell[float]):
    """Eastward wind at the centers of grid cells"""

    units = "m s-1"


class uReconstructMeridional(PerCell[float]):
    """Northward wind at the centers of grid cells"""

    units = "m s-1"


class u10(PerSurfaceCell[float]):
    """Eastward wind 10 m above the surface"""

    units = "m s-1"


class v10(PerSurfaceCell[float]):
    """Northward wind 10 m above the surface"""

    units = "m s-1"


class zgrid(PerInterface[float]):
    """Height of the interfaces between grid cells above mean sea level"""

    units = "m"


class smois(PerSurfaceCell[float]):
    """Volume of water per volume of soil, in each soil layer from the top down"""

    units = "m3 m-3"
    extra_dimension = HOST_SIZED


class isltyp(PerSurfaceCell[int]):
    """Dominant soil category"""

    units = "1"


class vegfra(PerSurfaceCell[float]):
    """Fraction of the surface that is covered by green vegetation"""

    units = "percent"


class rainncv(PerSurfaceCell[float]):
    """Precipitation from the cloud microphysics in the last time step"""

    units = "mm"


class raincv(PerSurfaceCell[float]):
    """Precipitation from the convection scheme in the last time step"""

    units = "mm"

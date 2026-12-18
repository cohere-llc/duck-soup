# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""The land cover types of parameterizations for the land use categories of MPAS."""

from duck_soup.parameterizations.dry_deposition.wesely import LandCoverTypes as Wesely

# The Wesely land cover type for each category of the MODIFIED_IGBP_MODIS_NOAH land use
# data, which is the default of MPAS (`config_landuse_data`). MPAS holds the dominant
# category of each column in `ivgtyp`, and treats 0 (no data) as water.
MODIS_TO_WESELY = {
    0: Wesely.WATER,
    1: Wesely.CONIFEROUS,  # Evergreen Needleleaf Forest
    2: Wesely.DECIDUOUS,  # Evergreen Broadleaf Forest
    3: Wesely.DECIDUOUS,  # Deciduous Needleleaf Forest
    4: Wesely.DECIDUOUS,  # Deciduous Broadleaf Forest
    5: Wesely.MIXED_FOREST,  # Mixed Forests
    6: Wesely.RANGE,  # Closed Shrublands
    7: Wesely.ROCKY,  # Open Shrublands
    8: Wesely.RANGE,  # Woody Savannas
    9: Wesely.RANGE,  # Savannas
    10: Wesely.RANGE,  # Grasslands
    11: Wesely.WETLAND,  # Permanent Wetlands
    12: Wesely.AGRICULTURAL,  # Croplands
    13: Wesely.URBAN,  # Urban and Built-Up
    14: Wesely.MIXED_RANGE,  # Cropland/Natural Vegetation Mosaic
    15: Wesely.BARREN,  # Snow and Ice
    16: Wesely.BARREN,  # Barren or Sparsely Vegetated
    17: Wesely.WATER,  # Water
    18: Wesely.ROCKY,  # Wooded Tundra
    19: Wesely.ROCKY,  # Mixed Tundra
    20: Wesely.BARREN,  # Barren Tundra
    21: Wesely.WATER,  # Lake
}

# The category of lakes
LAKE = 21

# The category of the land that dust is emitted from: Barren or Sparsely Vegetated
BARREN = 16

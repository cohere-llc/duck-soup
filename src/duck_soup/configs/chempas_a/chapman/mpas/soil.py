# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Properties of the soil categories of MPAS."""

# The volume of water per volume of soil [m3 m-3] that each soil category holds when it
# is saturated, by the number of the category. MPAS holds the dominant category of each
# column in `isltyp`. These are `MAXSMC` of the STATSGO categories (`STAS`) in the
# `SOILPARM.TBL` of MPAS, which the Noah land surface model uses. There is no
# category 0.
POROSITY = (
    1.0,
    0.339,  # 1: Sand
    0.421,  # 2: Loamy Sand
    0.434,  # 3: Sandy Loam
    0.476,  # 4: Silt Loam
    0.484,  # 5: Silt
    0.439,  # 6: Loam
    0.404,  # 7: Sandy Clay Loam
    0.464,  # 8: Silty Clay Loam
    0.465,  # 9: Clay Loam
    0.406,  # 10: Sandy Clay
    0.468,  # 11: Silty Clay
    0.468,  # 12: Clay
    0.439,  # 13: Organic Material
    1.0,  # 14: Water
    0.20,  # 15: Bedrock
    0.421,  # 16: Other (land-ice)
    0.468,  # 17: Playa
    0.200,  # 18: Lava
    0.339,  # 19: White Sand
)

# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
#
# Assumes chempas image has been built locally. See README instructions.
FROM chempas

RUN dnf -y install \
        python3-netcdf4 \
        python3-matplotlib \
    && dnf clean all

COPY . quacs-toy-config

RUN mkdir /output

WORKDIR /mpas

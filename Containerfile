# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
#
# Assumes chempas image has been built locally. See README instructions.
FROM chempas

RUN dnf -y install \
        python3-netcdf4 \
        python3-matplotlib \
    && dnf clean all

ENV MPAS_ROOT=/mpas

COPY . duck-soup

# Install the duck-soup package into the QUACS virtual environment
# that is already active in the base image
RUN /usr/local/quacs-venv/bin/pip install --no-cache-dir "./duck-soup"

RUN mkdir /output

WORKDIR /mpas

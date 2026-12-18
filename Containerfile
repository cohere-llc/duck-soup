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

# The branch has the version number of the last release, so a musica that is already
# installed is removed first. pip would keep it otherwise.
ARG MUSICA_PYTHON_GIT_REF=develop-quackify-musica
RUN /usr/local/quacs-venv/bin/pip uninstall -y musica \
    && /usr/local/quacs-venv/bin/pip install --no-cache-dir \
        --config-settings=cmake.define.MUSICA_ENABLE_TUVX=OFF \
        --config-settings=cmake.define.MUSICA_ENABLE_CARMA=OFF \
        "musica @ git+https://github.com/mattldawson/musica@${MUSICA_PYTHON_GIT_REF}"

COPY . duck-soup

# Install the duck-soup package into the QUACS virtual environment
# that is already active in the base image
RUN /usr/local/quacs-venv/bin/pip install --no-cache-dir "./duck-soup"

RUN mkdir /output

WORKDIR /mpas

#!/usr/bin/env bash
# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
#
# Run a real-data simulation on the 480-km mesh, with the MPAS physics and land surface
# model, and a QUACS configuration.
#
# The initial conditions are from the CFSR analysis for 2010-10-23 at 00 UTC, which is
# the sample real-data case from the MPAS-Atmosphere website. The analysis is downloaded
# the first time this script is run (81 MB).
#
# Unlike the idealized cases, this one has land cover, soil, snow, radiation and
# near-surface meteorology for the parameterizations to use.
#
# Prerequisites:
#   - init_atmosphere_model and atmosphere_model built
#   - 480-km mesh and static file downloaded (quacs/download_data.sh)
#   - environment variable MPAS_ROOT set to the root MPAS-A folder path
#
# Usage: quacs-toy-config/dry_deposition/run_chempas_config.sh [NPROCS [QUACS_CONFIG]]
#   NPROCS:       number of MPI ranks (default: 1)
#   QUACS_CONFIG: QUACS configuration file (default: chempas_config.py next to this script)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MPAS_DIR="${MPAS_ROOT}"
NPROCS="${1:-1}"
QUACS_CONFIG="$(realpath "${2:-${SCRIPT_DIR}/config.py}")"

MESH="x1.2562"
START_TIME="2010-10-23_00:00:00"
MET_FILE="CFSR:2010-10-23_00"
MET_URL="https://www2.mmm.ucar.edu/projects/mpas/real/cfsr.2010102300.tar.gz"

if [ ! -f "${QUACS_CONFIG}" ]; then
    echo "ERROR: The QUACS configuration ${QUACS_CONFIG} was not found." >&2
    exit 1
fi

# Verify executables exist
for exe in init_atmosphere_model atmosphere_model; do
    if [ ! -x "${MPAS_DIR}/${exe}" ]; then
        echo "ERROR: ${MPAS_DIR}/${exe} not found. Build MPAS first." >&2
        exit 1
    fi
done

# Verify the lookup tables of the MPAS physics exist. Building MPAS links them here.
if [ ! -e "${MPAS_DIR}/LANDUSE.TBL" ]; then
    echo "ERROR: ${MPAS_DIR}/LANDUSE.TBL not found. Build MPAS first." >&2
    exit 1
fi

# Verify mesh exists. The static file has the land cover, soil and terrain of the mesh.
MESH_DIR="${MPAS_DIR}/data"
STATIC_FILE="${MESH_DIR}/${MESH}.static.nc"
if [ ! -f "${STATIC_FILE}" ]; then
    echo "ERROR: ${STATIC_FILE} not found. Run quacs/download_data.sh first." >&2
    exit 1
fi
if [ "${NPROCS}" -gt 1 ] && [ ! -f "${MESH_DIR}/${MESH}.graph.info.part.${NPROCS}" ]; then
    echo "ERROR: The mesh has no partition for ${NPROCS} MPI ranks. It has them for:" >&2
    ls "${MESH_DIR}" | sed -n "s/^${MESH}\.graph\.info\.part\.//p" | sort -n | xargs >&2
    exit 1
fi

# Download the analysis that the initial conditions are made from
if [ ! -f "${MESH_DIR}/${MET_FILE}" ]; then
    echo "=== Downloading the CFSR analysis for ${START_TIME} ==="
    wget -q --show-progress -O "${MESH_DIR}/cfsr.tar.gz" "${MET_URL}"
    tar xzf "${MESH_DIR}/cfsr.tar.gz" -C "${MESH_DIR}"
    rm "${MESH_DIR}/cfsr.tar.gz"
fi

# Create working directory
WORK_DIR="${MPAS_DIR}/data/cfsr_480km"
rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}"

echo "=== Setting up real-data test (CFSR ${START_TIME}, 480-km, ${NPROCS} MPI ranks) ==="

# Link executables, mesh and analysis
ln -sf "${MPAS_DIR}/init_atmosphere_model" .
ln -sf "${MPAS_DIR}/atmosphere_model" .
ln -sf "${STATIC_FILE}" .
ln -sf "${MESH_DIR}/${MET_FILE}" .

# Link graph partition files for this mesh
for f in "${MESH_DIR}"/${MESH}.graph.info.part.*; do
    [ -f "$f" ] && ln -sf "$f" .
done

# Link the lookup tables of the MPAS physics
for f in "${MPAS_DIR}"/*.TBL "${MPAS_DIR}"/*.DBL "${MPAS_DIR}"/*_DATA; do
    [ -e "$f" ] && ln -sf "$f" .
done

# ---- Create init namelist ----
# The static fields are already in the static file, so only the vertical grid and the
# interpolation of the analysis are needed.
cat > namelist.init_atmosphere << EOF
&nhyd_model
    config_init_case = 7
    config_start_time = '${START_TIME}'
/

&dimensions
    config_nvertlevels = 55
    config_nsoillevels = 4
    config_nfglevels = 38
    config_nfgsoillevels = 4
/

&data_sources
    config_met_prefix = 'CFSR'
    config_use_spechumd = false
/

&vertical_grid
    config_ztop = 30000.0
    config_nsmterrain = 1
    config_smooth_surfaces = true
    config_dzmin = 0.3
    config_nsm = 30
    config_tc_vertical_grid = true
    config_blend_bdy_terrain = false
/

&interpolation_control
    config_extrap_airtemp = 'lapse-rate'
/

&preproc_stages
    config_static_interp = false
    config_native_gwd_static = false
    config_native_gwd_gsl_static = false
    config_vertical_grid = true
    config_met_interp = true
    config_input_sst = false
    config_frac_seaice = true
/

&decomposition
    config_block_decomp_file_prefix = '${MESH}.graph.info.part.'
/
EOF

# ---- Create init streams ----
cat > streams.init_atmosphere << EOF
<streams>
<immutable_stream name="input"
                  type="input"
                  filename_template="${MESH}.static.nc"
                  input_interval="initial_only" />

<immutable_stream name="output"
                  type="output"
                  filename_template="${MESH}.init.nc"
                  packages="initial_conds"
                  output_interval="initial_only" />

<immutable_stream name="surface"
                  type="output"
                  filename_template="sfc_update_not_needed"
                  filename_interval="none"
                  packages="sfc_update"
                  output_interval="86400" />

<immutable_stream name="lbc"
                  type="output"
                  filename_template="lbc_not_needed"
                  filename_interval="output_interval"
                  packages="lbcs"
                  output_interval="none" />

</streams>
EOF

# ---- Run init_atmosphere_model ----
echo "=== Creating initial conditions ==="
MPIRUN_OPTS="--oversubscribe -np ${NPROCS}"
# Containers typically run as root; OpenMPI requires an explicit flag for this
if [ "$(id -u)" -eq 0 ]; then
    MPIRUN_OPTS="${MPIRUN_OPTS} --allow-run-as-root"
fi
if ! mpirun ${MPIRUN_OPTS} ./init_atmosphere_model; then
    echo "ERROR: init_atmosphere_model failed" >&2
    tail -20 log.init_atmosphere.0000.out
    cat log.init_atmosphere.*.err 2>/dev/null
    exit 1
fi
echo ""

# Check for errors
if grep -q "^    Critical error messages = *[1-9]" log.init_atmosphere.0000.out 2>/dev/null; then
    echo "ERROR: init_atmosphere_model encountered critical errors" >&2
    cat log.init_atmosphere.0000.out
    exit 1
fi

if [ ! -f "${MESH}.init.nc" ]; then
    echo "ERROR: init_atmosphere_model did not produce ${MESH}.init.nc" >&2
    exit 1
fi
echo "  init_atmosphere_model succeeded"

# ---- Create atmosphere namelist ----
# 480-km mesh: dt ~ 1800s. The radiation is run in every time step.
cat > namelist.atmosphere << EOF
&nhyd_model
    config_time_integration_order = 2
    config_dt = 1800.0
    config_start_time = '${START_TIME}'
    config_run_duration = '1_00:00:00'
    config_split_dynamics_transport = true
    config_number_of_sub_steps = 2
    config_dynamics_split_steps = 3
    config_horiz_mixing = '2d_smagorinsky'
    config_visc4_2dsmag = 0.05
    config_len_disp = 480000.
    config_scalar_advection = true
    config_monotonic = true
    config_coef_3rd_order = 0.25
    config_smdiv = 0.1
/

&damping
    config_zd = 22000.0
    config_xnutr = 0.2
/

&limited_area
    config_apply_lbcs = false
/

&io
    config_pio_num_iotasks = 0
    config_pio_stride = 1
/

&decomposition
    config_block_decomp_file_prefix = '${MESH}.graph.info.part.'
/

&restart
    config_do_restart = false
/

&printout
    config_print_global_minmax_vel = true
    config_print_global_minmax_sca = false
/

&physics
    config_sst_update = false
    config_sstdiurn_update = false
    config_deepsoiltemp_update = false
    config_radtlw_interval = '00:30:00'
    config_radtsw_interval = '00:30:00'
    config_bucket_update = 'none'
    config_physics_suite = 'mesoscale_reference'
/

&quacs
    config_quacs_config_file = '${QUACS_CONFIG}'
    config_quacs_check_conformance = false
/
EOF

# ---- Create atmosphere streams ----
# The output has the chemical species and the dust (in scalars), the meteorology, and
# the land surface fields that the dry deposition and dust emission schemes use.
cat > streams.atmosphere << EOF
<streams>

<immutable_stream name="input"
                  type="input"
                  filename_template="${MESH}.init.nc"
                  input_interval="initial_only"/>

<immutable_stream name="restart"
                  type="input;output"
                  filename_template="restart.\$Y-\$M-\$D_\$h.\$m.\$s.nc"
                  input_interval="initial_only"
                  output_interval="none"/>

<stream name="output"
        type="output"
        filename_template="output.nc"
        filename_interval="none"
        output_interval="03:00:00">

    <var name="xtime"/>
    <var name="latCell"/>
    <var name="lonCell"/>
    <var name="zgrid"/>
    <var name="areaCell"/>
    <var name="rho"/>
    <var name="surface_pressure"/>
    <var name="pressure_base"/>
    <var name="pressure_p"/>
    <var name="theta"/>
    <var name="uReconstructZonal"/>
    <var name="uReconstructMeridional"/>
    <var_array name="scalars"/>
    <var name="exner"/>

    <!-- land cover and soil -->
    <var name="mminlu"/>
    <var name="isice_lu"/>
    <var name="iswater_lu"/>
    <var name="ivgtyp"/>
    <var name="isltyp"/>
    <var name="landmask"/>
    <var name="xland"/>
    <var name="xice"/>
    <var name="vegfra"/>
    <var name="lai"/>
    <var name="smois"/>
    <var name="sh2o"/>
    <var name="snowh"/>
    <var name="snowc"/>

    <!-- surface and near-surface meteorology -->
    <var name="skintemp"/>
    <var name="t2m"/>
    <var name="q2"/>
    <var name="u10"/>
    <var name="v10"/>
    <var name="ust"/>
    <var name="znt"/>
    <var name="hpbl"/>
    <var name="swdnb"/>
    <var name="coszr"/>
    <var name="rainncv"/>
    <var name="raincv"/>

</stream>

<!-- The MPAS physics looks up the interval of this stream. Nothing is written to it. -->
<stream name="diagnostics"
        type="output"
        filename_template="diag_not_needed.nc"
        filename_interval="none"
        output_interval="none">
</stream>

<stream name="surface"
        type="input"
        filename_template="${MESH}.sfc_update.nc"
        filename_interval="none"
        input_interval="none">
</stream>

<immutable_stream name="iau"
                  type="input"
                  filename_template="AmB.\$Y-\$M-\$D_\$h.\$m.\$s.nc"
                  filename_interval="none"
                  packages="iau"
                  input_interval="initial_only" />

<immutable_stream name="lbc_in"
                  type="input"
                  filename_template="lbc.\$Y-\$M-\$D_\$h.\$m.\$s.nc"
                  filename_interval="input_interval"
                  packages="limited_area"
                  input_interval="none" />

</streams>
EOF

# ---- Run atmosphere_model ----
echo "=== Running real-data simulation (1 day, 480-km mesh) ==="
if ! mpirun ${MPIRUN_OPTS} ./atmosphere_model; then
    echo "ERROR: atmosphere_model failed" >&2
    tail -20 log.atmosphere.0000.out
    cat log.atmosphere.*.err 2>/dev/null
    exit 1
fi
echo ""

# Check for errors
if grep -q "^    Critical error messages = *[1-9]" log.atmosphere.0000.out 2>/dev/null; then
    echo "ERROR: atmosphere_model encountered critical errors" >&2
    tail -20 log.atmosphere.0000.out
    exit 1
fi

if [ ! -f output.nc ]; then
    echo "ERROR: atmosphere_model did not produce output.nc" >&2
    exit 1
fi

echo "  atmosphere_model succeeded"
echo ""
echo "=== Real-data simulation PASSED ==="
echo "  Output: ${WORK_DIR}/output.nc"
ls -lh output.nc

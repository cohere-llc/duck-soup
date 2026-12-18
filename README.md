# duck-soup
Template repository for maintaining QUACS parameterization sets.

This repo models an approach to organizing and maintaining a set of QUACS parameterizations
and model configurations for running them.

## Approach

The parameterization set can be built into a Python package and published to pypi.

### Organization

```bash
├── duck_soup/src/duck_soup/
│   ├── common/
│   │   ├── variables.py
│   │   ├── constants.py
│   │   ├── chemistry.py
│   │   ├── solver.py
│   │   ├── aerosol.py
│   ├── configs/
│   │   ├── chempas-a/
│   │   │   ├── chapman/
│   │   │   │   ├── config.py
│   │   │   │   ├── mechanism.py
│   │   │   │   ├── plot_output.py
│   │   │   │   ├── run.sh
│   │   ├── another-model/
│   │   │   ├── chapman/
│   │   │   │   ├── ...
│   │   ├── ...
│   ├── mechanisms/
│   │   ├── chapman/
│   │   │   ├── mechanism.py
│   │   │   ├── species.py
│   │   ├── TS1/
│   │   │   ├── ...
│   │   ├── ...
│   ├── parameterizations/
│   │   ├── dry_deposition/
│   │   │   ├── wesely/
│   │   │   │   ├── wesely.py
│   │   │   │   ├── ...
│   │   ├── dust_emission/
│   │   │   ├── ginoux/
│   │   │   │   ├── ginoux.py
│   │   │   │   ├── ...
│   │   ├── photolysis/
│   │   │   ├── photo_bomb.py
│   │   ├── ...
```

At the top, `common/` includes definitions and functionality that is used by more
than one parameterization. `variables.py` includes state variables like temperature, pressure,
etc. Importantly, it _does not_ need to hold every variable needed for every parameterization.
Individual parameterizations can define variables, and even share them (like photolysis rate
constants). The `common/variables.py` variables are a convenience for easily locating
and avoiding duplication of the most commonly used variables.

`common/` also holds the code that connects QUACS to
[MUSICA](https://github.com/NCAR/musica). QUACS and MUSICA do not depend on each other:
a configuration builds a MICM solver with the `musica` package, with any mechanism,
solver type and solver parameters, and gives it to `chemistry.MicmChemistry`, which is
a QUACS parameterization that solves each column with it.

```python
solver = musica.MICM(mechanism=mechanism, solver_type=musica.SolverType.rosenbrock)
chemistry = MicmChemistry(solver, species=..., rate_parameters=..., temperature=..., ...)
```

- `chemistry.py`: `MicmChemistry`, and `host_species`, which makes a MICM species from
  a QUACS variable.
- `solver.py`: `MicmColumn`, which gives the functions that QUACS applies to a column
  access to the state of a MICM solver, and lets them solve it. `MicmChemistry` uses
  it. Use it directly for a solve that `MicmChemistry` does not cover.
- `aerosol.py`: `AerosolState`, the state of the aerosol of a mechanism, which
  parameterizations add particles to and read from.

These need views of the state of a solver and a solve function that the last release
of `musica` (0.19.0) does not have yet. Until a release has them, `pyproject.toml` and
the `Containerfile` build `musica` from a development branch, which needs a C++
compiler and CMake and takes about a minute.

The `mechanisms/` folder holds MUSICA configurations for specific chemical mechanisms. The
`species.py` defines all the properties related to a specific species. This allows
parameterizations to be agnostic to the actual species present in a mechanism. These
mechanism files are not specific to a host application. They can (and do) include species-
specific data that individual parameterizations use (like the Wesely deposition parameters),
but this does not mean they can _only_ be used with those parameterizations. Instead, they hold
the superset of all species-specific parameterization data, making them usable with every
parameterization.

The `parameterizations/` folder contains the parameterization algorithms. These algorithms
_must_ be written in a way that is agnostic of the host application and chemical species.
(And no, flags like `IS_MPAS` does not count as agnostic.)

The `configs/` folder is the only place where code is aware of every component of the system
(the host model, the mechanism, the species, and the parameterizations being used). Having
configurations defined in this way prevents the problem of having many options that can be
turned on or off and users inadvertently using incompatible sets of options.

Also included in config folders are profiling scripts for parameterizations used in that
configuration. You can run them to get timing and input/output ranges from the QUACS
profiler.

## Running Configurations

## Dependencies

To follow these instructions, you will need to have:
* [Docker Desktop](https://docs.docker.com/get-docker/desktop/) or [podman](https://podman.io/)
  installed and running
* [git](https://git-scm.com/install/)

NOTE: If you are using Docker on Linux, you may need to use `sudo docker` instead
of `docker` in the following. Probably better to use podman.

### Building CheMPAS-A and duck-soup images

#### Clone the CheMPAS-A repo and build the CheMPAS inage

1. We suggest cloning in the same folder this repo was cloned in so you end up with:
   ```bash
   ├── parent_folder
   │   ├── CheMPAS-A
   │   ├── duck-soup
   ```
   (But, these instructions will still work if you clone CheMPAS-A elsewhere.)

   Clone the `NCAR/CheMPAS-A` repository and checkout the `proto-quacs` branch:
   ```base
   git clone https://github.com/NCAR/CheMPAS-A.git -b proto-quacs
   cd CheMPAS-A
   ```

2. From the `CheMPAS-A/` folder, first build the dependencies (this will take a few minutes):

   ```bash
   docker build --target dev -t chempas-deps -f docker/Containerfile .
   ```

3. Next, build CheMPAS-A (this will also take a few minutes):
   ```bash
   docker build --target build -t chempas -f docker/Containerfile .
   cd ..
   ```
---

### Build and run the `duck-soup` image

1. The last image we'll need to build is the `duck-soup` image, from the folder
   where you cloned the `duck-soup` repo:
   ```bash
   cd duck-soup
   docker build -t duck-soup -f Containerfile .
   ```

   This step is needed simply to have an image that includes
   both the pre-built CheMPAS-A and the configuration and paramterization files
   for `duck-soup`, and to load some extra dependencies we'll use for
   visualizing the output.

2. Next, start up a container from the `duck-soup` image and prceed to the next step:
   ```bash
   mkdir -p output
   docker run -v "$(pwd)"/output:/output -it duck-soup bash
   ```

   The `-v` argument mounts a local folder in the `duck-soup` folder named
   `output` to a folder of the same name in the root of the container. You can use
   this to access images plotted from MPAS output locally.

---

### Running simulations

The build steps only need to be run once. The following sets of instructions do not
need to be run sequentially.

#### Download data

Do this step each time you restart the container. It does not need to be repeated
if you do multiple simulations without exiting the container.

1. **Download the 480-km mesh and test case** (into the `data/` directory):
   ```bash
   quacs/download_data.sh data
   ```
#### Running a configuration

To run a specific configuration in the container, you simply call its `run.sh`
script

1. **Run the CheMPAS-A Chapman configuration**:
   ```bash
   duck-soup/src/duck_soup/configs/chempas_a/chapman/run.sh [NPROCS]
   ```
   `NPROCS` is the number of MPI ranks (default: 1). For example, with 2 ranks:
   ```bash
   duck-soup/src/duck_soup/configs/chempas_a/chapman/run.sh 2
   ```
   The results, including the variables defined by the parameterizations, are
   in the MPAS output file:
   ```bash
   ncdump -h data/cfsr_480km/output.nc | grep -E "ozone|oxygen|mineral"
   ```

2. Plot the output and save it to the mounted folder:
   ```bash
   python3 duck-soup/src/duck_soup/configs/chempas_a/chapman/plot_output.py --outdir /output
   ```

   You should see something like:
   ```
   ozone at the start, everywhere:         0.100 mg kg-1
   ozone at the end, highest level:        0.413 to 3.885 mg kg-1
   ozone at the end, lowest level:         0.088 mg kg-1
   smallest and largest oxygen at the end: 0.2314 and 0.2314 kg kg-1
   dust in the atmosphere at the end:      15.11 Tg
   most dust in a column at the end:       4.10 g m-2
   ```

   You should also see three images in the output folder.

   The dust is emitted by the Ginoux scheme into an aerosol with five sections. MPAS
   has a tracer for the dust in each section, named `bin_<n>.mineral.dust`. Nothing
   removes the dust yet, so it builds up over the run.

# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Plots results from runs of the Chapman configuration

Usage: plot_output.py [OUTPUT_NC] [--outdir DIR]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to pngs
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

TIME_DIM = "Time"
CELL_DIM = "nCells"
LEVEL_DIM = "nVertLevels"
MG_PER_KG = 1.0e6


def read(ds, name, dims):
    """Return variable `name` at every output time, with its dimensions ordered as `dims`."""
    var = ds.variables[name]
    if sorted(var.dimensions) != sorted(dims):
        raise SystemExit(f"{name} has dimensions {var.dimensions}; expected {dims}")
    return np.transpose(var[:], [var.dimensions.index(d) for d in dims]).astype(float)


def plot_profiles(ozone, pressure, temperature, path):
    """Plot the horizontal mean of ozone at several output times, and of temperature."""
    mean_pressure = pressure[-1].mean(axis=0) / 100.0
    fig, (ax_ozone, ax_temperature) = plt.subplots(
        1, 2, sharey=True, figsize=(9, 5), constrained_layout=True
    )

    for time in np.linspace(0, ozone.shape[0] - 1, 5).astype(int):
        ax_ozone.plot(
            MG_PER_KG * ozone[time].mean(axis=0),
            mean_pressure,
            "o-",
            label=f"hour {time}",
        )
    ax_ozone.set_xlabel("horizontal-mean ozone [mg kg-1]")
    ax_ozone.set_ylabel("horizontal-mean pressure [hPa]")
    ax_ozone.set_yscale("log")
    ax_ozone.invert_yaxis()
    ax_ozone.legend()

    ax_temperature.plot(
        temperature[-1].mean(axis=0), mean_pressure, "o-", color="tab:red"
    )
    ax_temperature.set_xlabel("horizontal-mean air_temperature [K]")

    fig.suptitle("Vertically resolved horizontal means")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_maps(lon, lat, ozone, oxygen, path):
    """Plot maps of ozone and oxygen in the highest level, at the last output time."""
    panels = [
        (MG_PER_KG * ozone[-1, :, -1], "ozone in the highest level [mg kg-1]"),
        (MG_PER_KG * oxygen[-1, :, -1], "oxygen in the highest level [mg kg-1]"),
    ]

    fig, axes = plt.subplots(
        2, 1, sharex=True, figsize=(9, 7.5), constrained_layout=True
    )
    for ax, (values, title) in zip(axes, panels):
        points = ax.scatter(lon, lat, c=values, s=12, cmap="viridis")
        fig.colorbar(points, ax=ax)
        ax.set_title(title)
        ax.set_ylabel("latitude [°]")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
    axes[-1].set_xlabel("longitude [°]")

    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=Path("data/cfsr_480km/output.nc"),
        help="MPAS output file (default: %(default)s)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        help="where to write the plots (default: next to the output file)",
    )
    args = parser.parse_args()
    outdir = args.outdir or args.output.parent
    outdir.mkdir(parents=True, exist_ok=True)

    cells = (TIME_DIM, CELL_DIM, LEVEL_DIM)
    with Dataset(args.output) as ds:
        ds.set_auto_mask(False)
        ozone = read(ds, "ozone", cells)
        oxygen = read(ds, "oxygen", cells)
        pressure = read(ds, "pressure_base", cells) + read(ds, "pressure_p", cells)
        temperature = read(ds, "theta", cells) * read(ds, "exner", cells)
        lat = np.degrees(read(ds, "latCell", (CELL_DIM,)))
        lon = np.degrees(read(ds, "lonCell", (CELL_DIM,)))
    lon = np.where(lon > 180.0, lon - 360.0, lon)

    top = MG_PER_KG * ozone[-1, :, -1]
    print(
        f"ozone at the start, everywhere:         {MG_PER_KG * ozone[0].max():.3f} mg kg-1"
    )
    print(
        f"ozone at the end, highest level:        {top.min():.3f} to {top.max():.3f} mg kg-1"
    )
    print(
        f"ozone at the end, lowest level:         {MG_PER_KG * ozone[-1, :, 0].max():.3f} mg kg-1"
    )
    print(
        f"smallest and largest oxygen at the end: {oxygen[-1].min():.4f} and {oxygen[-1].max():.4f} kg kg-1"
    )

    plot_profiles(ozone, pressure, temperature, outdir / "ozone_profiles.png")
    plot_maps(lon, lat, ozone, oxygen, outdir / "ozone_maps.png")
    print(f"Wrote {outdir / 'ozone_profiles.png'} and {outdir / 'ozone_maps.png'}")


if __name__ == "__main__":
    main()

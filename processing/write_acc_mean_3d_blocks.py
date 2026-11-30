#!/usr/bin/env python3
"""Write 3D time-mean salt/rho blocks used for ACC section diagnostics."""

import argparse
import re
from pathlib import Path

import numpy as np
import xarray as xr


EXPERIMENTS = {
    "con": {
        "root": Path("<raw-output-dir>/01deg_jra55v13_ryf9091"),
        "first_output": 196,
    },
    "future": {
        "root": Path("<raw-output-dir>/01deg_jra55v13_ryf9091_qian_wthmp"),
        "first_output": None,
    },
}

LAT_SLICE = slice(-90, -40)


def output_number(path):
    match = re.fullmatch(r"output(\d+)", path.parents[1].name)
    if match is None:
        raise ValueError(f"Cannot extract output number from {path}")
    return int(match.group(1))


def source_files(experiment):
    config = EXPERIMENTS[experiment]
    files = sorted(config["root"].glob("output*/ocean/ocean.nc"), key=output_number)
    first_output = config["first_output"]
    if first_output is not None:
        files = [path for path in files if output_number(path) >= first_output]
    if not files:
        raise FileNotFoundError(f"No ocean.nc files found for {experiment}")
    return files


# Output836 is model year 2110 in both runs (the future branch point), so the
# first 30 future years and the parallel control years are outputs 836-955.
FIRST_30_YEARS = range(836, 836 + 30 * 4)


def selected_files(experiment, window):
    files = source_files(experiment)
    if window == "first30":
        selected = [path for path in files if output_number(path) in FIRST_30_YEARS]
        if len(selected) != len(FIRST_30_YEARS):
            raise FileNotFoundError(f"Expected {len(FIRST_30_YEARS)} files for {experiment}, found {len(selected)}")
        return selected
    raise ValueError(f"Unknown window {window}")


def preprocess(variable):
    def _preprocess(ds):
        return ds[[variable]].sel(yt_ocean=LAT_SLICE)

    return _preprocess


def write_mean(experiment, window, variable, output_file, output_name):
    files = selected_files(experiment, window)
    print(f"Experiment: {experiment}")
    print(f"Window: {window}")
    print(f"Variable: {variable}")
    print(f"Files: {len(files)} from {files[0]} to {files[-1]}")

    ds = xr.open_mfdataset(
        files,
        preprocess=preprocess(variable),
        combine="nested",
        concat_dim="time",
        chunks={"time": 3, "st_ocean": -1, "yt_ocean": 200, "xt_ocean": 400},
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="exact",
        combine_attrs="override",
        parallel=True,
    )
    duplicated = ds.indexes["time"].duplicated()
    if duplicated.any():
        ds = ds.isel(time=~duplicated)

    # Compute before writing: lazily reading source netCDF from dask threads
    # while HDF5 writes the output intermittently deadlocks.
    mean = ds[variable].mean("time", skipna=True).astype("float32").rename(output_name).load()
    mean.attrs.update(
        {
            "operation": "time mean",
            "experiment_role": experiment,
            "window": window,
            "source_variable": variable,
            "source_file_count": len(files),
            "first_source_file": str(files[0]),
            "last_source_file": str(files[-1]),
            "latitude_range": "-90 to -40 degrees north",
        }
    )
    out = xr.Dataset({output_name: mean})

    output = Path(output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    print(f"Writing {temporary}")
    encoding = {output_name: {"zlib": True, "complevel": 1, "shuffle": True, "dtype": "float32", "_FillValue": np.float32(np.nan)}}
    out.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    temporary.replace(output)
    print(f"DONE: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "product",
        choices=["salt_averaged_future", "salt_averaged_con", "density_averaged_future", "density_averaged_con"],
    )
    parser.add_argument("output_file")
    args = parser.parse_args()

    # Future and control are averaged over the same model years (2110-2139).
    configs = {
        "salt_averaged_future": ("future", "first30", "salt"),
        "salt_averaged_con": ("con", "first30", "salt"),
        "density_averaged_future": ("future", "first30", "pot_rho_2"),
        "density_averaged_con": ("con", "first30", "pot_rho_2"),
    }
    experiment, window, variable = configs[args.product]
    write_mean(experiment, window, variable, args.output_file, args.product)


if __name__ == "__main__":
    main()

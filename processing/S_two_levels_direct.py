#!/usr/bin/env python3
"""Compute salinity and selected depth near pot_rho_2 = 1036.56 from one ACCESS-OM2 ocean.nc."""

import argparse
import os
import re
from pathlib import Path

import dask
import numpy as np
import xarray as xr

EXPERIMENTS = {
    "con": {
        "name": "01deg_jra55v13_ryf9091",
        "root": Path("<raw-output-dir>/01deg_jra55v13_ryf9091"),
        "first_output": 196,
    },
    "future": {
        "name": "01deg_jra55v13_ryf9091_qian_wthmp",
        "root": Path("<raw-output-dir>/01deg_jra55v13_ryf9091_qian_wthmp"),
        "first_output": None,
    },
}

LAT_SLICE = slice(-90, -40)
DENSITY_VARIABLE = "pot_rho_2"
TARGET_DENSITY = 1036.56
DENSITY_PREFIX = "salt_on_pot_rho_2_1036p56"
DEPTH_NAME = f"selected_depth_on_{DENSITY_PREFIX}"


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


def take_last_axis(values, indices):
    return np.take_along_axis(values, np.expand_dims(indices, axis=-1), axis=-1)[..., 0]


def depth_from_level(indices, depth_values):
    return depth_values[indices]


def salinity_and_depth_at_nearest_density(rho, salt, target_density):
    drho = np.abs(rho - target_density)
    valid = np.isfinite(drho).any(dim="st_ocean")
    level = drho.fillna(np.inf).argmin(dim="st_ocean").astype(np.int16)

    salt_nearest = xr.apply_ufunc(
        take_last_axis,
        salt,
        level,
        input_core_dims=[["st_ocean"], []],
        output_core_dims=[[]],
        dask="parallelized",
        output_dtypes=[salt.dtype],
    )
    depth_values = rho["st_ocean"].values.astype("float32")
    selected_depth = xr.apply_ufunc(
        depth_from_level,
        level,
        kwargs={"depth_values": depth_values},
        dask="parallelized",
        output_dtypes=[np.float32],
    )
    return salt_nearest.where(valid), selected_depth.where(valid)


def bottom_salinity(salt):
    valid = salt.notnull()
    level = xr.DataArray(
        np.arange(salt.sizes["st_ocean"], dtype=np.int16),
        dims=("st_ocean",),
        coords={"st_ocean": salt["st_ocean"]},
    )
    bottom_level = level.where(valid).max(dim="st_ocean", skipna=True)
    deepest = salt.where(level == bottom_level).sum(dim="st_ocean", skipna=True)
    return deepest.where(valid.any(dim="st_ocean"))


def partial_sum_and_count(field, prefix):
    valid = field.notnull()
    field_sum = field.sum(dim="time", skipna=True).astype("float32")
    field_count = valid.sum(dim="time").astype("int16")
    field_sum.name = f"{prefix}_sum"
    field_count.name = f"{prefix}_count"
    return field_sum, field_count


def compute_partial(rho, salt, target_density):
    chunks = {"time": 3, "st_ocean": -1, "yt_ocean": 50, "xt_ocean": 100}
    rho = rho.chunk(chunks)
    salt = salt.chunk(chunks)

    print("  Building nearest-density salinity/depth graph...")
    salt_on_density, selected_depth = salinity_and_depth_at_nearest_density(rho, salt, target_density)

    print("  Building bottom salinity graph...")
    bottom_salt = bottom_salinity(salt)

    density_sum, density_count = partial_sum_and_count(salt_on_density, DENSITY_PREFIX)
    bottom_sum, bottom_count = partial_sum_and_count(bottom_salt, "bottom_salt")
    selected_depth_mean = selected_depth.mean(dim="time", skipna=True).astype("float32")
    selected_depth_mean.name = DEPTH_NAME

    density_sum.attrs = {
        "long_name": "partial time sum of salinity sampled at nearest model level to pot_rho_2 = 1036.56 kg m-3",
        "units": salt.attrs.get("units", "psu"),
        "density_variable": DENSITY_VARIABLE,
        "target_density": target_density,
        "target_density_units": "kg m-3",
        "reference_pressure": "2000 dbar",
    }
    density_count.attrs = {"long_name": "number of finite monthly samples in salinity sum"}
    selected_depth_mean.attrs = {
        "long_name": "mean model depth selected as nearest to pot_rho_2 = 1036.56 kg m-3",
        "units": rho["st_ocean"].attrs.get("units", "m"),
        "density_variable": DENSITY_VARIABLE,
        "target_density": target_density,
        "target_density_units": "kg m-3",
        "reference_pressure": "2000 dbar",
    }
    bottom_sum.attrs = {"long_name": "partial time sum of salinity at deepest wet model cell", "units": salt.attrs.get("units", "psu")}
    bottom_count.attrs = {"long_name": "number of finite monthly samples in bottom-salinity sum"}

    return xr.Dataset({
        density_sum.name: density_sum,
        density_count.name: density_count,
        selected_depth_mean.name: selected_depth_mean,
        bottom_sum.name: bottom_sum,
        bottom_count.name: bottom_count,
    })


def validate_output(path):
    with xr.open_dataset(path) as ds:
        expected = {f"{DENSITY_PREFIX}_sum", f"{DENSITY_PREFIX}_count", DEPTH_NAME, "bottom_salt_sum", "bottom_salt_count"}
        missing = expected.difference(ds.data_vars)
        if missing:
            raise ValueError(f"Output missing variables: {sorted(missing)}")
        if int(ds["bottom_salt_count"].sum().load()) <= 0:
            raise ValueError("Output contains no valid bottom-salinity samples")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("source_index", type=int)
    parser.add_argument("output_file")
    parser.add_argument("--target-density", type=float, default=TARGET_DENSITY)
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("PBS_NCPUS", "1")))
    args = parser.parse_args()

    files = source_files(args.experiment)
    if args.source_index < 0 or args.source_index >= len(files):
        raise IndexError(f"source_index must be in [0, {len(files) - 1}], got {args.source_index}")

    source = files[args.source_index]
    print(f"Experiment: {args.experiment} ({EXPERIMENTS[args.experiment]['name']})")
    print(f"Source {args.source_index + 1}/{len(files)}: {source}")

    ds = xr.open_dataset(source, chunks={"time": 3, "st_ocean": -1, "yt_ocean": 50, "xt_ocean": 100})
    rho = ds[DENSITY_VARIABLE].sel(yt_ocean=LAT_SLICE)
    salt = ds["salt"].sel(yt_ocean=LAT_SLICE)
    rho, salt = xr.align(rho, salt, join="exact")

    result = compute_partial(rho, salt, args.target_density)
    result.attrs = {
        "description": "Three-month sums/counts for salinity sampled at the nearest model level to pot_rho_2 = 1036.56 and bottom salinity",
        "density_variable": DENSITY_VARIABLE,
        "target_density": args.target_density,
        "experiment_role": args.experiment,
        "experiment_name": EXPERIMENTS[args.experiment]["name"],
        "source_file": str(source),
        "source_output_number": output_number(source),
        "source_index": args.source_index,
        "source_file_count": len(files),
        "latitude_range": "-90 to -40 degrees north",
    }

    compression = {"zlib": True, "complevel": 1, "shuffle": True}
    encoding = {}
    for name in result.data_vars:
        is_count = name.endswith("_count")
        encoding[name] = {**compression, "dtype": "int16" if is_count else "float32"}
        if not is_count:
            encoding[name]["_FillValue"] = np.float32(np.nan)

    output = Path(args.output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    print(f"Writing temporary output: {temporary}")
    with dask.config.set(scheduler="threads", num_workers=args.num_workers):
        result.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    validate_output(temporary)
    temporary.replace(output)
    print(f"DONE: {output}")


if __name__ == "__main__":
    main()

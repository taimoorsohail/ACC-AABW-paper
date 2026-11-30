#!/usr/bin/env python3
"""Compute global and sectoral AABW overturning streamfunction from one ACCESS-OM2 ocean.nc."""

import argparse
import json
import os
import re
from pathlib import Path

import dask
import numpy as np
import xarray as xr

EXPERIMENTS = {
    "control": {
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

REGION_BOUNDS = {
    "Global": None,
    "Weddell": (-66.0, 20.0),
    "Prydz": (20.0, 90.0),
    "Adelie": (90.0, 160.0),
    "Ross": (160.0, -66.0),
}
P0 = 1025.0
LAT_SLICE = slice(-70.0, -20.0)


def output_number(path):
    match = re.fullmatch(r"output(\d+)", path.parents[1].name)
    if match is None:
        raise ValueError(f"Cannot extract output number from {path}")
    return int(match.group(1))


def source_files(model):
    config = EXPERIMENTS[model]
    files = sorted(config["root"].glob("output*/ocean/ocean.nc"), key=output_number)
    first_output = config["first_output"]
    if first_output is not None:
        files = [path for path in files if output_number(path) >= first_output]
    if not files:
        raise FileNotFoundError(f"No ocean.nc files found for {model}")
    return files


def lon_coord(da):
    for name in ("grid_xt_ocean", "xt_ocean", "xu_ocean"):
        if name in da.coords:
            return name
    raise ValueError("Could not find longitude coordinate")


def lat_coord(da):
    for name in ("grid_yu_ocean", "yu_ocean", "yt_ocean"):
        if name in da.coords:
            return name
    raise ValueError("Could not find latitude coordinate")


def lon_mask(lon, bounds):
    if bounds is None:
        return xr.ones_like(lon, dtype=bool)
    lon180 = ((lon + 180.0) % 360.0) - 180.0
    west, east = bounds
    if west <= east:
        return (lon180 >= west) & (lon180 < east)
    return (lon180 >= west) | (lon180 < east)


def compute_streamfunction(dataset):
    if "ty_trans_rho" not in dataset:
        raise KeyError("ty_trans_rho missing from source file")

    transport = dataset["ty_trans_rho"].sel({lat_coord(dataset["ty_trans_rho"]): LAT_SLICE})
    xname = lon_coord(transport)
    yname = lat_coord(transport)

    outputs = []
    for region, bounds in REGION_BOUNDS.items():
        mask = lon_mask(transport[xname], bounds)
        sector = transport.where(mask).sum(dim=xname, skipna=True)
        psi = (sector.cumsum(dim="potrho") - sector.sum(dim="potrho")) / P0 / 1e6
        psi = psi.rename("overturning_streamfunction")
        outputs.append(psi.expand_dims(region=[region]))

    result = xr.concat(outputs, dim="region")
    result = result.transpose("region", "time", "potrho", yname)
    result.attrs = {
        "long_name": "Global and sectoral overturning streamfunction from ty_trans_rho",
        "units": "Sv",
        "density_threshold_note": "AABW diagnostics generally use potrho > 1036.6 kg m-3",
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=EXPERIMENTS)
    parser.add_argument("source_index", type=int)
    parser.add_argument("output_file")
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("PBS_NCPUS", "1")))
    args = parser.parse_args()

    files = source_files(args.model)
    if args.source_index < 0 or args.source_index >= len(files):
        raise IndexError(f"source_index must be in [0, {len(files) - 1}], got {args.source_index}")

    source = files[args.source_index]
    print(f"Source: {source}")
    ds = xr.open_dataset(source, chunks={"time": 3, "potrho": -1, "grid_yu_ocean": 50, "grid_xt_ocean": 300})
    streamfunction = compute_streamfunction(ds)
    out = xr.Dataset({"overturning_streamfunction": streamfunction})
    out.attrs = {
        "model_role": args.model,
        "experiment": EXPERIMENTS[args.model]["name"],
        "source_file": str(source),
        "source_output_number": output_number(source),
        "source_index": args.source_index,
        "region_longitude_bounds": json.dumps(REGION_BOUNDS),
        "longitude_convention": "-180 to 180; west inclusive, east exclusive",
    }

    output = Path(args.output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    encoding = {"overturning_streamfunction": {"dtype": "float32", "_FillValue": np.float32(np.nan)}}
    print(f"Writing {temporary}")
    # Compute before writing: lazily reading source netCDF from dask threads
    # while HDF5 writes the output intermittently deadlocks.
    with dask.config.set(scheduler="threads", num_workers=args.num_workers):
        out = out.load()
    out.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
    temporary.replace(output)
    print(f"DONE: {output}")


if __name__ == "__main__":
    main()

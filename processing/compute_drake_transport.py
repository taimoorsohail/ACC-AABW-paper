#!/usr/bin/env python3
"""Regenerate Drake Passage transport slices used by ACC/AABW variability notebook."""

from pathlib import Path

import argparse
import intake
import xarray as xr

cat = intake.cat.access_nri

EXPERIMENTS = {
    "control": "01deg_jra55v13_ryf9091",
    "future": "01deg_jra55v13_ryf9091_qian_wthmp",
}
OUTPUTS = {
    "control": "Drake_transport_lon66_lat71_54p9_control.nc",
    "future": "Drake_transport_lon66_lat71_54p9_future.nc",
}
LAT_SLICE = slice(-71.0, -54.9)
DRAKE_LON = -66.0


def compute_one(role, expt):
    print(f"Opening {role}: {expt}")
    ds = cat[expt].search(variable="tx_trans_int_z", frequency="1mon").to_dask(xarray_open_kwargs={"chunks": "auto"})
    da = ds["tx_trans_int_z"].sel(xu_ocean=DRAKE_LON, method="nearest").sel(yt_ocean=LAT_SLICE)
    out = da.to_dataset()
    out.attrs.update({
        "experiment_role": role,
        "experiment": expt,
        "drake_longitude_requested": DRAKE_LON,
        "latitude_slice": "-71.0 to -54.9",
        "description": "Drake Passage zonally integrated transport slice from tx_trans_int_z",
    })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=EXPERIMENTS)
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    role = args.role
    expt = EXPERIMENTS[role]
    output = Path(args.output_dir) / OUTPUTS[role]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    out = compute_one(role, expt)
    print(f"Writing {temporary}")
    out.to_netcdf(temporary, engine="netcdf4")
    temporary.replace(output)
    print(f"DONE: {output}")


if __name__ == "__main__":
    main()

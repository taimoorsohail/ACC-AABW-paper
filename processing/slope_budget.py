#!/usr/bin/env python3
"""Density-binned volume budget of the Antarctic shelf (< 1000 m) for one model year.

The shelf region is every T-cell shallower than 1000 m connected to Antarctica
(make_slope_mask.py). It is split into 1-degree longitude bins by the longitude
of each shelf cell. For each bin and density class, water leaves the bin either
across the 1000 m isobath ("cross") or through its east/west meridians on the
shelf. The along-shelf term is stored as the eastward transport through every
integer meridian over shelf-to-shelf faces ("zonal"), so the net outflow of any
longitude range [west, east) is

    sum(cross over its bins) + zonal[east] - zonal[west]

Bin edges for both terms are the same meridians, so the budget of every bin and
every combination of bins closes exactly (cf. the zonal convergence in the ASC
cross-slope heat transport workflow, without overlapping windows or seam gaps).
Transports are the online density-binned tx_trans_rho / ty_trans_rho.
"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

ROOTS = {
    "control": Path("<raw-output-dir>/01deg_jra55v13_ryf9091"),
    "future": Path("<raw-output-dir>/01deg_jra55v13_ryf9091_qian_wthmp"),
}
# Output836 is model year 2110 in both runs (the future branch point).
FIRST_OUTPUT = 836
MASK_FILE = Path("<intermediate-dir>/slope_mask_1000m.nc")
RHO0 = 1035.0
LON_EDGES = np.arange(-180, 181)  # bin L covers [L, L+1); meridian L is its west edge


def lon_bin(lon):
    return np.floor(((lon + 180.0) % 360.0) - 180.0).astype(int) + 180


def cross_faces(mask, xt, along_x):
    """Boundary faces of the shelf, their off-shelf sign and the bin of their shelf-side cell."""
    rows, cols = np.nonzero(mask)
    signs = mask[rows, cols].astype(float)
    ncols = mask.shape[1]
    # +1: the shelf cell is (row, col); -1: it is the east (x) or north (y) neighbour.
    if along_x:
        shelf_cols = np.where(signs > 0, cols, (cols + 1) % ncols)
    else:
        shelf_cols = cols
    return rows, cols, signs, lon_bin(xt[shelf_cols])


def zonal_faces(shelf, xu):
    """Shelf-to-shelf x-faces on integer meridians, and the meridian index of each."""
    east_neighbour = np.roll(shelf, -1, axis=1)
    on_meridian = np.isclose(xu, np.round(xu), atol=1e-6)
    both_shelf = shelf.astype(bool) & east_neighbour.astype(bool) & on_meridian[np.newaxis, :]
    rows, cols = np.nonzero(both_shelf)
    return rows, cols, lon_bin(np.round(xu[cols]))


def budget_for_file(path, faces_x, faces_y, zonal, nrows):
    ds = xr.open_dataset(path, decode_timedelta=False)
    tx = ds["tx_trans_rho"].isel(grid_yt_ocean=slice(0, nrows))
    ty = ds["ty_trans_rho"].isel(grid_yu_ocean=slice(0, nrows))
    ntime, nclass, nbins = ds.sizes["time"], ds.sizes["potrho"], len(LON_EDGES) - 1
    cross = np.zeros((ntime, nclass, nbins))
    along = np.zeros((ntime, nclass, nbins))
    for t in range(ntime):
        tx_values = np.nan_to_num(tx.isel(time=t).values)  # (potrho, y, x)
        ty_values = np.nan_to_num(ty.isel(time=t).values)
        for values, (rows, cols, signs, bins) in ((tx_values, faces_x), (ty_values, faces_y)):
            off_shelf = values[:, rows, cols] * signs
            for k in range(nclass):
                cross[t, k] += np.bincount(bins, weights=off_shelf[k], minlength=nbins)
        rows, cols, meridians = zonal
        eastward = tx_values[:, rows, cols]
        for k in range(nclass):
            along[t, k] = np.bincount(meridians, weights=eastward[k], minlength=nbins)
    times, potrho = ds["time"].values, ds["potrho"].values
    ds.close()
    return cross / RHO0 / 1e6, along / RHO0 / 1e6, times, potrho  # kg/s -> Sv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=ROOTS)
    parser.add_argument("year_index", type=int)
    parser.add_argument("output_file", type=Path)
    args = parser.parse_args()

    mask = xr.open_dataset(MASK_FILE)
    nrows = mask.sizes["yt_ocean"]
    xt, xu = mask["xt_ocean"].values, mask["xu_ocean"].values
    shelf = mask["shelf"].values
    faces_x = cross_faces(mask["mask_x"].values, xt, along_x=True)
    faces_y = cross_faces(mask["mask_y"].values, xt, along_x=False)
    zonal = zonal_faces(shelf, xu)
    if len(np.unique(zonal[2])) != len(LON_EDGES) - 1:
        raise ValueError("Not every integer meridian has shelf-to-shelf faces")

    first = FIRST_OUTPUT + 4 * args.year_index
    files = [ROOTS[args.role] / f"output{n}" / "ocean" / "ocean.nc" for n in range(first, first + 4)]
    results = [budget_for_file(path, faces_x, faces_y, zonal, nrows) for path in files]

    out = xr.Dataset(
        {
            "cross": (("time", "potrho", "lon_bin"), np.concatenate([r[0] for r in results])),
            "zonal": (("time", "potrho", "lon_edge"), np.concatenate([r[1] for r in results])),
        },
        coords={
            "time": np.concatenate([r[2] for r in results]),
            "potrho": results[0][3],
            "lon_bin": LON_EDGES[:-1] + 0.5,
            "lon_edge": LON_EDGES[:-1].astype(float),
        },
        attrs={
            "description": "Volume budget of the Antarctic shelf shallower than 1000 m, per density class and 1-degree bin",
            "budget": "net outflow of longitude range [W, E) = sum(cross over its bins) + zonal[E] - zonal[W]",
            "role": args.role,
            "year_index": args.year_index,
            "source_files": ", ".join(str(f) for f in files),
        },
    )
    out["cross"].attrs.update({"units": "Sv", "long_name": "Transport across the 1000 m isobath, positive off the shelf, by shelf-side cell longitude"})
    out["zonal"].attrs.update({"units": "Sv", "long_name": "Eastward along-shelf transport through the meridian at lon_edge, shelf-to-shelf faces only"})

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output_file.with_suffix(".tmp.nc")
    out.to_netcdf(tmp)
    tmp.replace(args.output_file)
    print(f"Wrote {args.output_file}")


if __name__ == "__main__":
    main()

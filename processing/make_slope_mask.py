#!/usr/bin/env python3
"""Build face masks for transport across the Antarctic 1000 m isobath.

The Antarctic shelf region is every T-cell shallower than the isobath (or land)
that is connected to the Antarctic continent. Transport out of that region is
counted on the faces between a shelf cell and an off-shelf cell, so the contour
is closed by construction (no contour tracing).

Signs: +1 on a face means positive model transport (eastward for tx, northward
for ty) leaves the shelf region, -1 means it enters it.
"""

from pathlib import Path

import numpy as np
import xarray as xr
from scipy import ndimage

GRID_FILE = Path(
    "<raw-output-dir>/01deg_jra55v13_ryf9091/"
    "output836/ocean/ocean_grid.nc"
)
OUTPUT = Path("<intermediate-dir>/slope_mask_1000m.nc")
ISOBATH = 1000.0
LAT_MAX = -50.0


def antarctic_shelf(ht):
    shallow = (ht.fillna(0.0) < ISOBATH).values
    labels, _ = ndimage.label(shallow)

    # Join regions that continue across the zonally periodic seam.
    parent = np.arange(labels.max() + 1)

    def root(label):
        while parent[label] != label:
            label = parent[label]
        return label

    for west, east in zip(labels[:, -1], labels[:, 0]):
        if west and east:
            parent[root(west)] = root(east)

    roots = np.vectorize(root)(labels)
    antarctic = roots == root(labels[0, 0])  # southernmost row is Antarctica
    if antarctic[-1].any():
        raise ValueError("Antarctic shelf region reaches the northern edge; raise LAT_MAX")
    return antarctic


def main():
    grid = xr.open_dataset(GRID_FILE)
    ht = grid["ht"].sel(yt_ocean=slice(None, LAT_MAX))
    shelf = antarctic_shelf(ht)

    # tx on the east face of T-cell (j, i): between T(j, i) and T(j, i+1).
    east_neighbour = np.roll(shelf, -1, axis=1)
    mask_x = shelf.astype(int) - east_neighbour.astype(int)

    # ty on the north face of T-cell (j, i): between T(j, i) and T(j+1, i).
    north_neighbour = np.zeros_like(shelf)
    north_neighbour[:-1] = shelf[1:]
    mask_y = shelf.astype(int) - north_neighbour.astype(int)

    yt = ht["yt_ocean"].values
    # North face of T row j is U row j, so take the same number of rows.
    yu = grid["yu_ocean"].values[: len(yt)]
    xt = ht["xt_ocean"].values
    xu = grid["xu_ocean"].values

    out = xr.Dataset(
        {
            "shelf": (("yt_ocean", "xt_ocean"), shelf.astype(np.int8)),
            "mask_x": (("yt_ocean", "xu_ocean"), mask_x.astype(np.int8)),
            "mask_y": (("yu_ocean", "xt_ocean"), mask_y.astype(np.int8)),
        },
        coords={"yt_ocean": yt, "yu_ocean": yu, "xt_ocean": xt, "xu_ocean": xu},
        attrs={
            "description": f"Faces bounding the Antarctic shelf shallower than {ISOBATH:.0f} m",
            "sign_convention": "+1: positive model transport leaves the shelf; -1: enters it",
            "source_grid": str(GRID_FILE),
        },
    )
    out.to_netcdf(OUTPUT)
    print(f"Wrote {OUTPUT}: {int(np.abs(mask_x).sum())} x-faces, {int(np.abs(mask_y).sum())} y-faces")


if __name__ == "__main__":
    main()

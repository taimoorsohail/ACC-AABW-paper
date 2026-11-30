#!/usr/bin/env python3
"""Bottom potential temperature, time mean over model years 2140-2159, for one run.

Same years as the bottom-salinity map in Fig. 4 (future partial indices 120-199,
i.e. outputs 956-1035; the control's parallel years are the same output numbers,
since output836 is model year 2110 in both runs). The 3D pot_temp is averaged
in time first; the bottom value is then the deepest wet cell of each column
(the bottom cell index does not change in time).
"""
import sys
from pathlib import Path

import xarray as xr
from dask.distributed import Client

ROOTS = {
    "control": Path("<raw-output-dir>/01deg_jra55v13_ryf9091"),
    "future": Path("<raw-output-dir>/01deg_jra55v13_ryf9091_qian_wthmp"),
}
OUTPUTS = range(956, 1036)  # model years 2140-2159 (calendar 2030-2049)

if __name__ == "__main__":
    role, output_file = sys.argv[1], sys.argv[2]
    client = Client(n_workers=6, threads_per_worker=2, memory_limit="30GB", local_directory="/tmp")
    files = [ROOTS[role] / f"output{n}" / "ocean" / "ocean.nc" for n in OUTPUTS]
    ds = xr.open_mfdataset(
        files,
        preprocess=lambda d: d[["pot_temp"]].sel(yt_ocean=slice(-90, -50)),
        combine="nested", concat_dim="time",
        chunks={"time": 3, "st_ocean": -1, "yt_ocean": 200, "xt_ocean": 400},
        data_vars="minimal", coords="minimal", compat="override", join="exact",
        combine_attrs="override", parallel=True,
    )
    ds = ds.isel(time=~ds.indexes["time"].duplicated())
    print(role, ds.sizes["time"], "months:", ds.time.values[0], "to", ds.time.values[-1], flush=True)
    mean_3d = ds.pot_temp.mean("time").load()
    # Deepest wet cell: fill each column downwards and keep the last level
    bottom = mean_3d.ffill("st_ocean").isel(st_ocean=-1).where(mean_3d.notnull().any("st_ocean"))
    if float(bottom.max()) > 100:  # pot_temp is stored in K
        bottom = bottom - 273.15
    bottom = bottom.rename("bottom_pot_temp").astype("float32")
    bottom.attrs.update(units="degC", long_name="Bottom potential temperature, mean of model years 2140-2159",
                        first_source_file=str(files[0]), last_source_file=str(files[-1]))
    bottom.to_netcdf(output_file)
    print("done", flush=True)

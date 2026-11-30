"""Reduce the intermediate diagnostics to the small files archived on Zenodo.

The scripts in this folder turn the raw ACCESS-OM2-01 output
into intermediate diagnostics: one file per model output or per year. This script
reduces those to the files in data/ that figures.ipynb reads. Each step does only
what the notebook would otherwise do itself (concatenating, subsetting, or
averaging), so the figures are unchanged.

Run:  python make_open_data.py <intermediate dir> <output data dir> <ocean_grid.nc>
"""

import glob
import sys
from pathlib import Path

import numpy as np
import xarray as xr

source = Path(sys.argv[1])  # e.g. <intermediate-dir>
output = Path(sys.argv[2])  # e.g. ../data
output.mkdir(parents=True, exist_ok=True)

# Model year 2110 (output836) is where the meltwater ("future") run branches from
# the control run. The paper compares the two over the same model years 2110-2159,
# shown as calendar years 2000-2049.
overlap = slice("2110", "2159")
roles = {"control": "control", "future": "future"}


def drop_file_provenance(attrs):
    """Drop attributes that record where the source files were stored (system paths)."""
    return {key: value for key, value in attrs.items()
            if "source_file" not in key and "source_output" not in key
            and key not in ("source_index", "filename")}


def write(ds, name):
    """Write with zlib compression and report the file size."""
    ds = ds.copy()
    ds.attrs = drop_file_provenance(ds.attrs)
    for v in ds.variables:
        ds[v].attrs = drop_file_provenance(ds[v].attrs)
    encoding = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    path = output / name
    ds.to_netcdf(path, encoding=encoding)
    print(f"{name:45s} {path.stat().st_size / 1e6:8.1f} MB", flush=True)


# 1. Drake Passage transport (compute_drake_transport.py): depth-integrated zonal
#    transport through the section at 66W, 71-54.9S, monthly. Copied as is.
for role in roles:
    ds = xr.open_dataset(source / f"drake_lon66_lat71_54p9/Drake_transport_lon66_lat71_54p9_{role}.nc")
    write(ds, f"drake_transport_{role}.nc")

# 2. Surface water-mass transformation in sigma_2 space per region
#    (SWMT_calculation.py), one file per year, joined along year.
swmt_dirs = {
    "future": "swmt_by_region_Fmw_sigma2_5region_yearly/swmt_by_region_Fmw_*",
    "control": "swmt_by_region_control_sigma2_5region_overlap_yearly/swmt_by_region_control_*.nc",
}
for role, pattern in swmt_dirs.items():
    files = sorted(glob.glob(str(source / pattern)))
    ds = xr.concat([xr.open_dataset(f) for f in files], dim="year")
    write(ds, f"swmt_sigma2_by_region_{role}.nc")

# 3. Overturning streamfunction in potential density (sigma_2) space per region
#    (AABW_streamfunction_by_region.py). AABW strength is read between 50S and 40S,
#    so only those latitudes are kept, and for the control only the overlap years.
for role in roles:
    ds = xr.open_mfdataset(
        str(source / f"AABW_streamfunction_by_region_weddell66_partials/AABW_streamfunction_by_region_{role}_*"),
        combine="nested", concat_dim="time",
    )
    ds = ds.sel(grid_yu_ocean=slice(-50, -40))
    if role == "control":
        ds = ds.sel(time=overlap)
    write(ds.load(), f"overturning_streamfunction_50S_40S_{role}.nc")

# 4. Bottom salinity (S_two_levels_direct.py writes sums and counts per 3-month
#    output). Averaged over model years 2140-2159 (2030-2049) in both runs.
#    Control index 640 is output836, the branch point, so future index i is
#    parallel to control index 640 + i.
control_branch_index = 640
future_window = slice(30 * 4, 50 * 4)
windows = {
    "future": ("*_future_*.nc", future_window),
    "control": ("*con_*.nc", slice(control_branch_index + future_window.start,
                                   control_branch_index + future_window.stop)),
}
for role, (pattern, window) in windows.items():
    ds = xr.open_mfdataset(
        str(source / "salinity_on_pot_rho_2_1036p56_partials" / pattern),
        combine="nested", concat_dim="time",
    )
    bottom_salt = (ds.bottom_salt_sum / ds.bottom_salt_count).isel(time=window).mean("time")
    bottom_salt = bottom_salt.rename("bottom_salt").assign_attrs(
        long_name="Bottom practical salinity, mean over model years 2140-2159", units="psu")
    write(bottom_salt.load().to_dataset(), f"bottom_salinity_2140_2159_{role}.nc")

# 5. Time-mean 3D salinity and density over model years 2110-2139 (2000-2029)
#    (write_acc_mean_3d_blocks.py). Only the three fields Fig. 2 uses.
for name in ("salt_averaged_con", "salt_averaged_future", "density_averaged_future"):
    write(xr.open_dataset(source / f"acc_mean_3d_blocks/{name}.nc"), f"{name}_2110_2139.nc")

# 6. Density-binned volume budget of the Antarctic shelf shallower than 1000 m
#    (slope_budget.py), monthly per year; reduced to the annual means the
#    notebook uses.
for role in roles:
    ds = xr.open_mfdataset(str(source / f"slope_budget_{role}_yearly/slope_budget_year_*.nc"))
    write(ds.groupby("time.year").mean("time").load(), f"shelf_budget_annual_{role}.nc")

# 7. Bottom potential temperature, mean over model years 2140-2159
#    (bottom_pot_temp_mean.py). Copied as is.
for role in roles:
    write(xr.open_dataset(source / f"bottom_pot_temp_2140_2159_{role}.nc"), f"bottom_pot_temp_2140_2159_{role}.nc")

# 8. Model bathymetry (depth of the ocean floor, m) south of 40S from the
#    ACCESS-OM2-01 grid file.
grid = xr.open_dataset(
    sys.argv[3]  # the ACCESS-OM2-01 ocean_grid.nc file
)
write(grid[["ht"]].sel(yt_ocean=slice(-90, -40)).load(), "bathymetry.nc")

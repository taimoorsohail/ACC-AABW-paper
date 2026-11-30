import cartopy.crs as ccrs
import cf_xarray as cfxr
import cmocean as cm
import dask.distributed
import gsw
import matplotlib.pyplot as plt
from matplotlib import gridspec
import matplotlib.colors as mcolors
import numpy as np
import xarray as xr
import pdb
import os
import pathlib
import sys
import re

import intake
cat = intake.cat.access_nri

import warnings # ignore these warnings
warnings.filterwarnings("ignore", category = FutureWarning)
warnings.filterwarnings("ignore", category = UserWarning)
warnings.filterwarnings("ignore", category = RuntimeWarning)

def get_variables(expt, freq, lon_slice, lat_slice, model = 'mom5'):

    # The models require different diagnostics to calculate the heat and salt fluxes.
    # mom6 outputs a net flux, whilst with mom5 we need to work with the separate components.
    model_vars = {
                    "mom5": {
                        "temperature":           ["temp"],
                        "salinity":              ["salt"],
                        "water_flux_into_ocean": ["pme_river"],
                        "salt_flux":             ["sfc_salt_flux_ice", "sfc_salt_flux_restore"],
                        "heat_flux":             ["sfc_hflux_coupler", "sfc_hflux_from_runoff",
                                                  "frazil_3d_int_z", "sfc_hflux_pme"],
                        "area":                  ["area_t"],
                        "maximum_depth":         ["ht"],
                    },
                    "mom6": {
                        "temperature":           ["thetao"],
                        "salinity":              ["so"],
                        "water_flux_into_ocean": ["wfo"],
                        "salt_flux":             ["salt_flux"],
                        "heat_flux":             ["hfds"],
                        "area":                  ["areacello"],
                        "maximum_depth":         ["deptho"],
                    }
                }
    # Load variables in a dictionary
    ds = {}
    keys = list(model_vars[model].keys())
    for k in keys:
        print(k)
        ds[k] = {}
        for var in model_vars[model][k]:
            print(var)
            if k in ["area", "maximum_depth"]:
                # Fixed fields can have many fx assets; pick one file directly to avoid
                # intake_esm combine errors on ambiguous keys (e.g. point dimensions).
                catalog = cat[expt].search(variable=var)
                assets = catalog.df.sort_values("path")
                if len(assets) == 0:
                    raise Exception(f"No assets found for fixed field var={var}, expt={expt}")

                static_path = assets.iloc[0]["path"]
                with xr.open_dataset(static_path, decode_timedelta=False) as static_ds:
                    ds[k][var] = static_ds[var].load()

                if "time" in ds[k][var].dims:
                    ds[k][var] = ds[k][var].isel(time=0, drop=True)

                ds[k][var] = ds[k][var].cf.sel(X = lon_slice, Y = lat_slice)
            else:
                try:
                    ds[k][var] = cat[expt].search(variable=var, frequency=freq).to_dask(
                        xarray_open_kwargs={
                            "chunks": "auto"})[var]
                    ds[k][var] = ds[k][var].cf.sel(
                        X = lon_slice, Y = lat_slice)

                    # Correct temperatures (if in K convert to C)
                    if k == 'temperature':
                        # Peek at the first non-NaN point to check units
                        sample = ds[k][var].isel(time=0).mean().compute()

                        if sample > 100:
                            ds[k][var] = ds[k][var] - 273.15

                    # If 3D field, grab the surface
                    if ds[k][var].cf.axes.get('Z'):
                        surface_z = ds[k][var].cf['Z'][0].values
                        ds[k][var] = ds[k][var].cf.sel(Z = 0, method = 'nearest')
                except Exception as e:
                    raise Exception(f"Data loading error: var={var}, freq={freq}, expt={expt}: {str(e)}")

    # Get temperature and salinity to calculate few other things we'll need later on
    SP = ds['salinity'][model_vars[model]['salinity'][0]]
    CT = ds['temperature'][model_vars[model]['temperature'][0]]

    # Calculate pressure
    pressure = gsw.p_from_z(-surface_z, SP.cf['Y']).rename('pressure')

    # Calculate absolute salinity
    SA = gsw.SA_from_SP(SP, pressure, SP.cf['X'], SP.cf['Y']).rename('SA')

    # Ensure we have conservative temperature; Convert MOM6's potential temperature to conservative
    if model == 'mom6':
        CT = gsw.CT_from_pt(SA, CT)
        ds['temperature'][model_vars[model]['temperature'][0]].data = CT.values

    # Calculate potential density referenced to 2000 dbar. Store absolute
    # density so the coordinate matches the AABW streamfunction potrho axis.
    pot_rho_2 = 1000.0 + gsw.sigma2(SA, CT)

    # Save everything to our dictionary
    ds['pressure'] = pressure
    ds['SA'] = SA
    ds['pot_rho_2'] = pot_rho_2

    # Calculate days per month accounting for leap years
    months_standard_noleap = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    months_standard_leap = np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    if ('ryf' in expt) or ('panan' in expt):
        nyears = len(np.unique(CT['time.year']))
        days_per_month = np.tile(months_standard_noleap, nyears)
    elif 'iaf' in expt:
        nyears = len(np.unique(CT['time.year']))
        if CT['time.year'][0] % 4 == 0:
            days_per_month = months_standard_leap
        else:
            days_per_month = months_standard_noleap
        for yr in CT['time.year'][::12][1:]:
            if yr % 4 == 0:
                days_per_month = np.concatenate([days_per_month, months_standard_leap])
            else:
                days_per_month = np.concatenate([days_per_month, months_standard_noleap])

    days_per_month = xr.DataArray(days_per_month, dims=['time'], coords={'time': CT['time']}, name='days_per_month')
    ds['days_per_month'] = days_per_month
    return ds


def output_number(path):
    match = re.fullmatch(r"output(\d+)", pathlib.Path(path).name)
    if match is None:
        raise ValueError(f"Cannot extract output number from {path}")
    return int(match.group(1))


def output_dirs(expt):
    roots = {
        '01deg_jra55v140_iaf_cycle4': pathlib.Path('<raw-output-dir>/01deg_jra55v140_iaf_cycle4'),
        '01deg_jra55v13_ryf9091_qian_wthmp': pathlib.Path('<raw-output-dir>/01deg_jra55v13_ryf9091_qian_wthmp'),
        '01deg_jra55v13_ryf9091_qian_wthp': pathlib.Path('<raw-output-dir>/01deg_jra55v13_ryf9091_qian_wthp'),
        '01deg_jra55v13_ryf9091': pathlib.Path('<raw-output-dir>/01deg_jra55v13_ryf9091'),
    }
    dirs = sorted(roots[expt].glob('output*'), key=output_number)
    if not dirs:
        raise FileNotFoundError(f"No output directories found for {expt}")
    return dirs


def open_output_series(output_dirs, filename, variables, lon_slice, lat_slice):
    paths = [path / 'ocean' / filename for path in output_dirs]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing source files: {missing}")

    dataset = xr.open_mfdataset(
        paths,
        combine='by_coords',
        decode_timedelta=False,
        chunks={'time': 1, 'yt_ocean': 300, 'xt_ocean': 300},
    )
    dataset = dataset[variables].cf.sel(X=lon_slice, Y=lat_slice)
    return dataset


def get_variables_from_output_dirs(output_dirs, lon_slice, lat_slice, model='mom5'):
    if model != 'mom5':
        raise NotImplementedError("Direct output-directory SWMT splitting is currently implemented for MOM5 output")

    ocean = open_output_series(output_dirs, 'ocean.nc', ['temp', 'salt'], lon_slice, lat_slice)
    ocean_month = open_output_series(
        output_dirs,
        'ocean_month.nc',
        ['pme_river', 'sfc_salt_flux_ice', 'sfc_salt_flux_restore'],
        lon_slice,
        lat_slice,
    )
    # The control run writes the surface heat-flux terms to ocean_month.nc
    # rather than a separate ocean_sfc_heat_fluxes.nc file.
    heat_file = 'ocean_sfc_heat_fluxes.nc'
    if not (output_dirs[0] / 'ocean' / heat_file).exists():
        heat_file = 'ocean_month.nc'
    heat = open_output_series(
        output_dirs,
        heat_file,
        ['sfc_hflux_coupler', 'sfc_hflux_from_runoff', 'frazil_3d_int_z', 'sfc_hflux_pme'],
        lon_slice,
        lat_slice,
    )

    grid_path = output_dirs[0] / 'ocean' / 'ocean_grid.nc'
    grid = xr.open_dataset(grid_path, decode_timedelta=False)[['area_t', 'ht']].cf.sel(X=lon_slice, Y=lat_slice)

    temp = ocean['temp']
    salt = ocean['salt']
    surface_z = temp.cf['Z'][0].values
    temp = temp.cf.sel(Z=0, method='nearest')
    salt = salt.cf.sel(Z=0, method='nearest')

    sample = temp.isel(time=0).mean().compute()
    if sample > 100:
        temp = temp - 273.15

    pressure = gsw.p_from_z(-surface_z, salt.cf['Y']).rename('pressure')
    SA = gsw.SA_from_SP(salt, pressure, salt.cf['X'], salt.cf['Y']).rename('SA')
    pot_rho_2 = 1000.0 + gsw.sigma2(SA, temp)

    years = temp['time.year']
    months_standard_noleap = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    days_per_month = np.tile(months_standard_noleap, int(np.ceil(temp.sizes['time'] / 12)))[:temp.sizes['time']]
    days_per_month = xr.DataArray(days_per_month, dims=['time'], coords={'time': temp['time']}, name='days_per_month')
    unique_years = np.unique(years.values)
    if len(unique_years) != 1:
        raise ValueError(f"Split SWMT tasks should contain one model year, got years={unique_years}")

    return {
        'temperature': {'temp': temp},
        'salinity': {'salt': salt},
        'water_flux_into_ocean': {'pme_river': ocean_month['pme_river']},
        'salt_flux': {
            'sfc_salt_flux_ice': ocean_month['sfc_salt_flux_ice'],
            'sfc_salt_flux_restore': ocean_month['sfc_salt_flux_restore'],
        },
        'heat_flux': {
            'sfc_hflux_coupler': heat['sfc_hflux_coupler'],
            'sfc_hflux_from_runoff': heat['sfc_hflux_from_runoff'],
            'frazil_3d_int_z': heat['frazil_3d_int_z'],
            'sfc_hflux_pme': heat['sfc_hflux_pme'],
        },
        'area': {'area_t': grid['area_t']},
        'maximum_depth': {'ht': grid['ht']},
        'pressure': pressure,
        'SA': SA,
        'pot_rho_2': pot_rho_2,
        'days_per_month': days_per_month,
    }


def compute_salt_transformation(ds):

    # First retrieve temperature and water_flux as an xarray instead of a dictionary
    CT = xr.Dataset(ds['temperature']).to_array().squeeze().drop_vars('variable')

    # Multiply the water flux by absolute salinity to get it in the correct units
    water_flux_into_ocean = xr.Dataset(ds['water_flux_into_ocean']).to_array().squeeze().drop_vars('variable')
    water_flux_into_ocean = ds['SA'] * water_flux_into_ocean

    # Caculate the haline contraction coefficient
    haline_contraction = gsw.beta(ds['SA'], CT, ds['pressure']).rename('beta')

    # Calculate the net salt flux and multiply by 1000 to convert units
    net_salt_flux = xr.Dataset(ds['salt_flux']).to_array().sum(dim='variable') * 1000

    # Note that we also multiply pme_river by absolute salinity to have the correct units
    salt_transformation = haline_contraction * (water_flux_into_ocean - net_salt_flux) * ds['days_per_month']

    return salt_transformation


def compute_heat_transformation(ds):

    # First retrieve temperature as an xarray instead of a dictionary
    CT = xr.Dataset(ds['temperature']).to_array().squeeze().drop_vars('variable')

    # Calculate the thermal expansion coefficient
    thermal_expansion = gsw.alpha(ds['SA'], CT, ds['pressure']).rename('alpha')

    # Calculate the net surface heating
    net_surface_heating = xr.Dataset(ds['heat_flux']).to_array().sum(dim='variable')

    # Calculate the heat transformation
    heat_transformation = thermal_expansion * net_surface_heating * ds['days_per_month']

    return heat_transformation


def build_sector_masks(var, shelf_mask):
    """
    Build shelf masks for five ACC/AABW sectors with output order:
    [Weddell, Adelie, Prydz, Ross, AmundsenBellingshausen].

    Longitudes are converted to [-180, 180) before sector assignment.
    Sector bounds:
      Weddell:                [-66, 20)
      Prydz:                  [20, 90)
      Adelie:                 [90, 160)
      AmundsenBellingshausen: [-150, -66)
      Ross:                   remainder, i.e. [160, -150) (ensures partition sums to total shelf mask)
    """

    lon = var.cf['X']
    lon_180 = ((lon + 180) % 360) - 180

    weddell = (lon_180 >= -66) & (lon_180 < 20)
    prydz = (lon_180 >= 20) & (lon_180 < 90)
    adelie = (lon_180 >= 90) & (lon_180 < 160)
    amundsen_bellingshausen = (lon_180 >= -150) & (lon_180 < -66)
    ross = ~(weddell | prydz | adelie | amundsen_bellingshausen)

    shelf = xr.where(shelf_mask == 1, 1.0, 0.0)

    masks = {
        'Weddell': xr.where(weddell, 1.0, 0.0) * shelf,
        'Adelie': xr.where(adelie, 1.0, 0.0) * shelf,
        'Prydz': xr.where(prydz, 1.0, 0.0) * shelf,
        'Ross': xr.where(ross, 1.0, 0.0) * shelf,
        'AmundsenBellingshausen': xr.where(amundsen_bellingshausen, 1.0, 0.0) * shelf,
    }

    region_order = ['Weddell', 'Adelie', 'Prydz', 'Ross', 'AmundsenBellingshausen']
    region_masks = xr.concat([masks[r].expand_dims({'region': [r]}) for r in region_order], dim='region')
    region_masks.name = 'region_mask'

    return region_masks


def isopycnal_bins(ds, shelf_mask, salt_transformation, heat_transformation):

    isopycnal_bins = np.arange(1036.0, 1038.5, 0.02)  # pot_rho_2, matching AABW streamfunction density convention
    bin_bottoms = isopycnal_bins[:-1]
    isopycnal_bin_mid = (isopycnal_bins[1:] + bin_bottoms) / 2
    isopycnal_bin_diff = np.diff(isopycnal_bins)

    pot_rho_2 = ds['pot_rho_2']
    area = xr.Dataset(ds['area']).to_array().squeeze().drop_vars('variable')

    # Build disjoint region masks on the shelf.
    region_masks = build_sector_masks(area, shelf_mask)

    base_salt = salt_transformation * area / 1e6
    base_heat = heat_transformation * area / 1e6

    results_salt = []
    results_heat = []

    for i in range(len(bin_bottoms)):
        # Create binary mask for each bin
        bin_mask = xr.where((pot_rho_2 > bin_bottoms[i]) & (pot_rho_2 <= isopycnal_bins[i + 1]), 1.0, 0.0)

        # Sum over time within each year and then over lon/lat for each region.
        salt_sum = (base_salt * bin_mask * region_masks).groupby('time.year').sum('time').cf.sum(['longitude', 'latitude'])
        heat_sum = (base_heat * bin_mask * region_masks).groupby('time.year').sum('time').cf.sum(['longitude', 'latitude'])

        results_salt.append(salt_sum.expand_dims({'isopycnal_bins': [isopycnal_bin_mid[i]]}))
        results_heat.append(heat_sum.expand_dims({'isopycnal_bins': [isopycnal_bin_mid[i]]}))

    # Concatenate results along isopycnal dimension
    salt_transformation = xr.concat(results_salt, dim='isopycnal_bins').transpose('region', 'isopycnal_bins', 'year')
    heat_transformation = xr.concat(results_heat, dim='isopycnal_bins').transpose('region', 'isopycnal_bins', 'year')

    # Normalise each yearly sum by days in that same year.
    days_per_year = ds['days_per_month'].groupby('time.year').sum('time')
    c_p = 3992.1  # J kg-1 degC-1

    salt_transformation /= days_per_year
    heat_transformation /= (c_p * days_per_year)

    # Convert to per-density-bin values.
    bin_width = xr.DataArray(isopycnal_bin_diff, coords={'isopycnal_bins': isopycnal_bin_mid}, dims=['isopycnal_bins'])
    salt_transformation /= bin_width
    heat_transformation /= bin_width

    # Overwrite zeros with NaNs where no cells contributed.
    salt_transformation = salt_transformation.where(salt_transformation != 0)
    heat_transformation = heat_transformation.where(heat_transformation != 0)

    # Change sign so positive means conversion into denser water masses.
    salt_transformation *= -1
    heat_transformation *= -1

    # Naming and units.
    salt_transformation.name = 'salt_transformation'
    heat_transformation.name = 'heat_transformation'
    salt_transformation.attrs['units'] = 'Sv (kg m-3)^-1'
    heat_transformation.attrs['units'] = 'Sv (kg m-3)^-1'

    return salt_transformation, heat_transformation


def shelf_mask_isobath(var, model_dict):
    '''
    Masks ACCESS-OM2-01 and Pan-Antarctic variables by the region polewards of the 1000m isobath as computed using
    a script contributed by Adele Morrison. Panan isobath created by Christina Schmidt"
    Only to be used with ACCESS-OM2-0.1 and Pan-Antarctic output!
    '''

    paths = {
             "mom5": "<grids-dir>/Antarctic_slope_contour_1000m.npz",
             "mom6": "<grids-dir>/Antarctic_slope_contour_1000m_MOM6_01deg.nc",
             }

    var = var.cf.sel({'latitude': slice(-90, -59)})

    if paths[model_dict][-3:] == '.nc':
        shelf_mask = xr.open_dataset(paths[model_dict])['contour_masked_above']
    else:
        contour_file = np.load(paths[model_dict])
        shelf_mask = xr.DataArray(contour_file['contour_masked_above'],
                                  coords=var.coords,
                                  dims=var.dims,
                                  name='contour_masked_above')

    shelf_mask = xr.where(shelf_mask == 0, 1, 0)
    masked_var = var * shelf_mask

    return masked_var, shelf_mask


expts = ['01deg_jra55v140_iaf_cycle4', '01deg_jra55v13_ryf9091_qian_wthmp', '01deg_jra55v13_ryf9091_qian_wthp', '01deg_jra55v13_ryf9091']
expts_names = ['IAF', 'Fmw', 'Fnomw', 'control']
freq = '1mon'


def configure_tempdir(i):
    # Use a per-job temporary directory so concurrent PBS jobs never interfere.
    pbs_jobid = os.environ.get("PBS_JOBID", f"pid-{os.getpid()}").split(".")[0]
    tmp_root = pathlib.Path(os.environ.get("PBS_JOBFS") or os.environ.get("TMPDIR") or "/tmp")
    temp_path = tmp_root / f"swmt_calc_{pbs_jobid}_{i}"
    temp_path.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(temp_path)
    os.environ["TMP"] = str(temp_path)
    os.environ["TEMP"] = str(temp_path)


def compute_swmt(ds):
    salt_transformation = compute_salt_transformation(ds)
    heat_transformation = compute_heat_transformation(ds)

    depth = xr.Dataset(ds['maximum_depth']).to_array().squeeze()
    depth_shelf, shelf_mask = shelf_mask_isobath(depth, 'mom5')

    salt_transformation_binned, heat_transformation_binned = isopycnal_bins(ds, shelf_mask, salt_transformation, heat_transformation)
    net_transformation_binned = (salt_transformation_binned + heat_transformation_binned).rename('net_transformation')
    net_transformation_binned.attrs['units'] = 'Sv (kg m-3)^-1'

    global_net_transformation = net_transformation_binned.sum('region').rename('global_net_transformation')
    global_net_transformation.attrs['units'] = 'Sv (kg m-3)^-1'

    swmt_by_region = xr.Dataset({
        'salt_transformation': salt_transformation_binned,
        'heat_transformation': heat_transformation_binned,
        'net_transformation': net_transformation_binned,
        'global_net_transformation': global_net_transformation,
    })

    swmt_by_region.attrs['region_order'] = 'Weddell, Adelie, Prydz, Ross, AmundsenBellingshausen'
    swmt_by_region.attrs['note'] = "sum over 'region' of net_transformation yields total shelf/global SWMT"
    swmt_by_region.attrs['density_coordinate'] = "pot_rho_2"
    swmt_by_region.attrs['density_reference_pressure'] = "2000 dbar"
    swmt_by_region.attrs['density_coordinate_note'] = "isopycnal_bins are absolute potential density, pot_rho_2 = 1000 + TEOS-10 sigma2"

    sector_bounds_attr = ("Weddell: lon in [-66, 20); "
                          "Adelie: lon in [90, 160); "
                          "Prydz: lon in [20, 90); "
                          "AmundsenBellingshausen: lon in [-150, -66); "
                          "Ross: lon in all remaining longitudes on shelf, i.e. [160, -150)")

    swmt_by_region.attrs['sector_bounds_lon_180'] = sector_bounds_attr
    swmt_by_region.attrs['sector_definition_note'] = "Longitudes are mapped to [-180, 180) before sector masking"
    swmt_by_region['region'].attrs['long_name'] = "Antarctic shelf sector"
    swmt_by_region['region'].attrs['bounds_lon_180'] = sector_bounds_attr
    swmt_by_region['region'].attrs['region_bounds_lon_180_ordered'] = "Weddell:[-66,20); Adelie:[90,160); Prydz:[20,90); Ross:[remainder]; AmundsenBellingshausen:[-150,-66)"

    for v in ['salt_transformation', 'heat_transformation', 'net_transformation', 'global_net_transformation']:
        swmt_by_region[v].attrs['sector_bounds_lon_180'] = sector_bounds_attr

    swmt_by_region['isopycnal_bins'].attrs['long_name'] = "potential density referenced to 2000 dbar"
    swmt_by_region['isopycnal_bins'].attrs['standard_name'] = "sea_water_potential_density"
    swmt_by_region['isopycnal_bins'].attrs['units'] = "kg m-3"
    swmt_by_region['isopycnal_bins'].attrs['reference_pressure'] = "2000 dbar"
    swmt_by_region['isopycnal_bins'].attrs['relation_to_sigma2'] = "pot_rho_2 = 1000 + sigma2"

    return swmt_by_region


def slice_time_indices(ds, start, stop):
    time_slice = slice(start, stop)
    sliced = {}
    for key, value in ds.items():
        if isinstance(value, dict):
            sliced[key] = {name: var.isel(time=time_slice) if 'time' in var.dims else var
                           for name, var in value.items()}
        elif hasattr(value, 'dims') and 'time' in value.dims:
            sliced[key] = value.isel(time=time_slice)
        else:
            sliced[key] = value

    return sliced


def main():
    print(sys.argv)
    if len(sys.argv) < 2:
        raise SystemExit("Usage: SWMT_calculation.py EXPERIMENT_INDEX [--year-index N] [--time-index-start N] [--time-index-stop N|None] [--output-file PATH]")

    i = int(sys.argv[1])
    year_index = None
    output_file = None
    time_index_start = None
    time_index_stop = None
    if '--year-index' in sys.argv:
        j = sys.argv.index('--year-index')
        year_index = int(sys.argv[j + 1])
    if '--time-index-start' in sys.argv:
        j = sys.argv.index('--time-index-start')
        time_index_start = int(sys.argv[j + 1])
    if '--time-index-stop' in sys.argv:
        j = sys.argv.index('--time-index-stop')
        value = sys.argv[j + 1]
        time_index_stop = None if value == 'None' else int(value)
    if '--output-file' in sys.argv:
        j = sys.argv.index('--output-file')
        output_file = pathlib.Path(sys.argv[j + 1])

    if year_index is not None and time_index_start is not None:
        raise ValueError("Use either --year-index or --time-index-start, not both")

    configure_tempdir(i)
    output_dir = pathlib.Path(__file__).resolve().parent / "submission_scripts"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Processing ", expts_names[i])
    lon_slice = slice(None, None)
    lat_slice = slice(None, -59)

    if year_index is None:
        ds = get_variables(expts[i], freq, lon_slice, lat_slice, model="mom5")
        if time_index_start is not None:
            print(f"Using time indices: [{time_index_start}, {time_index_stop})")
            ds = slice_time_indices(ds, time_index_start, time_index_stop)
        output = output_file or output_dir / f"swmt_by_region_{expts_names[i]}.nc"
    else:
        dirs = output_dirs(expts[i])
        outputs_per_year = 4
        first = year_index * outputs_per_year
        last = first + outputs_per_year
        if last > len(dirs):
            raise IndexError(f"year_index {year_index} requires outputs [{first}, {last}), but only {len(dirs)} output directories exist")
        selected_dirs = dirs[first:last]
        print("Using output directories:")
        for source_dir in selected_dirs:
            print(f"  {source_dir}")
        ds = get_variables_from_output_dirs(selected_dirs, lon_slice, lat_slice, model="mom5")
        output = output_file or output_dir / f"swmt_by_region_{expts_names[i]}_{year_index:04d}.nc"

    swmt_by_region = compute_swmt(ds)
    swmt_by_region.attrs['experiment'] = expts[i]
    swmt_by_region.attrs['experiment_name'] = expts_names[i]
    if year_index is not None:
        swmt_by_region.attrs['year_index'] = year_index
        swmt_by_region.attrs['outputs_per_year'] = 4
    if time_index_start is not None:
        swmt_by_region.attrs['time_index_start'] = time_index_start
        swmt_by_region.attrs['time_index_stop'] = 'None' if time_index_stop is None else time_index_stop

    print("Saving output for ", expts_names[i])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    temporary.unlink(missing_ok=True)
    # Compute before writing: lazily reading source netCDF from dask threads
    # while HDF5 writes the output intermittently deadlocks.
    swmt_by_region = swmt_by_region.load()
    swmt_by_region.to_netcdf(temporary, mode='w')
    temporary.replace(output)


if __name__ == "__main__":
    main()

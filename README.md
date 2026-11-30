# ACC and AABW response to Antarctic meltwater in ACCESS-OM2-01

Code to reproduce the figures of the paper comparing the Antarctic Circumpolar
Current (ACC), surface water-mass transformation (SWMT), Antarctic Bottom Water
(AABW) formation and dense shelf-water export in two ACCESS-OM2-01 (0.1°)
simulations:

* **control**: repeat-year (RYF 1990–91) JRA55-do forcing;
* **future** (meltwater): the same forcing with added Antarctic meltwater,
  branched from the control at model year 2110.

The two runs are compared over the same model years, 2110–2159, which the figures
label as calendar years 2000–2049.

## Contents

| Path | What it does |
|---|---|
| `figures.ipynb` | Makes the main-text figures (Figs. 1–4) from the post-processed data |
| `supplementary_figures.ipynb` | Makes the supplementary figure (bottom potential temperature change) |
| `processing/` | Scripts that made the post-processed data from the raw model output |
| `environment.yml` | Python packages needed to run the notebooks |

## Data

The raw model output used in this analysis is too large to host publicly.
The post-processed data needed by both notebooks (about 0.6 GB) are archived on
Zenodo together with a snapshot of this repository: [10.5281/zenodo.24671374](https://doi.org/10.5281/zenodo.24671374) (all versions).

To run the notebooks, download the data files into `data/` in the root of this repository:

| File | Contents | Made by |
|---|---|---|
| `drake_transport_{control,future}.nc` | Depth-integrated zonal transport through Drake Passage (66°W, 71–54.9°S), monthly | `compute_drake_transport.py` |
| `swmt_sigma2_by_region_{control,future}.nc` | Surface water-mass transformation in σ₂ classes per region, yearly | `SWMT_calculation.py` |
| `overturning_streamfunction_50S_40S_{control,future}.nc` | Overturning streamfunction in σ₂ space per region, 50–40°S, monthly | `AABW_streamfunction_by_region.py` |
| `salt_averaged_{con,future}_2110_2139.nc`, `density_averaged_future_2110_2139.nc` | Time-mean 3D salinity and σ₂, model years 2110–2139 | `write_acc_mean_3d_blocks.py` |
| `bottom_salinity_2140_2159_{control,future}.nc` | Bottom salinity, mean over model years 2140–2159 | `S_two_levels_direct.py` |
| `shelf_budget_annual_{control,future}.nc` | Density-binned volume budget of the shelf shallower than 1000 m, annual means | `slope_budget.py` (mask: `make_slope_mask.py`) |
| `bottom_pot_temp_2140_2159_{control,future}.nc` | Bottom potential temperature, mean over model years 2140–2159 | `bottom_pot_temp_mean.py` |
| `bathymetry.nc` | Model ocean depth south of 40°S | ACCESS-OM2-01 grid file |

Paths to the raw output and to intermediate files are shown as placeholders
(`<raw-output-dir>`, `<intermediate-dir>`, `<grids-dir>`, and `<project>`,
`<storage>`, `<module-path>` in the PBS headers); set them for your system.
Each script in `processing/` writes intermediate files (one per model output or
per year) and has a matching `run_*.sh` PBS job; `submit_*.sh` submits the jobs
as arrays. `make_open_data.py` then reduces these intermediates to the files
above, only concatenating, subsetting or time-averaging them.

## Running

```bash
conda env create -f environment.yml
conda activate acc-aabw-paper
mkdir -p figures
jupyter lab figures.ipynb supplementary_figures.ipynb
```

Each notebook writes its PNGs to `figures/`.

## Licence

Code: MIT (see `LICENSE`). Data on Zenodo: CC-BY-4.0.

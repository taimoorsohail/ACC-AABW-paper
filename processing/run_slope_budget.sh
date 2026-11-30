#!/bin/bash
#PBS -N slope_budget
#PBS -P <project>
#PBS -q normalbw
#PBS -l walltime=01:00:00
#PBS -l ncpus=4
#PBS -l mem=32GB
#PBS -l jobfs=10GB
#PBS -l storage=<storage>
#PBS -l wd
#PBS -j oe
#PBS -r y

# Density-binned volume budget of the Antarctic shelf (< 1000 m) for one model
# year (2110 + array index) of either run.
set -euo pipefail
module use <module-path>
module load conda/analysis3
export PYTHONNOUSERSITE=1

ROLE=${ROLE:?ROLE must be set to future or control}
year_index=${TASK_INDEX:-${PBS_ARRAY_INDEX:?}}
printf -v tag "%03d" "${year_index}"
python3 processing/slope_budget.py "${ROLE}" "${year_index}" \
    "slope_budget_${ROLE}_yearly/slope_budget_year_${tag}.nc"

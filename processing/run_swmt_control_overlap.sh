#!/bin/bash
#PBS -P <project>
#PBS -q normalbw
#PBS -l walltime=12:00:00
#PBS -l ncpus=16
#PBS -l mem=128GB
#PBS -l jobfs=10GB
#PBS -l storage=<storage>
#PBS -l wd
#PBS -N swmt_con_ovl
#PBS -j oe
#PBS -r y

set -euo pipefail
module use <module-path>
module load conda/analysis3
export PYTHONNOUSERSITE=1
unset PYTHONPATH
unset PYTHONUSERBASE
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

array_index=${TASK_INDEX:-${PBS_ARRAY_INDEX:-0}}
if (( array_index < 0 || array_index >= 50 )); then
    echo "array_index ${array_index} outside [0, 49]"
    exit 2
fi

# Fmw branches from control output836 (model year 2110). Control output
# directories start at output000 with four outputs per year, so control year
# index 209 is the year parallel to Fmw year index 0.
control_year_index=$((209 + array_index))

OUTPUT_DIR="${OUTPUT_DIR:-swmt_by_region_control_sigma2_5region_overlap_yearly}"
mkdir -p "${OUTPUT_DIR}"
printf -v tag "%04d" "${array_index}"
output="${OUTPUT_DIR}/swmt_by_region_control_sigma2_5region_overlap_${tag}.nc"

echo "Job ID: ${PBS_JOBID}"
echo "Control SWMT sigma2 overlap year chunk: ${array_index} (control year index ${control_year_index})"
echo "Output: ${output}"
echo "Starting at: $(date)"
python3 processing/SWMT_calculation.py 3 --year-index "${control_year_index}" --output-file "${output}"
echo "Finished at: $(date)"

#!/bin/bash
#PBS -P <project>
#PBS -q normalbw
#PBS -l walltime=04:00:00
#PBS -l ncpus=16
#PBS -l mem=128GB
#PBS -l jobfs=20GB
#PBS -l storage=<storage>
#PBS -l wd
#PBS -N acc_mean_3d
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

PRODUCT=${PRODUCT:?PRODUCT must be set}
OUTPUT_DIR=${OUTPUT_DIR:-acc_mean_3d_blocks}
mkdir -p "${OUTPUT_DIR}"

output="${OUTPUT_DIR}/${PRODUCT}.nc"

echo "Job ID: ${PBS_JOBID}"
echo "Product: ${PRODUCT}"
echo "Output: ${output}"
echo "Starting at: $(date)"
python3 processing/write_acc_mean_3d_blocks.py "${PRODUCT}" "${output}"
echo "Finished at: $(date)"

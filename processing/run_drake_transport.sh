#!/bin/bash
#PBS -P <project>
#PBS -q normalbw
#PBS -l walltime=04:00:00
#PBS -l ncpus=4
#PBS -l mem=48GB
#PBS -l jobfs=4GB
#PBS -l storage=<storage>
#PBS -l wd
#PBS -N Drake_lon66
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
ROLE=${ROLE:?ROLE must be set to control or future}
OUTPUT_DIR=${OUTPUT_DIR:-drake_lon66_lat71_54p9}
mkdir -p "${OUTPUT_DIR}"
python3 processing/compute_drake_transport.py "${ROLE}" --output-dir "${OUTPUT_DIR}"

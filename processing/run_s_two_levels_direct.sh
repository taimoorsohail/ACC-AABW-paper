#!/bin/bash
#PBS -P <project>
#PBS -q normalbw
#PBS -l walltime=12:00:00
#PBS -l ncpus=16
#PBS -l mem=128GB
#PBS -l jobfs=4GB
#PBS -l storage=<storage>
#PBS -l wd
#PBS -N salt_sigma2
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

N_CON_FILES=920
N_FUTURE_FILES=200
TOTAL_TASKS=$((N_CON_FILES + N_FUTURE_FILES))
BATCH_SIZE=4
N_BATCHES=$(((TOTAL_TASKS + BATCH_SIZE - 1) / BATCH_SIZE))

array_index=${TASK_INDEX:-${PBS_ARRAY_INDEX:-0}}
if (( array_index < 0 || array_index >= N_BATCHES )); then
    echo "array_index ${array_index} outside [0, $((N_BATCHES - 1))]"
    exit 2
fi

OUTPUT_DIR="${OUTPUT_DIR:-salinity_on_pot_rho_2_1036p56_partials}"
mkdir -p "${OUTPUT_DIR}"

run_one() {
    local global_index=$1
    local experiment source_index index_tag output
    if (( global_index < N_CON_FILES )); then
        experiment="con"
        source_index="${global_index}"
    else
        experiment="future"
        source_index=$((global_index - N_CON_FILES))
    fi
    printf -v index_tag "%04d" "${source_index}"
    output="${OUTPUT_DIR}/salinity_on_pot_rho_2_1036p56_${experiment}_${index_tag}.nc"
    echo "Starting ${experiment} source ${source_index} at $(date)"
    python3 processing/S_two_levels_direct.py "${experiment}" "${source_index}" "${output}" --target-density 1036.56 --num-workers 4
}

echo "Job ID: ${PBS_JOBID}"
echo "Batch: ${array_index}/$((N_BATCHES - 1))"
echo "Starting at: $(date)"

first_index=$((array_index * BATCH_SIZE))
pids=()
for ((offset = 0; offset < BATCH_SIZE; offset++)); do
    global_index=$((first_index + offset))
    if (( global_index < TOTAL_TASKS )); then
        run_one "${global_index}" &
        pids+=("$!")
    fi
done

status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done

echo "Finished at: $(date), status=${status}"
exit "${status}"

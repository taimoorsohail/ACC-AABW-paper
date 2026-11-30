#!/bin/bash
#PBS -P <project>
#PBS -q normalbw
#PBS -l walltime=12:00:00
#PBS -l ncpus=16
#PBS -l mem=128GB
#PBS -l jobfs=10GB
#PBS -l storage=<storage>
#PBS -l wd
#PBS -N AABW_psi_region
#PBS -j oe
#PBS -r y

set -euo pipefail

module unload python3 2>/dev/null || true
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
files_per_task=${FILES_PER_TASK:-2}
first_global_index=$((array_index * files_per_task))
output_dir="${OUTPUT_DIR:-AABW_streamfunction_by_region_weddell66_partials}"
mkdir -p "${output_dir}"

run_source() {
    local global_index=$1 model source_index tag output
    if (( global_index < 400 )); then
        model=control
        source_index=${global_index}
    elif (( global_index < 600 )); then
        model=future
        source_index=$((global_index - 400))
    elif (( global_index < 800 )); then
        # Control outputs 836-1035 (model years 2110-2159), parallel to future.
        model=control
        source_index=$((global_index - 600 + 640))
    else
        return 0
    fi
    printf -v tag "%04d" "${source_index}"
    output="${output_dir}/AABW_streamfunction_by_region_${model}_${tag}.nc"
    echo "START ${model} source ${source_index}: $(date)"
    python3 processing/AABW_streamfunction_by_region.py "${model}" "${source_index}" "${output}" --num-workers "$((PBS_NCPUS / files_per_task))"
    echo "FINISH ${model} source ${source_index}: $(date)"
}

echo "Job ID: ${PBS_JOBID}"
echo "Task index: ${array_index}; first source: ${first_global_index}"

pids=()
for ((offset = 0; offset < files_per_task; offset++)); do
    run_source $((first_global_index + offset)) &
    pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
exit "${status}"

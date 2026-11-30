#!/bin/bash
set -euo pipefail

# Fmw has 200 three-month output directories, i.e. 50 model years.
# Gadi currently has max_array_size=10, so submit five ten-task arrays.
for start in $(seq 0 10 40); do
    end=$((start + 9))
    qsub -J ${start}-${end} processing/run_swmt_fmw.sh
done

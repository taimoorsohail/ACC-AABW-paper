#!/bin/bash
set -euo pipefail

# Control SWMT for model years 2110-2159, parallel to the 50 Fmw years.
# Gadi currently has max_array_size=10, so submit five ten-task arrays.
for start in $(seq 0 10 40); do
    end=$((start + 9))
    qsub -J ${start}-${end} processing/run_swmt_control_overlap.sh
done

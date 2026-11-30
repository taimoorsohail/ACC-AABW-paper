#!/bin/bash
set -euo pipefail

# Build the shelf face masks first (once):
#     python3 processing/make_slope_mask.py
# 50 years for each run. Gadi currently has max_array_size=10.
for role in future control; do
    for start in $(seq 0 10 40); do
        end=$((start + 9))
        echo "${role} years ${start}-${end}: $(qsub -v ROLE=${role} -J ${start}-${end} processing/run_slope_budget.sh)"
    done
done

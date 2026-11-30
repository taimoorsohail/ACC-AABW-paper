#!/bin/bash
set -euo pipefail

# Control AABW streamfunction for outputs 836-1035 (model years 2110-2159),
# parallel to the future run. Tasks 300-399 map to global indices 600-799.
# Gadi currently has max_array_size=10, so submit ten ten-task arrays.
for start in $(seq 300 10 390); do
    end=$((start + 9))
    qsub -J ${start}-${end} processing/run_AABW_streamfunction_by_region.sh
done

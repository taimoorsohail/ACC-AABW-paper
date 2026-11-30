#!/bin/bash
set -euo pipefail

# Gadi currently has max_array_size=10, so submit the 300 regional AABW
# array tasks as 30 ten-task arrays. Each array task processes two source files.
for start in $(seq 0 10 290); do
    end=$((start + 9))
    qsub -J ${start}-${end} processing/run_AABW_streamfunction_by_region.sh
done

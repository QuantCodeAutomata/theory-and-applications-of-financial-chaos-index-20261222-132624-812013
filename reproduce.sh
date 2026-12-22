#!/usr/bin/env bash
# Runs the test suite and every experiment from the repository root.
set -e
cd "$(dirname "$0")"
python -m pytest
python -m exp.exp1_rpcm_sensitivity
python -m exp.exp2_lag_selection
python -m exp.exp3_fcix_segmentation
python -m exp.exp4_long_memory
python -m exp.exp5_fcvar
python -m exp.exp6_information_dynamics

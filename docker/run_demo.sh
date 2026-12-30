#!/bin/bash
# Short demo: one problem, two runs, then the independent check of the returned trajectories.
OUT_DIR="$(mktemp -d)"
export OUT_DIR
RUNS=2 TMAX=20 bash /demo/run_all.sh panda__1cube

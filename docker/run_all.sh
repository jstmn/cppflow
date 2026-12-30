#!/bin/bash
# All 13 problems of Table I (or those given as arguments), 10 runs each. Finished problems are skipped.
OUT_DIR="${OUT_DIR:-/out}"
problems=("$@")
if [ ${#problems[@]} -eq 0 ]; then
    problems=(panda__1cube panda__2cubes panda__flappy_bird
        fetch_arm__circle fetch_arm__hello fetch_arm__rot_yz2 fetch_arm__s fetch_arm__square
        fetch__circle fetch__hello fetch__rot_yz2 fetch__s fetch__square)
fi
for p in "${problems[@]}"; do
    [ -f "$OUT_DIR/$p/done" ] && continue
    mkdir -p "$OUT_DIR/$p"
    timeout "${LIMIT:-9000}" python /demo/run_benchmark.py "$p" --runs "${RUNS:-10}" --tmax "${TMAX:-60}" 2>&1 | tee "$OUT_DIR/$p/log.txt"
done
python /demo/check_paths.py "${problems[@]}"
python /demo/summarize.py "${problems[@]}"

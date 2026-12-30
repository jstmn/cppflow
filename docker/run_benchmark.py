"""Table I of CppFlow for one problem, with the authors' planner and the settings of their scripts/benchmark.py.

Differences from scripts/benchmark.py: one problem per process (so seed 0 at the start of each problem), the
trajectory of every results row is kept, and the optimiser's time limit TMAX is an option (the commit has 10 s,
with 60 s commented out beside it; the paper gives each run 60 s, and that is the default here).
"""
import argparse
import functools
import json
import os
import time
import traceback

import numpy as np
import pandas as pd
import torch

from cppflow import optimization, planners
from cppflow.config import RESULTS_CSV_COLS
from cppflow.problem import get_problem_dict
from cppflow.utils import set_seed

KWARGS = {
    "k": 175,
    "verbosity": 0,
    "run_batch_opt": False,
    "do_rerun_if_large_dp_search_mjac": True,
    "do_rerun_if_optimization_fails": True,
    "only_1st": False,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("problem")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--tmax", type=float, default=60.0)
    args = parser.parse_args()
    out_dir = os.path.join(os.environ.get("OUT_DIR", "/out"), args.problem)
    os.makedirs(out_dir, exist_ok=True)

    set_seed()
    paths = []
    original_write = planners.write_qpath_to_results_df

    def write_and_keep(results_df, qpath, problem):
        original_write(results_df, qpath, problem)
        t_copy = time.time()
        paths.append(qpath.detach().cpu().numpy().copy())
        results_df["t0"] += time.time() - t_copy  # not charged to the planner, like the authors' logging

    planners.write_qpath_to_results_df = write_and_keep
    optimization.write_qpath_to_results_df = write_and_keep
    optimization.run_lm_alternating_loss = functools.partial(optimization.run_lm_alternating_loss, tmax=args.tmax)

    problem = get_problem_dict([args.problem])[args.problem]
    print(problem)
    for run in range(args.runs):
        paths.clear()
        planner = planners.CppFlowPlanner(problem.robot)
        ikflow_seconds = []
        original_ikflow = planners.Planner._get_k_ikflow_qpaths

        def timed_ikflow(self, *a, _seconds=ikflow_seconds, _original=original_ikflow, **kw):
            t_start = time.time()
            result = _original(self, *a, **kw)
            torch.cuda.synchronize()
            _seconds.append(time.time() - t_start)
            return result

        planners.Planner._get_k_ikflow_qpaths = timed_ikflow
        torch.cuda.reset_peak_memory_stats()
        results = {"df": pd.DataFrame(columns=RESULTS_CSV_COLS), "t0": time.time()}
        error = ""
        wall = time.time()
        try:
            planner.generate_plan(problem, **KWARGS, results_df=results)
        except (AssertionError, AttributeError, RuntimeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            planners.Planner._get_k_ikflow_qpaths = original_ikflow
        frame = results["df"]
        frame.to_csv(os.path.join(out_dir, f"run{run}.csv"))
        np.savez_compressed(
            os.path.join(out_dir, f"run{run}.npz"),
            q=np.array(paths, dtype=np.float32),
            t=frame["Time Elapsed (s)"].to_numpy(dtype=float)[: len(paths)],
            valid=frame["is valid"].to_numpy(dtype=bool)[: len(paths)],
        )
        info = {
            "run": run,
            "error": error,
            "rows": len(frame),
            "tmax": args.tmax,
            "ikflow_s": ikflow_seconds,
            "wall_s": time.time() - wall,
            "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
            "reserved_vram_mib": torch.cuda.max_memory_reserved() / 2**20,
            "load": os.getloadavg()[0],
        }
        with open(os.path.join(out_dir, f"run{run}.json"), "w", encoding="utf-8") as handle:
            json.dump(info, handle)
        valid = frame[frame["is valid"].astype(bool)]
        first = valid.iloc[0]["Time Elapsed (s)"] if len(valid) else float("inf")
        last = valid.iloc[-1] if len(valid) else None
        length = f"{last['path_length_rad']:.3f} rad {last['path_length_m']:.3f} m" if last is not None else "-"
        print(f"[run] {args.problem} {run}: first valid {first:.2f} s, last valid {length}, {json.dumps(info)}")
        del planner
        torch.cuda.empty_cache()
    with open(os.path.join(out_dir, "done"), "w", encoding="utf-8") as handle:
        handle.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))


if __name__ == "__main__":
    main()

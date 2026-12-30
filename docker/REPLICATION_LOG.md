---
venue: ICRA
year: 2024
repo: jstmn__cppflow
url: https://github.com/jstmn/cppflow
commit: ce366d1
paper: "CppFlow: Generative Inverse Kinematics for Efficient and Robust Cartesian Path Planning"
languages: Python
ros: none
upstream_docker: none
replication_files: docker/Dockerfile.demo, docker/Dockerfile.head, docker/suggested_fix.patch, docker/run_benchmark.py, docker/check_paths.py, docker/summarize.py, docker/run_all.sh, docker/run_demo.sh, docker/criterion.txt
base_image: python:3.8.19-slim-bookworm
gpu_required: "yes"
data: "problems bundled; downloaded: the authors' three IKFlow networks (680 MB, public)"
demo: "panda__1cube, 2 runs of the paper's planner, then an independent check of the trajectories; run_all.sh does Table I (13 problems x 10 runs)"
run_command: "docker build -f docker/Dockerfile.demo -t osrr/jstmn__cppflow:demo docker && docker run --rm --init --gpus all -u $(id -u) -v $PWD/models:/home/demo/.cache/ikflow -v $PWD/out:/out osrr/jstmn__cppflow:demo"
result: partial
result_detail: "Table I at the paper's commit, 13 problems x 10 runs, 50 s limit, run twice. With the collision meshes of the URDF (our criterion) the success rate matches on 11/13 (Quadro P3000) and 9/13 (RTX 3090), with the visual meshes (paper and authors' check) on 12/13 both times; the paper has 100 % on all. Trajectory length matches on 13/13 (-5 to +8 %) and 12/13 (-3 to +10 %). Fetch.Arm circle: the planner solves 7/10 and 8/10; the cause of the failures was found"
fixes: "paper's commit 2b6ad30 and its pinned jrl/ikflow fetched inside the image; Python 3.8.19 exactly (the packages refuse 3.8.20); optimiser limit TMAX 60 s, as in the paper's text (the commit has 10 s, with 60 commented out); one process per problem"
image_size: 6.27 GB
build_minutes: 8
work_minutes: 311
date: "2026-12-28"
---

## Summary
This section and the ones up to "Reviewer note" describe the first replication (Quadro P3000). The second one (RTX 3090) is in "Test of this branch".

CppFlow plans joint trajectories that follow a given end-effector path. We ran the "cppflow - ours" rows of Table I with the authors' code at the commit the README names for the paper, their networks and their settings (K=175), 10 runs per problem, and checked every trajectory with our own code.

- **Trajectory length after 50 s: reproduced on all 13 problems**, within -5 % to +8 % of the paper.
- **Success rate after 50 s: reproduced on 11 of 13** (at least 9 of 10 runs). The two others are Fetch.Arm circle (6/10) and Panda flappy-bird (4/10); the paper has 100 % everywhere.
- **Flappy-bird depends on the definition of a collision.** The planner reports all 10 runs as valid. Its check uses the visual meshes of the robot, and the paper also builds its collision capsules from the visual meshes; with those our check also gives 10/10. The collision meshes are our own, stricter choice. With the collision meshes of the same URDF, 6 of 10 cut into the obstacle by 0.15 to 1.5 mm.
- **Fetch.Arm circle: 3 of 10 runs end without a valid trajectory.** These failures are real, and their cause is explained in "Test of this branch". The difference to the 10 of 10 of the paper can still be chance.
- Times to a valid solution are about 7 to 17 times the paper's (Quadro P3000 against RTX 4090), so nothing can be said about the speed claims.

The criterion asked for all 13 success rates, so the result is `partial`. With the paper's collision definition it would be 12 of 13, still `partial`.

## Repository
HEAD (`ce366d1`) is a later rewrite; it was not run in the first replication (see "Test of this branch" for a short run). The paper's version is `2b6ad30`: `scripts/benchmark.py` (Table I), `cppflow/planners.py`, `search.py`, `optimization.py`, `plan.py` (validity), `problems/`, `paths/`. It pins the author's `jrl` (`590234f0`) and `ikflow` (`36d0bcde`).

## Steps
1. Wrote `docker/criterion.txt` before the first run: success rate and length after 50 s are judged; times and the 2.5 s columns only reported; the 50 s limit is not extended for the slower GPU.
2. Built the image with the versions of the authors' `poetry.lock` (PyTorch 2.3.0, CUDA 12.1).
3. `docker/run_benchmark.py` calls the authors' `CppFlowPlanner` with the arguments of `scripts/benchmark.py` and keeps every trajectory. Changes: one process per problem (seed 0 at the start of each) and `TMAX = 60`. The commit has `TMAX = 10`, with 60 commented out beside it. 60 s is the paper's value ("CppFlow and Torm are allotted 60s per run").
4. `docker/check_paths.py` rebuilds targets from the YAML/CSV files, computes kinematics from the URDF and collisions with python-fcl. It uses no function of cppflow, jrl or Klampt. Negative control: 0.001 rad on one joint at one waypoint is rejected (0.6 to 0.8 mm), and random poses give obstacle and self collisions.
5. First check failed on a mesh path (our mistake, fixed). Full benchmark: 4 h 48 min, no crash; load 1.3 to 2.9 on 8 threads.
6. The check and the planner disagreed on 9 of 127 trajectories: flappy-bird 6, and one each on 2cubes, Fetch.Full circle (4.8 mm deep) and Fetch.Arm circle (self collision). Link positions and boxes agree exactly. The cause is the geometry: the bounding boxes of Klampt's Panda links equal the visual meshes, not the collision meshes. With `MESHES=visual` all 9 pass. We added this as a second column; the criterion was not changed.

## Result
Judged with the collision meshes. "Reported" is the planner's own verdict; it equals our check with visual meshes on every problem.

| Problem | success 50 s: ours / reported / paper | length 50 s, rad (m): ours | paper | time to valid, s: ours | paper |
|---|---|---|---|---|---|
| Fetch.Arm circle | **6** / 7 / 10 | 15.38 | 14.98 | 20.3 | 1.211 |
| Fetch.Arm hello | 10 / 10 / 10 | 59.54 | 62.52 | 10.6 | 1.126 |
| Fetch.Arm rotation | 10 / 10 / 10 | 26.64 | 26.76 | 4.8 | 0.535 |
| Fetch.Arm s | 10 / 10 / 10 | 14.93 | 15.47 | 8.6 | 0.788 |
| Fetch.Arm square | 10 / 10 / 10 | 18.55 | 18.48 | 7.3 | 0.747 |
| Fetch.Full circle | 9 / 10 / 10 | 12.71 (0.46) | 13.28 (0.46) | 10.5 | 1.02 |
| Fetch.Full hello | 10 / 10 / 10 | 42.11 (3.39) | 39.97 (3.49) | 9.7 | 1.243 |
| Fetch.Full rotation | 10 / 10 / 10 | 22.52 (1.19) | 21.8 (1.24) | 4.4 | 0.605 |
| Fetch.Full s | 10 / 10 / 10 | 14.14 (0.82) | 14.14 (0.77) | 7.9 | 0.785 |
| Fetch.Full square | 10 / 10 / 10 | 13.57 (0.36) | 13.97 (0.39) | 6.7 | 0.751 |
| Panda 1cube | 10 / 10 / 10 | 7.95 | 7.585 | 4.1 | 0.434 |
| Panda 2cubes | 9 / 10 / 10 | 9.75 | 9.031 | 5.1 | 0.484 |
| Panda flappy-bird | **4** / 10 / 10 | 20.04 | 20.323 | 5.3 | 0.63 |

- Lengths are means over the runs that pass our check. With visual meshes they are within -5 % to +9 %.
- Every checked trajectory meets 0.1 mm, 0.1 deg (largest 0.1006, inside the 0.001 slack set in the criterion), 7 deg / 2 cm per step and the joint limits.
- Fetch.Arm circle, runs 3, 8, 9: the optimiser stops after about 27 steps without a valid trajectory, replans once, fails again and returns after 25 to 33 s. The step limit ends these runs, not the clock. In the last step the pose error or the joint step is still above the limit. With 10 runs alone, 7/10 against 10/10 could still be chance (Fisher's exact test, two-sided p = 0.21); the later tests below show the same failure again.
- After 2.5 s no run had a valid trajectory (paper: 70 to 100 %): one IKFlow call alone takes 1.7 to 6.5 s here (the paper's initial solution time is 0.011 to 0.016 s, but it may not be the same quantity: our timer waits for the GPU to finish, the timers in the code do not).
- The ten runs differ: the starting paths of any two runs of a problem are at least 0.09 rad apart in some joint.

Default demo: `[demo] success rate matches on 1/1, trajectory length on 1/1`, `[demo] RESULT: PASS` (70 s; it covers one problem only). For the full table the script prints `RESULT: FAIL`, meaning the criterion for `success` is not met.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/jstmn__cppflow.git
cd jstmn__cppflow
docker build -f docker/Dockerfile.demo -t osrr/jstmn__cppflow:demo docker
mkdir -p models out
D="docker run --rm --init --gpus all -u $(id -u) -v $PWD/models:/home/demo/.cache/ikflow -v $PWD/out:/out"
$D osrr/jstmn__cppflow:demo                               # demo
$D osrr/jstmn__cppflow:demo bash /demo/run_all.sh         # Table I, 5 hours on a Quadro P3000, resumable
# second collision definition, on the saved trajectories (overwrites out/*/check.json):
$D -e MESHES=visual osrr/jstmn__cppflow:demo bash -c 'cd /out && python /demo/check_paths.py *__* && python /demo/summarize.py *__*'
```

## Limitations / notes
- The Torm and Stampede rows are other authors' planners and were not run, so the comparison between planners is not checked.
- The time and 2.5 s claims need a GPU like the paper's RTX 4090. Times on an RTX 3090 are in "Test of this branch".
- PyTorch used up to 5.1 GB of video memory at K=175. The peak grew over the ten runs of a process, so running all problems in one process, as `scripts/benchmark.py` does, may need more than 6 GB (not tried).
- Table I's caption says 1 mm; the paper's text and the code use 0.1 mm. We used 0.1 mm; 1 mm changes no verdict.
- In the code, if the time limit is reached before any valid trajectory, `last_valid.clone()` is called on `None`. This did not happen here.

## Reviewer note (2026-12-28)
Success counts as reported by the planner, median times, trajectory lengths and largest joint steps were recomputed from the saved trajectories of all 130 runs with separate code and agree; the ten runs of each problem start from different paths. Pose errors and collisions were not recomputed a second time; they rest on `docker/check_paths.py` and its negative controls. That `TMAX = 60` stands commented out beside `TMAX = 10` was confirmed in the source.

## Test of this branch
Done on 2026-12-29 and 2026-12-30 on a second computer: RTX 3090, Intel i7-11700KF, containers limited to 2 or 3 CPU cores. The GPU runs were made with the image of `docker/Dockerfile.demo`, criterion and limits unchanged.

**Summary.** Table I again gives `RESULT: FAIL`: the success rate matches on 9 of 13 problems with the collision meshes and on 12 of 13 with the visual meshes; the length matches on 12 of 13. All 130 runs ended without an error.

### Table I on the RTX 3090 (`run_all.sh`, 4.5 hours)
"Planner" is the planner's own verdict. The next two columns are our check of the same trajectories. Lengths are means over the runs that pass with the collision meshes, as in the first replication.

| Problem | valid after 50 s: planner | visual meshes | collision meshes | first replication: planner / collision | length, rad (m) | paper |
|---|---|---|---|---|---|---|
| Fetch.Arm circle | **8** | **8** | **5** | 7 / 6 | 15.21 | 14.98 |
| Fetch.Arm hello | 10 | 9 | 9 | 10 / 10 | 65.49 | 62.52 |
| Fetch.Arm rotation | 10 | 10 | 10 | 10 / 10 | 27.13 | 26.76 |
| Fetch.Arm s | 10 | 10 | 10 | 10 / 10 | 15.39 | 15.47 |
| Fetch.Arm square | 10 | 10 | 10 | 10 / 10 | 18.16 | 18.48 |
| Fetch.Full circle | 10 | 10 | **8** | 10 / 9 | 13.92 (0.43) | 13.28 (0.46) |
| Fetch.Full hello | 10 | 10 | 10 | 10 / 10 | 42.86 (3.34) | 39.97 (3.49) |
| Fetch.Full rotation | 10 | 10 | 10 | 10 / 10 | 22.64 (1.33) | 21.8 (1.24) |
| Fetch.Full s | 10 | 10 | 10 | 10 / 10 | **15.59** (0.74) | 14.14 (0.77) |
| Fetch.Full square | 10 | 10 | 10 | 10 / 10 | 13.49 (0.38) | 13.97 (0.39) |
| Panda 1cube | 10 | 10 | 10 | 10 / 10 | 7.47 | 7.585 |
| Panda 2cubes | 10 | 10 | **6** | 10 / 9 | 9.82 | 9.031 |
| Panda flappy-bird | 10 | 10 | **2** | 10 / 4 | 20.34 | 20.323 |

- **Fetch.Full s** misses the length limit (15.55 rad) by 0.04 rad. The ten runs lie between 9.7 and 23.6 rad (standard error of the mean 1.6), so the miss can be chance. The first replication had 14.14.
- **Fetch.Arm hello, run 8**: the planner accepts it, our check finds 0.1019 deg against the limit of 0.1 (+0.001 slack). The code computes this angle in 32-bit numbers, which near 0.1 deg have a resolution of about 0.01 deg; this is the likely reason.
- With the visual meshes the lengths are -3 % to +10 %, and Fetch.Full s is again the only miss.
- With 1 mm instead of 0.1 mm no verdict changes.

### Why two more problems miss than in the first replication
Panda 2cubes (9, now 6) and Fetch.Full circle (9, now 8) miss only because of the mesh definition. The planner reports 10 of 10 for both, and our check with the visual meshes also passes 10 of 10. The collision meshes are our own, stricter choice.

- **2cubes**: `panda_link4` touches a box at one single waypoint, at most 0.11 mm deep.
- **Fetch.Full circle**: `elbow_flex_link` touches the obstacle, 3.2 mm deep.
- **Flappy-bird**: `panda_link5` touches in 8 runs (once also `panda_link3`), at most 1.7 mm deep.
- **Fetch.Arm circle**: in 3 valid runs `upperarm_roll_link` touches `head_pan_link`, 5 to 9 mm deep. (All depths are estimates of FCL.)

The contacts of 2cubes and Fetch.Full circle appear while the optimiser makes a path shorter. The planner does not see them, because they do not exist with its meshes. Runs that pass with the collision meshes, by time:

| Time limit | 2.5 s | 5 s | 10 s | 20 s | 30 s | 50 s |
|---|---|---|---|---|---|---|
| Panda 2cubes | 10 | 8 | 7 | 6 | 6 | 6 |
| Fetch.Full circle | 10 | 10 | 10 | 10 | 9 | 8 |

A faster GPU makes more steps in 50 s, so this can explain a part of the change. The start paths are also different: the closest two start paths of a problem are 0.052 rad apart here, and at least 0.09 rad in the first replication, although both use seed 0. **With 10 runs per problem the numbers cannot tell the two replications apart**: 9 against 6 has p = 0.30, 4 against 2 has p = 0.63, 9 against 8 has p = 1 (Fisher's exact test, two-sided).

### Times and 2.5 s columns
These are real measurements, but not under the conditions of the paper (RTX 4090, i9 with 20 CPUs): RTX 3090, 2 CPU cores, and other jobs on the CPUs (load 1 to 20, 16 threads). The graphics memory was free when the runs began. "Again" is the second series with `TMAX=10`, see below.

| Problem | time to valid, s: paper | here | again | valid after 2.5 s (planner): paper | here | again |
|---|---|---|---|---|---|---|
| Fetch.Arm circle | 1.211 | 2.99 | 2.62 | 90 % | 50 % | 40 % |
| Fetch.Arm hello | 1.126 | 2.69 | 2.94 | 100 % | 0 % | 0 % |
| Fetch.Arm rotation | 0.535 | 1.27 | 1.44 | 100 % | 90 % | 90 % |
| Fetch.Arm s | 0.788 | 1.75 | 1.82 | 100 % | 100 % | 100 % |
| Fetch.Arm square | 0.747 | 1.70 | 1.93 | 100 % | 100 % | 100 % |
| Fetch.Full circle | 1.02 | 2.14 | 2.37 | 100 % | 100 % | 100 % |
| Fetch.Full hello | 1.243 | 2.96 | 3.11 | 70 % | 0 % | 0 % |
| Fetch.Full rotation | 0.605 | 1.43 | 1.51 | 100 % | 90 % | 90 % |
| Fetch.Full s | 0.785 | 1.99 | 2.00 | 100 % | 100 % | 90 % |
| Fetch.Full square | 0.751 | 2.24 | 2.19 | 100 % | 90 % | 100 % |
| Panda 1cube | 0.434 | 1.05 | 1.09 | 100 % | 90 % | 90 % |
| Panda 2cubes | 0.484 | 1.34 | 1.21 | 100 % | 100 % | 100 % |
| Panda flappy-bird | 0.63 | 1.42 | 1.34 | 100 % | 100 % | 100 % |
| Mean | | | | 96.9 % | 78 % | 77 % |

- The median time to a valid path is 2.1 to 3.0 times the one of the paper on every problem, and the order of the problems is similar.
- Both hello problems need 2.6 to 3.4 s for the first valid path here, so they have nothing after 2.5 s.
- The first IKFlow call takes 0.25 to 0.88 s here (paper's initial solution time: 0.011 to 0.016 s). Our timer waits for the GPU to finish, the timers in the code do not, so we do not compare them.

### The released time limit, `TMAX = 10`
The same benchmark with the value of the commit (10 s) instead of the 60 s of the paper, 1 hour, with the same start paths: success rate 10 of 13 (collision meshes; 12 of 13 with the visual meshes), length 8 of 13, `RESULT: FAIL`. The five length misses are all the Fetch.Full problems, +12 to +33 %. So the 50 s column of Table I needs `TMAX = 60`.

### Cause of the Fetch.Arm circle failures
In both failed runs (0 and 5) the optimiser stops at its limit of 25 steps in both attempts. In each of these four attempts a single waypoint keeps a position error above 0.1 mm (0.26 mm twice in run 0, 0.19 and 2.3 mm in run 5), and exactly there `forearm_roll_joint` stands at -3.1416 or 3.1416 rad. This joint is continuous. `clamp_to_joint_limits` stops it at -pi or pi, while the rest of the optimiser (`angular_changes`, `angular_subtraction`) treats the angle as periodic. The waypoint then improves only slowly.

To test this we ran the authors' optimiser on the CPU, without a time limit and stopping at the first valid path (one word changed in `jrl/math_utils.py`: `"cuda"` to `"cpu"`). The first group are new paths, because the CPU draws other random numbers; the second group are the start paths of the ten GPU runs above, with the second attempts:

| CPU test | released | step limit 100 | wrapped instead of clamped |
|---|---|---|---|
| Fetch.Arm circle, 30 new search paths | 15 of 30 | 20 of 30 | **30 of 30**, at most 11 steps |
| Fetch.Arm circle, the 14 start paths of the GPU runs | 8 of 14 | 10 of 14 | **14 of 14**, at most 10 steps |
| Fetch.Full circle, 10 new search paths | 10 of 10 | | 10 of 10 |

The whole planner as released, with its second attempt, solved 27 of 30 on the CPU. The change is in `docker/suggested_fix.patch`; it also applies to the current `master`, where the function is the same. It is not applied in the images. We did not run it on a GPU, and did not test how it changes the length after 50 s, nor the other problems.

**Chance.** The planner solved 7 of 10 and 8 of 10 on the two GPUs. Together, 15 of 20 against 10 of 10 in the paper has p = 0.14. A planner that solves 8 or 9 of 10 can well give 10 of 10 once. An earlier test on the RTX 3090 (3 of 4 valid) used the same start paths as runs 0 to 3 of the table and is not counted again.

### Current `master` (`docker/Dockerfile.head`, commit `ce366d1`)
`scripts/evaluate.py --planner CppFlow` ran once for each of four problems on the RTX 3090, all with exit code 0 and a path that the program itself reports as valid. It stops soon after the first valid path, so the lengths are not those of the 50 s column. We did not check these paths with our own code.

| Problem | valid | total time | length |
|---|---|---|---|
| Panda 1cube | yes | 1.31 s | 18.88 rad |
| Panda flappy-bird | yes | 1.39 s | 22.74 rad |
| Fetch.Arm circle | yes | 5.07 s (11 steps) | 16.68 rad |
| Fetch.Full hello | yes | 3.09 s | 70.17 rad, 1.83 m |

### Other tests
- **Demo** on the RTX 3090: 2 of 2 runs valid, 7.51 rad (paper 7.585), `RESULT: PASS`. It covers one problem only.
- **Flappy-bird**, ten new CPU runs (first valid path only): 10 of 10 pass with the visual meshes, 6 of 10 with the collision meshes. The visual meshes come from `<klampt use_vis_geom="1" flip_yz="1" />` in the URDFs of `jrl`. Klampt loads the collision meshes in another orientation when we set it to 0, so this is not a simple switch.
- **README recipe for the paper.** `git checkout 2b6ad30` and then `uv run python scripts/benchmark.py ...` stops with `No module named 'torch'` in a clean container (uv 0.14.0), also with `--python 3.8.19`: that commit has a Poetry `pyproject.toml` without a `[project]` table, so uv installs nothing.
- `docker/summarize.py` now prints each criterion with its limit, and says so when there are no runs to check. `docker/run_all.sh` has a longer time limit per problem.

### Fresh clone of this branch (CPU only)
The last test used no GPU: 3 CPU cores, `NVIDIA_VISIBLE_DEVICES=void`.

- Both images build from a fresh clone. The layers with the packages came from the build cache.
- `check_paths.py` and `summarize.py` of the new image, on the 130 saved trajectories of the table above, print the same table as on the day of the GPU run: 9 of 13, 12 of 13, `RESULT: FAIL`.
- The demo needs a GPU. Without one it stops with `Found no NVIDIA driver on your system`, says that there are no runs to check, and ends with `RESULT: FAIL`.
- The image of the current `master` starts and runs also on the CPU, but `scripts/evaluate.py` has a limit of 5 s, and the search alone took 34 s. So it returns without a valid path there.

**What the GPU part rests on**: the planner was not run on a GPU from the final commit. The GPU results come from the images built on 2026-12-29. For the current `master` the fresh clone gives exactly the same image (same ID). For the version of the paper, only a comment in `check_paths.py` and the message for missing runs in `summarize.py` have changed since then; `run_benchmark.py`, `run_all.sh`, `run_demo.sh` and both Dockerfiles are the same.

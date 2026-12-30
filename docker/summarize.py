"""Compare the checked trajectories with the "cppflow - ours" rows of Table I (criterion.txt)."""
import json
import os
import sys

import numpy as np

OUT = os.environ.get("OUT_DIR", "/out")
MESHES = os.environ.get("MESHES", "collision")
# problem: time to valid, initial time, success 2.5 s, rad, m, success 50 s, rad, m
PAPER = {
    "fetch_arm__circle": (1.211, 0.014, 90, 17.39, 0, 100, 14.98, 0),
    "fetch_arm__hello": (1.126, 0.016, 100, 64.46, 0, 100, 62.52, 0),
    "fetch_arm__rot_yz2": (0.535, 0.014, 100, 30.423, 0, 100, 26.758, 0),
    "fetch_arm__s": (0.788, 0.014, 100, 17.18, 0, 100, 15.47, 0),
    "fetch_arm__square": (0.747, 0.014, 100, 21.71, 0, 100, 18.48, 0),
    "fetch__circle": (1.02, 0.011, 100, 20.13, 0.37, 100, 13.28, 0.46),
    "fetch__hello": (1.243, 0.011, 70, 49.74, 2.9, 100, 39.97, 3.49),
    "fetch__rot_yz2": (0.605, 0.011, 100, 28.47, 1.01, 100, 21.8, 1.24),
    "fetch__s": (0.785, 0.011, 100, 22.08, 0.55, 100, 14.14, 0.77),
    "fetch__square": (0.751, 0.011, 100, 19.65, 0.35, 100, 13.97, 0.39),
    "panda__1cube": (0.434, 0.011, 100, 8.075, 0, 100, 7.585, 0),
    "panda__2cubes": (0.484, 0.011, 100, 9.627, 0, 100, 9.031, 0),
    "panda__flappy_bird": (0.63, 0.011, 100, 20.323, 0, 100, 20.323, 0),
}


def column(runs, limit):
    good = [r[limit] for r in runs if r[limit] and r[limit]["ok"]]
    if not good:
        return 0, float("nan"), float("nan")
    return len(good), float(np.mean([g["rad"] for g in good])), float(np.mean([g["m"] for g in good]))


def main():
    names = sys.argv[1:]
    count_a = count_b = 0
    print("problem | t_valid here/paper | t_init here/paper | ok/planner-valid/runs 50s | rad (paper) | m (paper) | "
          "10s: ok rad m | 2.5s: ok rad | min seed diff | peak VRAM MiB | crashes | A B")
    for name in names:
        folder = os.path.join(OUT, name)
        with open(os.path.join(folder, "check.json"), encoding="utf-8") as handle:
            report = json.load(handle)
        apart = report.pop("min_seed_path_difference_rad")
        runs = list(report.values())
        infos = []
        for r in report:
            with open(os.path.join(folder, f"run{r}.json"), encoding="utf-8") as handle:
                infos.append(json.load(handle))
        if not infos:
            print(f"[demo] {name}: NOT met, there are no runs to check (see the error above; the planner needs a GPU)")
            continue
        paper = PAPER[name]
        t_valid = np.median([r["first_valid_s"] if r["first_valid_s"] is not None else np.inf for r in runs])
        t_init = np.median([i["ikflow_s"][0] for i in infos])
        n50, rad, m = column(runs, "50.0")
        n10, rad10, m10 = column(runs, "10.0")
        n2, rad2, _ = column(runs, "2.5")
        claimed = sum(r["50.0"] is not None for r in runs)
        a = n50 >= 0.9 * len(runs)
        limit_m = paper[7] + max(0.2 * paper[7], 0.10 if paper[7] else 1e-9)
        b = rad <= 1.1 * paper[6] and m <= limit_m
        count_a += a
        count_b += b
        print(f"{name} | {t_valid:.2f}/{paper[0]} | {t_init:.3f}/{paper[1]} | {n50}/{claimed}/{len(runs)} | "
              f"{rad:.2f} ({paper[6]}) {100 * (rad / paper[6] - 1):+.0f}% | {m:.2f} ({paper[7]}) | "
              f"{n10} {rad10:.2f} {m10:.2f} | {n2} {rad2:.2f} | {apart if apart is None else round(apart, 3)} | "
              f"{max(i['peak_vram_mib'] for i in infos):.0f} | {sum(bool(i['error']) for i in infos)} | {a} {b}")
        print(f"[demo] {name} A: {n50} of {len(runs)} runs pass the independent check with the {MESHES} meshes within "
              f"50 s (needed: at least 90 %): {'met' if a else 'NOT met'}; the planner itself reports {claimed}")
        print(f"[demo] {name} B: length {rad:.2f} rad (needed: at most {1.1 * paper[6]:.2f}), {m:.2f} m "
              f"(needed: at most {limit_m:.2f}): {'met' if b else 'NOT met'}")
    print(f"[demo] success rate matches on {count_a}/{len(names)}, trajectory length on {count_b}/{len(names)}")
    print(f"[demo] RESULT: {'PASS' if count_a == len(names) and count_b >= len(names) * 11 / 13 else 'FAIL'}")


if __name__ == "__main__":
    main()

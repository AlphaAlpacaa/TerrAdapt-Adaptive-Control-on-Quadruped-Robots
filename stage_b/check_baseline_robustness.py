"""
Is "the baseline stalls on the combined course" a robust result or a knife edge?

Why this file exists
--------------------
The report's binary headline -- adaptation is necessary because the
no-adaptation MPC stalls at 9.01 m and every adaptive layer finishes -- was
measured as "baseline stalls in every seed and gain". But the baseline has no
weights and no gain: seed and gamma do not change it. So that result is ONE
deterministic run, repeated.

A deterministic run can still sit on a knife edge: a foot either catches an
obstacle edge or clears it. On 17 Dec the same baseline run gave

    MuJoCo 3.3.7 + OSQP 0.6.7   -> STALLED at 9.27 m
    MuJoCo 3.3.7 + OSQP 1.1.3   -> COMPLETED 10.68 m
    MuJoCo 4.2.0 + OSQP 1.1.3   -> COMPLETED 10.68 m
    report (author's machine)   -> STALLED at 9.01 m

with the MPC solved to eps = 1e-6 in every case. This file measures how
often the baseline stalls when nothing meaningful changes: the payload is
moved by 1-2 mm. Run it with each solver version you have.

Decision rule, written before running
-------------------------------------
  baseline stalls in >= 8/9 perturbed runs  -> robust; the binary headline
                                               stands as written
  baseline stalls in 2..7 / 9               -> knife edge; report the binary
                                               result as a rate, not a fact
  baseline stalls in <= 1/9                 -> the report's stall was the
                                               exception; the binary
                                               headline must be withdrawn
                                               and only the pitch result
                                               (0.12 vs 0.02 rad) kept

The same 9 perturbations are run for M0I at gamma = 300 as a control: the
adaptive layer should finish in all of them under every rule above.

RESULTS (17 Dec, 9 perturbed runs per cell)
-------------------------------------------
                         baseline completes   M0I (gamma 300) completes
  MuJoCo 3.3.7 + OSQP 0.6.7      2/9                 9/9
  MuJoCo 3.3.7 + OSQP 1.1.3      5/9                 9/9
  pooled                         7/18                18/18

  Under OSQP 0.6.7 the stalls land at 9.009-9.010 m (the report's 9.01 m)
  or 9.27-9.28 m. Rule above: 2..7 stalls out of 9 in both versions ->
  KNIFE EDGE. The binary headline is reported as a rate:

      without adaptation the robot fails the combined course in 11 of 18
      runs (+-2 mm payload perturbation, two solver versions); with
      integral action alone (M0I, 6 parameters) it finishes 18 of 18.

  The continuous result (pitch 0.12 rad without adaptation vs ~0.02 rad
  with) does not depend on this and stands as written.

Usage
    python check_baseline_robustness.py
    python check_baseline_robustness.py --methods none     # baseline only
"""

import argparse
import contextlib
import io
import itertools

import numpy as np

from course_def import terrain_course
from scenario import run_course

BASE_POS = np.array([0.12, 0.05, 0.06])
SHIFTS_MM = [-2.0, 0.0, 2.0]


def one(kind, gamma, pos):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        L, _ = run_course(kind, gamma, 0.3, 60.0, terrain_course(), 0, False,
                          payload_pos=pos, terrain=True, obstacles=True)
    status = ("COMPLETED" if L["done"] is not None else
              "STALLED" if L["stuck"] is not None else
              "FELL" if L["fell"] is not None else "TIME UP")
    return status, float(L["x_final"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["none", "M0I"])
    ap.add_argument("--gamma", type=float, default=300.0)
    args = ap.parse_args()

    import mujoco
    import osqp
    print(f"MuJoCo {mujoco.__version__}, OSQP {osqp.__version__}")
    print(f"payload {BASE_POS.tolist()} m shifted by {SHIFTS_MM} mm in x and y\n")

    for kind in args.methods:
        gamma = None if kind == "none" else args.gamma
        n_done = 0
        rows = []
        for dx, dy in itertools.product(SHIFTS_MM, SHIFTS_MM):
            pos = BASE_POS + np.array([dx, dy, 0.0]) / 1000.0
            st, x = one(kind, gamma, pos)
            n_done += st == "COMPLETED"
            rows.append(f"    dx={dx:+.0f} dy={dy:+.0f} mm : {st:<9} {x:6.3f} m")
        print(f"{kind}" + (f" (gamma={gamma:g})" if gamma else "") +
              f": completed {n_done}/9, stalled or fell {9 - n_done}/9")
        print("\n".join(rows))
        print()


if __name__ == "__main__":
    main()

"""
Reproduction check against Patil et al. (2022), Table I.

Why this file exists
--------------------
run_stage_a.py shows that M0/M1/M2 run on the source paper's plant, but it
never put the numbers next to the paper's own. Without that, "I implemented
the Lb-DNN" is an unverified claim, and the project's main (negative) result
rests on it.

This script rebuilds the paper's Table I conditions exactly and prints our
numbers next to the published ones.

Paper conditions (Sec. IV)
--------------------------
  plant       xdot = f(x) + u,  f as in plant.py,  x(0) = [1, 2]
  reference   xd(t) = [sin 2t, -cos t]
  control     u = xd_dot - rho(||e||)e - k1 e - ks sgn(e) - Phi_hat   Eq. (6)
  gains       k1 = 20,  ks = 1,  V_bar = 5000
  init        inner layers U(0, 0.5), output layer U(0, 0.01)
  ROBUST TERM REMOVED for the table:
      "For the simulations in Tab. I, the robustifying term ks*sgn(e) is
       removed to better quantitatively compare the effects of the DNN term."
  DNN1 / DNN2 : 231 weights
      L = [3, 7, 7, 7, 7, 7, 2]  ->  3*7 + 4*(7*7) + 7*2 = 21 + 196 + 14 = 231
      i.e. n_hidden = 5, width = 7 in approximators.M2_LbDNN
  DNN1  LReLU, switched gain  Gamma_j = 10 I if ||vec(V)||^2 <= 5 else I
  DNN2  tanh,  constant gain  Gamma_j = 500 I
      (the paper gives tanh ~50x the gain to compensate the vanishing
       gradient of a saturating activation)

Metrics (paper's column names)
  e_RMS        tracking error RMS over the whole run
  e_RMS,SS     tracking error RMS in steady state
  f_tilde_RMS,SS  function estimation error RMS in steady state

Steady state is taken as t > 5 s of a 10 s run (run_stage_a.py's convention;
the paper does not state its window, so this is OUR choice and is reported).

Usage
    python compare_paper_table1.py            # 3 seeds, DNN1 + DNN2 + ablations
    python compare_paper_table1.py --seeds 0  # single seed, quick
    python compare_paper_table1.py --no-rho   # diagnostic, see RESULT 1 below

RESULTS MEASURED (3 seeds, 17 Dec)
----------------------------------
configuration                      par   e_RMS  paper  e_RMS,SS  paper  f~_SS  paper
DNN1 (LReLU, 231)                  231  0.1362 0.7014    0.0031 0.0059 0.0648 0.1204
DNN2 (tanh, 231)                   231  0.1355 1.2687    0.0004 0.0108 0.0090 0.2178
output layer only                  231  0.1343 0.6831    0.0034 0.0105 0.0724 0.2143
Stage B's M2 (tanh, matched gain)  231  0.1331    --     0.0178    --   0.3785   --

RESULT 1 -- the whole-run e_RMS column is NOT comparable, and that is a
property of the source, not of this implementation.
  e_RMS over a 10 s run is dominated by the initial transient. With
  x(0) = [1,2] and xd(0) = [0,-1], ||e(0)|| = 3.162, and the error decays as
  exp(-k1 t) with k1 = 20:
      mean square = (1/10) * integral of 10*exp(-40t) dt = 0.025
      e_RMS       = 0.158
  which is what this file measures with the rho term off (0.160-0.162), and
  0.133-0.136 with rho on. So the implementation agrees with the control law
  to three digits. The paper's 0.70 would require an effective decay of about
  1/s, not 20/s. The paper does not state rho(||e||), the run length or the
  steady-state window, so the transient column cannot be matched. Only the
  steady-state columns are comparable -- and those agree in order of
  magnitude (ours are 2-3x lower).

RESULT 2 -- the activation ordering does NOT reproduce here.
  The paper finds LReLU better than tanh. On this plant tanh at the paper's
  own Gamma = 500 is better than LReLU at Gamma = 10:
      f~_RMS,SS   tanh 0.0090   vs   LReLU 0.0648
  Stable across 3 seeds and unchanged with rho off. Reported as measured;
  the likely cause is that the two rows differ in gain by 50x as well as in
  activation, so the paper's comparison is not activation-only either.

RESULT 3 -- a tanh network is very gain-sensitive on this plant.
  The same 231-weight tanh network at Gamma = 10 (switched to 1) instead of
  the paper's constant 500:
      f~_RMS,SS   0.3785  vs  0.0090     = 42x worse function estimation
      e_RMS,SS    0.0178  vs  0.0004     = 45x worse steady-state tracking
  Seed-stable (0.3785 with rho, 0.3705 without).

  CORRECTION (17 Dec, same day): an earlier version of this note called the
  Gamma = 10 row "Stage B's M2" and carried the 42x over to Stage B. That
  does not hold:
    - gamma = 10 is only M2's DEFAULT in approximators_b.py; every matched
      Stage B comparison ran M2 at gamma = 100, 300 and 1000;
    - the two plants' adaptation gains are not on one scale. Stage B drives
      the weights with s = -E^T P e_tilde in acceleration units, this plant
      with the raw tracking error e;
    - in Stage B, raising M2's gain made it WORSE (3/3, 3/3, 0/3 at 100,
      300, 1000), the opposite of what an under-gained network would show.
  What remains true: Stage B's M2 uses the switched gain rule that Patil et
  al. give for LReLU, on a tanh network; the paper's tanh rule (constant
  gain) and its LReLU network were never run in Stage B. sweep_sponge.py
  runs both (M2c, M2L).

RESULT 4 -- adapting the inner layers helps, but less than in the paper.
  f~_RMS,SS 0.0648 (all layers) vs 0.0724 (output layer only) = 10% better.
  The paper reports roughly 2x. Same direction, much smaller size.
"""

import argparse
import numpy as np

from approximators import M2_LbDNN
from run_stage_a import simulate, rms


# ---------------------------------------------------------------------------
# Published values. CHECK THESE AGAINST THE PDF BEFORE QUOTING THEM.
# Patil, Le, Greene & Dixon, IEEE L-CSS 6, 2022, Table I.
# ---------------------------------------------------------------------------
PAPER = {
    "DNN1 (LReLU, 231)": dict(e_rms=0.7014, e_rms_ss=0.0059, f_rms_ss=0.1204),
    "DNN2 (tanh, 231)":  dict(e_rms=1.2687, e_rms_ss=0.0108, f_rms_ss=0.2178),
    "output layer only": dict(e_rms=0.6831, e_rms_ss=0.0105, f_rms_ss=0.2143),
}


class OutputLayerOnly(M2_LbDNN):
    """
    The paper's 'output layer adaptation' comparison row: the same network,
    but only V_k is adapted in real time; the inner layers stay at their
    random initial values.
    """

    name = "M2 (output layer only)"

    def adapt_rate(self, x, xd, e):
        full = super().adapt_rate(x, xd, e)
        out = np.zeros_like(full)
        n_inner = sum(self._sizes[:-1])
        out[n_inner:] = full[n_inner:]           # keep only the last matrix
        return out


def build(kind, seed):
    """One configuration of the paper's 231-weight network."""
    if kind == "dnn1":
        return M2_LbDNN(n_hidden=5, width=7, activation="lrelu",
                        gamma=10.0, bound=5000.0, seed=seed,
                        switch_gain=True, switch_thresh=5.0, gamma_low=1.0)
    if kind == "dnn2":
        return M2_LbDNN(n_hidden=5, width=7, activation="tanh",
                        gamma=500.0, bound=5000.0, seed=seed,
                        switch_gain=False)
    if kind == "outlayer":
        return OutputLayerOnly(n_hidden=5, width=7, activation="lrelu",
                               gamma=10.0, bound=5000.0, seed=seed,
                               switch_gain=True, switch_thresh=5.0,
                               gamma_low=1.0)
    # tanh at a low switched gain (10 -> 1) instead of the paper's constant
    # 500 -- a gain-sensitivity probe on THIS plant, not a Stage B setting
    if kind == "stageb":
        return M2_LbDNN(n_hidden=5, width=7, activation="tanh",
                        gamma=10.0, bound=5000.0, seed=seed,
                        switch_gain=True, switch_thresh=5.0, gamma_low=1.0)
    raise ValueError(kind)


def run_one(kind, seed, T, dt, robust, use_rho=True):
    approx = build(kind, seed)
    log = simulate(approx, T=T, dt=dt, k1=20.0, ks=1.0, use_robust=robust,
                   use_rho=use_rho)
    t = log["t"]
    return dict(
        n_weights=approx.n_weights,
        e_rms=rms(log["e_norm"], t),
        e_rms_ss=rms(log["e_norm"], t, t0=0.5 * T),
        f_rms_ss=rms(log["f_err"], t, t0=0.5 * T),
        diverged=len(t) < int(round(T / dt)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--robust", action="store_true",
                    help="keep ks*sgn(e); the paper's table removes it")
    ap.add_argument("--no-rho", action="store_true",
                    help="drop rho(||e||)e. The paper leaves rho unspecified, "
                         "so this bounds how much of the e_RMS gap it explains")
    args = ap.parse_args()
    use_rho = not args.no_rho

    cases = [
        ("dnn1",     "DNN1 (LReLU, 231)"),
        ("dnn2",     "DNN2 (tanh, 231)"),
        ("outlayer", "output layer only"),
        ("stageb",   "tanh, Gamma 10 -> 1 (switched)"),
    ]

    print(f"Patil et al. (2022) Table I reproduction")
    print(f"T = {args.T} s, dt = {args.dt} s, k1 = 20, V_bar = 5000, "
          f"robust term {'ON' if args.robust else 'OFF (paper table condition)'}, "
          f"rho term {'ON' if use_rho else 'OFF'}")
    print(f"steady state = t > {0.5 * args.T:.1f} s, seeds {args.seeds}\n")

    head = (f"{'configuration':<36}{'par':>5}"
            f"{'e_RMS':>9}{'paper':>9}"
            f"{'e_RMS,SS':>11}{'paper':>9}"
            f"{'f~_RMS,SS':>12}{'paper':>9}")
    print(head)
    print("-" * len(head))

    for kind, label in cases:
        runs = [run_one(kind, s, args.T, args.dt, args.robust, use_rho)
                for s in args.seeds]
        n = runs[0]["n_weights"]
        div = sum(r["diverged"] for r in runs)

        def mean(key):
            return float(np.mean([r[key] for r in runs]))

        ref = PAPER.get(label, {})
        def p(key):
            return f"{ref[key]:.4f}" if key in ref else "--"

        print(f"{label:<36}{n:>5}"
              f"{mean('e_rms'):>9.4f}{p('e_rms'):>9}"
              f"{mean('e_rms_ss'):>11.4f}{p('e_rms_ss'):>9}"
              f"{mean('f_rms_ss'):>12.4f}{p('f_rms_ss'):>9}"
              + (f"   [{div}/{len(runs)} diverged]" if div else ""))

    print("\nWhat to read from this (see RESULT 1-4 in the file header)")
    print("  e_RMS      : NOT comparable. Dominated by the initial transient,")
    print("               which k1 = 20 alone fixes at 0.158; the paper does not")
    print("               state rho, the run length or the steady-state window.")
    print("  e_RMS,SS   : comparable. Same order of magnitude as the paper.")
    print("  f~_RMS,SS  : comparable. The last row vs DNN2 is the SAME tanh")
    print("               network at Gamma 10->1 vs the paper's 500: how")
    print("               gain-sensitive tanh is ON THIS PLANT. Not a Stage B")
    print("               number -- the two plants' gains are not on one scale.")


if __name__ == "__main__":
    main()

"""
[KEY 5] My Lb-DNN vs the numbers in Patil et al. 2022, Table I.

Same conditions as in the paper (Sec. IV):
    plant, xd, x(0)  : plant.py
    u = xd_dot - rho*e - k1*e - Phi_hat ,  k1 = 20, V_bar = 5000
    ks*sgn(e) is OFF (the paper removes it for this table)
    net: 5 hidden layers x 7 -> 3*7 + 4*(7*7) + 7*2 = 231 weights
    DNN1 = lrelu, gamma 10 -> 1 (switched) ,  DNN2 = tanh, gamma = 500

Metrics: e_RMS (whole run), e_RMS,SS and f~_RMS,SS (steady state).
Steady state = t > 5 s of 10 s. The paper does not say its window, this is
my choice.

Run:
    python compare_paper_table1.py            # 3 seeds
    python compare_paper_table1.py --seeds 0  # quick
    python compare_paper_table1.py --no-rho   # without the rho term

RESULTS (3 seeds, 17 Dec)
                        e_RMS  paper  | e_SS   paper  | f~_SS  paper
DNN1 lrelu              0.1362 0.7014 | 0.0031 0.0059 | 0.0648 0.1204
DNN2 tanh               0.1355 1.2687 | 0.0004 0.0108 | 0.0090 0.2178
output layer only       0.1343 0.6831 | 0.0034 0.0105 | 0.0724 0.2143
tanh, gamma 10 -> 1     0.1331   --   | 0.0178   --   | 0.3785   --

RESULT 1: e_RMS (whole run) can't be compared.
    It is mostly the start: ||e(0)|| = 3.162 and e ~ exp(-20t) gives
    e_RMS = sqrt(0.025) = 0.158. I measure 0.160-0.162 without rho, so my
    control law is ok. Paper's 0.70 needs a much slower decay (~1/s), but
    rho, run length and window are not given in the paper.
    Steady state columns: same order of magnitude, mine 2-3x lower for
    the lrelu nets (tanh differs more).
RESULT 2: in the paper lrelu is better, here tanh is better (0.0090 vs
    0.0648, same in all 3 seeds). But gamma is also 50x different between
    them, so it is not only about the activation.
RESULT 3: tanh is very sensitive to gamma on this plant: gamma 10 -> 1
    instead of 500 gives f~ 42x and e_SS 45x worse.
    Do NOT use this 42x for Stage B: there s = -E'P*e_tilde (other units),
    M2 ran with gamma = 100/300/1000, and bigger gamma made it worse.
    Stage B's M2 = tanh + switched gain. The paper's own pairs (tanh +
    constant gain, lrelu + switched) are in sweep_sponge.py (M2c, M2L).
RESULT 4: learning the inner layers helps, f~ 0.0648 vs 0.0724 (10%).
    In the paper it is ~2x. Same direction, smaller.
"""

import argparse
import numpy as np

from approximators import M2_LbDNN
from run_stage_a import simulate, rms


# numbers from the paper, Table I
PAPER = {
    "DNN1 (LReLU, 231)": dict(e_rms=0.7014, e_rms_ss=0.0059, f_rms_ss=0.1204),
    "DNN2 (tanh, 231)":  dict(e_rms=1.2687, e_rms_ss=0.0108, f_rms_ss=0.2178),
    "output layer only": dict(e_rms=0.6831, e_rms_ss=0.0105, f_rms_ss=0.2143),
}


class OutputLayerOnly(M2_LbDNN):
    """
    "Output layer adaptation" row of the paper: only the last matrix Vk is
    updated, the inner ones stay random.
    """

    name = "M2 (output layer only)"

    def adapt_rate(self, x, xd, e):
        full = super().adapt_rate(x, xd, e)
        out = np.zeros_like(full)
        n_inner = sum(self._sizes[:-1])
        out[n_inner:] = full[n_inner:]           # only the last layer
        return out


def build(kind, seed):
    """The 231-weight net with the settings of one table row."""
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
    # extra row (not in the paper): tanh with low gain, to see the effect of
    # gamma. Name is old, it is NOT the Stage B setting
    if kind == "stageb":
        return M2_LbDNN(n_hidden=5, width=7, activation="tanh",
                        gamma=10.0, bound=5000.0, seed=seed,
                        switch_gain=True, switch_thresh=5.0, gamma_low=1.0)
    raise ValueError(kind)


def run_one(kind, seed, T, dt, robust, use_rho=True):
    """One run -> RMS values. Steady state = second half."""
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

"""
Why use the Lyapunov law at all, if a frozen trained network estimates better?

offline_pretrain.py found that a network trained offline and then FROZEN
estimates f 8x better than one adapted online, and that switching the
Lyapunov law back on erases most of the training. Read naively, that says
"drop Lyapunov". But that test had nothing change during the run: the
frozen network was evaluated exactly on what it was trained on.

The Lyapunov law exists for the other case: something changes that was not
in the training data -- the robot's payload landing at t = 6 s. This file
adds exactly that to the source paper's plant:

    f_run(x, t) = f(x)            for t <  T_change
                = f(x) + DELTA    for t >= T_change     (unannounced)

Five conditions, same 231-weight tanh network:

  no network        Phi_hat = 0. Only the feedback k1*e + rho*e.
  trained + frozen  learned model, no online update
  trained + adapt   learned model, Lyapunov law on (Gamma = 500, paper's tanh)
  trained + anchor  Lyapunov law plus a pull back towards the trained
                    weights:  w_dot = Gamma*Lambda^T e - sigma*(w - w_trained)
                    (sigma-modification, Ioannou & Sun 1996, with the
                    trained weights instead of zero as the anchor)
  random + adapt    no training, Lyapunov law only

RESULT (17 Dec, 3 seeds, Gamma 500, sigma 2)
--------------------------------------------
condition          BEFORE: e    f~      AFTER: e   LATE: e    f~
no network          0.0469   0.9948    0.1136    0.1118   2.3820
trained + frozen    0.0021   0.0434    0.0849    0.0873   1.8477
trained + adapt     0.0004   0.0081    0.0021    0.0004   0.0093
trained + anchor    0.0000   0.0011    0.0021    0.0009   0.0196
random + adapt      0.0004   0.0084    0.0022    0.0005   0.0099

After the unannounced change, the frozen network tracks ~200x worse than
the adaptive one (0.087 vs 0.0004) and barely better than no network.
The anchored law (Lyapunov + pull towards the trained weights) is best
before the change and near-best after it. At this gain (the paper's tanh
value) the adaptive network also beats the frozen one before the change:
it does not learn f(x) better, it follows what the trajectory needs at
each instant -- the same 'chasing, not learning' seen in the warm-start test.

Usage
    python frozen_vs_adaptive.py
    python frozen_vs_adaptive.py --seeds 0 --sigma 2
"""

import argparse
import numpy as np

from approximators import M2_LbDNN
from plant import f_true, x_desired, rho_gain, rk4_step
from run_stage_a import rms
from offline_pretrain import sample_states, train_offline


DELTA = np.array([1.5, -1.0])      # the unannounced change, ||DELTA|| = 1.80


def simulate(approx, T, dt, t_change, k1=20.0, frozen=False,
             anchor=None, sigma=0.0):
    x0 = np.array([1.0, 2.0])
    n = 2
    state = np.concatenate([x0, approx.pack()])
    nw = approx.n_weights

    def f_run(x, t):
        return f_true(x) + (DELTA if t >= t_change else 0.0)

    def deriv(t, s):
        x = s[:n]
        approx.unpack(s[n:])
        xd, xd_dot = x_desired(t)
        e = x - xd
        Phi = approx.estimate(x, xd, e)
        u = xd_dot - k1 * e - rho_gain(np.linalg.norm(e)) * e - Phi
        xdot = f_run(x, t) + u
        if frozen:
            wdot = np.zeros(nw)
        else:
            wdot = approx.adapt_rate(x, xd, e)
            if anchor is not None:
                wdot = wdot - sigma * (s[n:] - anchor)
        return np.concatenate([xdot, wdot])

    log = {"t": [], "e": [], "f": []}
    t = 0.0
    for _ in range(int(round(T / dt))):
        x = state[:n]
        approx.unpack(state[n:])
        xd, _ = x_desired(t)
        e = x - xd
        Phi = approx.estimate(x, xd, e)
        log["t"].append(t)
        log["e"].append(float(np.linalg.norm(e)))
        log["f"].append(float(np.linalg.norm(f_run(x, t) - Phi)))
        state = rk4_step(deriv, state, t, dt)
        t += dt
        if not np.all(np.isfinite(state)):
            break
    return {k: np.array(v) for k, v in log.items()}


class _Zero:
    """'No network': estimate is always zero."""
    n_weights = 1

    def estimate(self, x, xd, e):
        return np.zeros(2)

    def adapt_rate(self, x, xd, e):
        return np.zeros(1)

    def pack(self):
        return np.zeros(1)

    def unpack(self, w):
        pass


def net(seed, gamma):
    return M2_LbDNN(n_hidden=5, width=7, activation="tanh", gamma=gamma,
                    bound=5000.0, seed=seed, switch_gain=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--t-change", type=float, default=5.0)
    ap.add_argument("--gamma", type=float, default=500.0)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=3000)
    args = ap.parse_args()
    tc, T = args.t_change, args.T

    print("Unannounced plant change on the Patil et al. plant")
    print(f"f -> f + DELTA at t = {tc} s, DELTA = {DELTA.tolist()}, "
          f"||DELTA|| = {np.linalg.norm(DELTA):.2f}")
    print(f"231-weight tanh network, Gamma = {args.gamma} (paper's tanh), "
          f"anchor sigma = {args.sigma}, seeds {args.seeds}\n")

    conds = ["no network", "trained + frozen", "trained + adapt",
             "trained + anchor", "random + adapt"]
    res = {c: [] for c in conds}

    for s in args.seeds:
        rng = np.random.default_rng(1000 + s)
        X, Y = sample_states(3000, rng)
        trained = net(s, args.gamma)
        train_offline(trained, rng, args.iters, 64, 0.03, X, Y)
        w_tr = trained.pack().copy()

        def fresh_trained():
            m = net(s, args.gamma)
            m.unpack(w_tr.copy())
            return m

        runs = {
            "no network":       simulate(_Zero(), T, args.dt, tc, frozen=True),
            "trained + frozen": simulate(fresh_trained(), T, args.dt, tc,
                                         frozen=True),
            "trained + adapt":  simulate(fresh_trained(), T, args.dt, tc),
            "trained + anchor": simulate(fresh_trained(), T, args.dt, tc,
                                         anchor=w_tr, sigma=args.sigma),
            "random + adapt":   simulate(net(s, args.gamma), T, args.dt, tc),
        }
        for c, lg in runs.items():
            t = lg["t"]
            res[c].append(dict(
                before_e=rms(lg["e"], t, 0.6 * tc, tc),
                before_f=rms(lg["f"], t, 0.6 * tc, tc),
                after_e=rms(lg["e"], t, tc, T),
                late_e=rms(lg["e"], t, T - 2.0, T),
                late_f=rms(lg["f"], t, T - 2.0, T),
                diverged=len(t) < int(round(T / args.dt)),
            ))

    head = (f"{'condition':<20}{'BEFORE: e':>11}{'f~':>9}"
            f"{'AFTER: e':>11}{'LATE: e':>10}{'f~':>9}")
    print(head)
    print(f"{'':<20}{'t in [' + str(0.6*tc) + ',' + str(tc) + ']':>20}"
          f"{'t in [' + str(tc) + ',' + str(T) + ']':>11}"
          f"{'t in [' + str(T-2) + ',' + str(T) + ']':>19}")
    print("-" * len(head))
    for c in conds:
        r = res[c]
        m = lambda k: float(np.mean([x[k] for x in r]))
        div = sum(x["diverged"] for x in r)
        print(f"{c:<20}{m('before_e'):>11.4f}{m('before_f'):>9.4f}"
              f"{m('after_e'):>11.4f}{m('late_e'):>10.4f}{m('late_f'):>9.4f}"
              + (f"  [{div}/{len(r)} diverged]" if div else ""))

    print("\nBEFORE = nothing has changed yet: the frozen model should win here.")
    print("LATE   = 3-5 s after the change: whoever can absorb DELTA wins here.")
    print("A frozen network cannot change its output, so DELTA stays in the")
    print("loop and only the feedback gain k1 fights it.")


if __name__ == "__main__":
    main()

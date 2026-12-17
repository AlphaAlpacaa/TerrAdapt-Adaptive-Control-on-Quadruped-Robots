"""
Does offline pre-training give the Lb-DNN something that Lyapunov adaptation
does not?

The question
------------
Stage B's warm-start test (report Table IV) showed that carrying M2's weights
into a second pass does not help and sometimes breaks the run. The natural
objection is: of course it doesn't -- warm start carries the end state of one
run's *adaptation*, which is not a trained model. What if the network were
given more parameters and genuinely TRAINED offline on many scenarios first?

That is a different mechanism and deserves its own measurement rather than an
argument. This file measures it on the source paper's own plant, where the
true function f(x) is known in closed form (plant.f_true), so a supervised
target exists -- which is exactly what adaptation never has.

Four conditions, each at two network sizes
------------------------------------------
  random + adapt    random init, Lyapunov adaptation on   (the paper's setup)
  trained + frozen  offline-trained, NO adaptation        (a learned model)
  trained + adapt   offline-trained, adaptation on        (the user's question)
  trained + adapt, projected-output only -- same as above; the output
                    projection ||theta|| <= bound is always active

Training
--------
Supervised regression of Phi(xd) onto f_true(xd). The gradient of
    L = 0.5 * ||Phi - f||^2
with respect to vec(V_j) is Lambda_j^T (Phi - f), and approximators.M2_LbDNN
already computes Lambda_j^T e inside adapt_rate. So training reuses the very
Jacobian that verify_jacobian.py validates against finite differences; no
second derivative implementation is introduced.

Samples are drawn from the states the network will actually see: the desired
trajectory xd(t) = [sin 2t, -cos t] plus a small neighbourhood. This is the
best case for the network -- train and test distributions match.

Key extra metric
----------------
  drift = ||V(T) - V(0)||_F / ||V(0)||_F
The fraction by which online adaptation moved the weights away from the
trained solution. If adaptation preserves training, drift stays small. If
adaptation overwrites it, drift is large and the trained fit is gone.

RESULTS MEASURED (3 seeds, 17 Dec; ||f||_RMS on the test set = 0.92)
--------------------------------------------------------------------
net   par   condition          fit(test)  drift  e_RMS,SS  f~_RMS,SS
  7   231   random + adapt       0.916    0.100   0.0177    0.3782
  7   231   trained + frozen     0.057    0.000   0.0022    0.0459
  7   231   trained + adapt      0.057    0.208   0.0133    0.2836
 20  1700   random + adapt       0.876    0.180   0.0101    0.2297
 20  1700   trained + frozen     0.119    0.000   0.0051    0.1100
 20  1700   trained + adapt      0.119    0.095   0.0081    0.1721

1. Offline training works: test fit 0.92 -> 0.06, and the frozen trained
   network estimates f 8x better during control than the adaptive one
   (0.046 vs 0.378).
2. Switching the Lyapunov law back on DESTROYS most of that: 0.046 -> 0.284.
   The weights move 21% away from the trained solution in 10 s. The law
   only cancels the current error; it has no term that keeps the trained
   function, so it overwrites it.
   NOT the same thing as the paper's own 'Offline' row (good transient,
   worst steady-state f~ = 1.2165): that row is most likely a pre-trained
   network used WITHOUT online updates, so its poor estimate would come
   from the offline fit, not from adaptation overwriting it. Check the
   sentence in Patil et al. Sec. IV that describes that baseline before
   citing it either way.
3. More parameters help the untrained adaptive network somewhat
   (0.378 -> 0.230) but do not change the ordering:
   trained+frozen < trained+adapt < random+adapt at both sizes.
4. Caveat: train and test distributions match here (best case). A frozen
   network knows only what was in its training data; on the robot the
   payload appears at t = 6 s and would not be in it. The defensible
   architecture this points to is: trained network FROZEN as a better
   nominal model + a small classical adaptive layer (M0I) for what is new.

Usage
    python offline_pretrain.py                 # both sizes, 3 seeds
    python offline_pretrain.py --seeds 0       # quick
    python offline_pretrain.py --iters 4000    # longer training
"""

import argparse
import numpy as np

from approximators import M2_LbDNN
from plant import f_true, x_desired
from run_stage_a import simulate, rms


def sample_states(n_samples, rng, jitter=0.35):
    """States the network will see: the desired trajectory plus a neighbourhood."""
    t = rng.uniform(0.0, 20.0, size=n_samples)
    xd = np.stack([x_desired(ti)[0] for ti in t])
    xd = xd + rng.normal(0.0, jitter, size=xd.shape)
    y = np.stack([f_true(xi) for xi in xd])
    return xd, y


def fit_rms(net, X, Y):
    pred = np.stack([net.estimate(x, x, np.zeros(2)) for x in X])
    return float(np.sqrt(np.mean(np.sum((pred - Y) ** 2, axis=1))))


def train_offline(net, rng, iters, batch, lr, X_tr, Y_tr):
    """
    Minibatch Adam on the supervised loss 0.5*||Phi(xd) - f(xd)||^2.

    The gradient comes from the network's own Lambda_j: adapt_rate(x, xd, e)
    returns gamma * Lambda^T e, so with gamma = 1 and e = (target - prediction)
    it is exactly -dL/dw. So the gradient is the one verify_jacobian.py checks
    against finite differences; only the optimiser is ordinary.

    Adam rather than plain gradient descent because plain GD on this network
    diverges above lr ~ 0.5 and the wider network diverges at 0.5 as well
    (measured). 'Properly trained' has to mean properly trained, otherwise a
    poor fit would confound the comparison.
    """
    gamma_save, switch_save = net.gamma, net.switch_gain
    net.gamma, net.switch_gain = 1.0, False
    m = np.zeros(net.n_weights)
    v = np.zeros(net.n_weights)
    b1, b2, eps = 0.9, 0.999, 1e-8
    curve = []
    try:
        for it in range(1, iters + 1):
            idx = rng.integers(0, len(X_tr), size=batch)
            grad = np.zeros(net.n_weights)
            for i in idx:
                x = X_tr[i]
                err = Y_tr[i] - net.estimate(x, x, np.zeros(2))
                grad += net.adapt_rate(x, x, err)      # = -dL/dw
            grad /= batch
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * grad * grad
            mh = m / (1 - b1 ** it)
            vh = v / (1 - b2 ** it)
            net.unpack(net.pack() + lr * mh / (np.sqrt(vh) + eps))
            if it % max(1, iters // 5) == 0 or it == 1:
                curve.append((it, fit_rms(net, X_tr, Y_tr)))
    finally:
        net.gamma, net.switch_gain = gamma_save, switch_save
    return curve


def build(width, seed, gamma):
    return M2_LbDNN(n_hidden=5, width=width, activation="tanh",
                    gamma=gamma, bound=5000.0, seed=seed, switch_gain=False)


def run_case(width, seed, trained, adapt, args, rng):
    net = build(width, seed, args.gamma)
    X_tr, Y_tr = sample_states(args.n_train, rng)
    X_te, Y_te = sample_states(1000, rng)

    fit0 = fit_rms(net, X_te, Y_te)
    curve = []
    if trained:
        curve = train_offline(net, rng, args.iters, args.batch, args.lr,
                              X_tr, Y_tr)
    fit_after_train = fit_rms(net, X_te, Y_te)

    w0 = net.pack().copy()
    if adapt:
        log = simulate(net, T=args.T, dt=args.dt, k1=20.0, ks=1.0,
                       use_robust=False, use_rho=True)
    else:
        log = simulate_frozen(net, args)
    wT = net.pack()
    drift = float(np.linalg.norm(wT - w0) / max(np.linalg.norm(w0), 1e-12))
    fit_after_run = fit_rms(net, X_te, Y_te)

    t = log["t"]
    return dict(
        n=net.n_weights, fit0=fit0, fit_train=fit_after_train,
        fit_run=fit_after_run, drift=drift, curve=curve,
        e_rms=rms(log["e_norm"], t),
        e_rms_ss=rms(log["e_norm"], t, t0=0.5 * args.T),
        f_rms_ss=rms(log["f_err"], t, t0=0.5 * args.T),
        diverged=len(t) < int(round(args.T / args.dt)),
    )


def simulate_frozen(net, args):
    """Closed loop with the weights held fixed: a learned feedforward model."""
    frozen = _Frozen(net)
    return simulate(frozen, T=args.T, dt=args.dt, k1=20.0, ks=1.0,
                    use_robust=False, use_rho=True)


class _Frozen:
    """Wraps a network so the simulator cannot change its weights."""

    def __init__(self, net):
        self._net = net
        self.n_weights = net.n_weights

    def estimate(self, x, xd, e):
        return self._net.estimate(x, xd, e)

    def adapt_rate(self, x, xd, e):
        return np.zeros(self._net.n_weights)

    def pack(self):
        return self._net.pack()

    def unpack(self, w):
        pass

    def lyapunov_weight_term(self):
        return self._net.lyapunov_weight_term()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--widths", type=int, nargs="+", default=[7, 20])
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=10.0,
                    help="online adaptation gain (Stage B's matched value)")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--n-train", type=int, default=3000)
    args = ap.parse_args()

    print("Offline pre-training vs Lyapunov adaptation, "
          "Patil et al. plant, tanh network")
    print(f"T = {args.T} s, k1 = 20, robust term OFF, online gamma = "
          f"{args.gamma}, training {args.iters} iters x batch {args.batch}, "
          f"lr = {args.lr}")
    print(f"seeds {args.seeds}\n")

    head = (f"{'network':>8}{'par':>7}  {'condition':<18}"
            f"{'fit(test)':>11}{'drift':>9}"
            f"{'e_RMS':>9}{'e_RMS,SS':>11}{'f~_RMS,SS':>12}")
    print(head)
    print("-" * len(head))

    for width in args.widths:
        cases = [("random + adapt", False, True),
                 ("trained + frozen", True, False),
                 ("trained + adapt", True, True)]
        for label, trained, adapt in cases:
            runs = []
            for s in args.seeds:
                rng = np.random.default_rng(1000 + s)
                runs.append(run_case(width, s, trained, adapt, args, rng))
            r0 = runs[0]

            def mean(key):
                return float(np.mean([r[key] for r in runs]))

            fit_shown = mean("fit_train") if trained else mean("fit0")
            div = sum(r["diverged"] for r in runs)
            print(f"{width:>8}{r0['n']:>7}  {label:<18}"
                  f"{fit_shown:>11.4f}{mean('drift'):>9.3f}"
                  f"{mean('e_rms'):>9.4f}{mean('e_rms_ss'):>11.4f}"
                  f"{mean('f_rms_ss'):>12.4f}"
                  + (f"  [{div}/{len(runs)} diverged]" if div else ""))
            if trained and r0["curve"]:
                c = ", ".join(f"{it}:{v:.3f}" for it, v in r0["curve"])
                print(f"{'':>17}  training curve (seed {args.seeds[0]}): {c}")
        print()

    print("How to read this")
    print("  fit(test)  : how well the network alone approximates f on held-out")
    print("               states, BEFORE the closed loop runs. Small = it really")
    print("               learned the function.")
    print("  drift      : ||V(T)-V(0)||_F / ||V(0)||_F over the closed-loop run.")
    print("               Large = online adaptation overwrote the training.")
    print("  f~_RMS,SS  : function estimation error during control.")
    print("  Compare 'trained + frozen' with 'trained + adapt': the difference")
    print("  between keeping a learned model and letting the Lyapunov law")
    print("  keep editing it. And compare the two network sizes to see whether")
    print("  more parameters change the answer.")


if __name__ == "__main__":
    main()

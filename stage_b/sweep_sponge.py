"""
Soft (foam) ground -- the scenario this project's thesis points at.

Question
--------
The project's answer so far: a universal approximator becomes necessary when
the disturbance's structure cannot be written down. Every disturbance
studied could be written (integral action for the payload, gait phase for the
pendulum). On foam the force a foot actually gets depends on how deep and how
fast it has sunk -- neither constant, nor proportional to ||e||, nor locked to
the gait phase. If a classical structure fails to represent it, this is where
it shows. Sombolestan & Nguyen (T-RO 2024, Sec. VII-A2) walk the A1 on double
foam: the non-adaptive controller collapses, theirs does not.

Design (second version, 17 Dec evening -- see make_sponge_model.py for why
the first version was discarded)
  scene     scene_sponge.xml: 8 cm foam over the whole course, robot starts
            standing on it. Two arms, identical except for compliance:
              RIGID : the pad with the foot's own contact parameters
              SOFT  : graded foam, softness level chosen by --calibrate
  payload   3 kg at t = 4 s, front-left diagonal (--side right mirrors it,
            --mass changes it). 3 kg keeps the torque headroom; 5 kg on
            foam pushed the joints to their limit.
  layers    none, M0I, M0, M0F, M1, M2 (as in the report), plus
              M2c : M2 with the constant gain Patil et al. use for tanh
              M2L : LReLU network at the paper's own LReLU gain (10 -> 1).
                    At the matched gamma 300 it diverges even on rigid
                    ground (measured 17 Dec), so the matched gain is not a
                    meaningful setting for it.
  gain      gamma = 300 for every layer except M2L (matched, as in the report)
  seeds     0-4 for M1, M2, M2c, M2L. none, M0I, M0, M0F do not depend on
            the seed (verified: identical results), so they run once.
  window    t >= 8 s to the end of the run (payload on, adaptation settled)
  metrics   mean |pitch|, roll std, mean trunk height, fraction of time a
            joint is at the 33.5 Nm limit (tau_sat), outcome OK/FELL/STALLED

CALIBRATION (baseline only, written before any adaptive layer runs)
  Levels 0.03, 0.05, 0.08, 0.12 (solref timeconst; larger = softer).
  A level is VALID if the baseline
    (i)  has a joint at the torque limit at most 20 % of the time
         -- the robot can physically cope, so failure means the controller
    (ii) and is clearly disturbed: |pitch| at least 1.5x its rigid value,
         or it falls / stalls.
  The main grid runs the two mildest valid levels.

DECISION RULE (written before the main grid)
  A run is USABLE if it ends OK (no fall, no stall). tau_sat is reported but
  does not exclude a run: the torque gate belongs to calibration, where it
  checks with the BASELINE that the foam is physically walkable.
  [Changed after a 2-seed smoke test, before the main grid: on foam 0.05 the
  baseline used the joint limit 10 % of the time but M0I and M2 40-50 % --
  the adaptive layers themselves drive the joints to the limit while
  correcting pitch, and then fall in roll. Excluding them would blame the
  robot for a controller's failure.]  K = {M0I, M0, M0F},
  U = {M1, M2, M2c, M2L}. Per soft level and per seed s:
    (a) u's soft run is usable
    (b) u's soft roll std AND |pitch| are below the best usable classical
        layer's
    (c) u's compliance penalty (soft roll std - rigid roll std) is below
        the smallest classical penalty
  R1  u WINS on foam if (a)-(c) hold in >= 4 of 5 seeds AND its mean soft
      roll std is below the best classical value by more than 2 standard
      errors of its own seed-to-seed spread (noise floor -- the first
      version showed a 2/3 "win" that was seed noise, 4/10 over 10 seeds).
  R2  NECESSARY if, in addition, no classical layer's soft run is usable.
  R3  otherwise classical structure suffices on this foam -- unless no
      layer at all is usable, which is reported as such.
  Also reported: is adaptation needed (baseline vs best adaptive layer)?

Usage
    python make_sponge_model.py                    # once
    python sweep_sponge.py --calibrate --jobs 4    # baseline only, 5 runs
    python sweep_sponge.py --soft 0.05 0.08 --jobs 4
    python sweep_sponge.py --soft 0.05 --side right --jobs 4
"""

import argparse
import contextlib
import csv
import io
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from make_course_model import find_model_dir
from make_sponge_model import SCENE_DST, RIGID, soft_params, hook_for
from scenario import run_course, RESULTS_ROOT

T_RUN = 32.0
T_PAYLOAD = 4.0
T_WINDOW = 8.0
VX = 0.3
GAMMA = 300.0
TAU_LIMIT = 33.4
TAU_SAT_MAX = 0.20
LEVELS = [0.03, 0.05, 0.08, 0.12]

# layer: (approximator kind, extra kwargs, gain or None for the matched GAMMA)
LAYERS = {
    "none": ("none", None, None),
    "M0I":  ("M0I", None, None),
    "M0":   ("M0", None, None),
    "M0F":  ("M0F", None, None),
    "M1":   ("M1", None, None),
    "M2":   ("M2", None, None),                                  # report
    "M2c":  ("M2", {"switch_gain": False}, None),                # paper tanh
    "M2L":  ("M2", {"activation": "lrelu"}, 10.0),               # paper LReLU
}
CLASSICAL = ["M0I", "M0", "M0F"]
UNIVERSAL = ["M1", "M2", "M2c", "M2L"]
SEEDLESS = {"none", "M0I", "M0", "M0F"}


def payload_pos(side):
    return np.array([0.12, 0.06 if side == "left" else -0.06, 0.06])


def run(layer, seed, tc, mass, side, gamma=GAMMA):
    """One run. tc <= 0.02 is the rigid arm."""
    kind, akw, g_own = LAYERS[layer]
    g = None if kind == "none" else (g_own if g_own is not None else gamma)
    course = [(T_PAYLOAD, "payload", max(float(mass), 1e-3),
               f"PAYLOAD {mass:g} kg ({side} diagonal)")]
    with contextlib.redirect_stdout(io.StringIO()):
        L, _ = run_course(kind, g, VX, T_RUN, course, seed, False,
                          payload_pos=payload_pos(side),
                          scene=find_model_dir() / SCENE_DST,
                          model_hook=hook_for(soft_params(tc)),
                          approx_kw=akw)
    return summarise(L)


def summarise(L):
    status = ("FELL" if L["fell"] is not None else
              "STALLED" if L["stuck"] is not None else "OK")
    t = L["t"]
    w = t >= T_WINDOW
    def f(key, fn):
        return float(fn(L[key][w])) if w.sum() > 20 else float("nan")
    out = dict(status=status, x=float(L["x_final"]), t_end=float(t[-1]),
               pitch=f("pitch", lambda a: np.mean(np.abs(a))),
               roll=f("roll", np.std),
               z=f("z", np.mean),
               pred=f("pred_err", np.mean),
               tau_sat=f("tau_max", lambda a: np.mean(a > TAU_LIMIT)))
    out["usable"] = bool(status == "OK")
    return out


def _work(job):
    layer, seed, tc, mass, side, gamma = job
    return (layer, tc, seed), run(layer, seed, tc, mass, side, gamma)


def run_jobs(jobs, n_proc):
    res = {}
    t0 = time.time()
    if n_proc > 1:
        with Pool(n_proc) as pool:
            for k, r in pool.imap_unordered(_work, jobs):
                res[k] = r
                _progress(k, r, len(res), len(jobs), t0)
    else:
        for j in jobs:
            k, r = _work(j)
            res[k] = r
            _progress(k, r, len(res), len(jobs), t0)
    return res


def _progress(k, r, i, n, t0):
    layer, tc, seed = k
    arm = "rigid" if tc <= 0.02 else f"soft {tc:.2f}"
    print(f"  [{i:3d}/{n}] {layer:<4} {arm:<9} s{seed}  {fmt(r)}  "
          f"({time.time() - t0:5.0f} s)", flush=True)


def fmt(r):
    return (f"{r['status']:<7} |pitch| {r['pitch']:.4f}  roll std "
            f"{r['roll']:.4f}  z {r['z']:.3f}  tau_sat {r['tau_sat']:.2f}")


# ---------------------------------------------------------------------------
def calibrate(mass, side, n_proc):
    print("CALIBRATION -- baseline only (rules in the file header)\n")
    tcs = [0.02] + LEVELS
    res = run_jobs([("none", 0, tc, mass, side, GAMMA) for tc in tcs], n_proc)
    rigid = res[("none", 0.02, 0)]
    print(f"\n{'level':<8}{'outcome':<9}{'|pitch|':>9}{'x rigid':>9}"
          f"{'z':>8}{'tau_sat':>9}   valid?")
    valid = []
    for tc in tcs:
        r = res[("none", tc, 0)]
        ratio = r["pitch"] / rigid["pitch"] if r["pitch"] == r["pitch"] else float("nan")
        disturbed = r["status"] != "OK" or ratio >= 1.5
        ok = tc > 0.02 and r["tau_sat"] <= TAU_SAT_MAX and disturbed
        if r["status"] != "OK" and not (r["tau_sat"] <= TAU_SAT_MAX):
            ok = False
        name = "rigid" if tc <= 0.02 else f"{tc:.2f}"
        print(f"{name:<8}{r['status']:<9}{r['pitch']:>9.4f}{ratio:>9.2f}"
              f"{r['z']:>8.3f}{r['tau_sat']:>9.2f}   "
              + ("-" if tc <= 0.02 else "VALID" if ok else "no"))
        if ok:
            valid.append(tc)
    chosen = valid[:2]
    if not chosen:
        print("\nno valid level: the foam either does not disturb the baseline "
              "or pushes it to the torque limit.")
        return None
    print(f"\n-> main grid levels: {chosen}")
    return chosen


# ---------------------------------------------------------------------------
def main_grid(levels, mass, side, seeds, layers, gamma, n_proc):
    tcs = [0.02] + list(levels)
    jobs = []
    for layer in layers:
        for tc in tcs:
            for s in ([0] if layer in SEEDLESS else seeds):
                jobs.append((layer, s, tc, mass, side, gamma))
    print(f"MAIN GRID  {len(jobs)} runs: mass {mass:g} kg ({side}), levels "
          f"{levels}, gamma {gamma:g}, seeds {seeds}, {n_proc} process(es)\n")
    return run_jobs(jobs, n_proc)


def get(res, layer, tc, s):
    return res[(layer, tc, 0 if layer in SEEDLESS else s)]


def decide(res, levels, seeds, layers):
    K = [k for k in CLASSICAL if k in layers]
    U = [u for u in UNIVERSAL if u in layers]
    for tc in levels:
        print("\n" + "=" * 86)
        print(f"FOAM {tc:.2f}   (mean over seeds; usable = ended without "
              f"falling or stalling)")
        print("=" * 86)
        print(f"{'layer':<6}{'rigid |p|':>10}{'roll':>8}{'soft |p|':>10}"
              f"{'roll':>8}{'z':>7}{'tau_sat':>9}{'usable':>9}{'dr':>9}")
        for L in layers:
            ss = [0] if L in SEEDLESS else seeds
            def m(t, key):
                return float(np.nanmean([get(res, L, t, s)[key] for s in ss]))
            us = sum(get(res, L, tc, s)["usable"] for s in ss)
            print(f"{L:<6}{m(0.02, 'pitch'):>10.4f}{m(0.02, 'roll'):>8.4f}"
                  f"{m(tc, 'pitch'):>10.4f}{m(tc, 'roll'):>8.4f}{m(tc, 'z'):>7.3f}"
                  f"{m(tc, 'tau_sat'):>9.2f}{f'{us}/{len(ss)}':>9}"
                  f"{m(tc, 'roll') - m(0.02, 'roll'):>+9.4f}")

        kv = [k for k in K if get(res, k, tc, 0)["usable"]]
        print(f"\n  usable classical layers on foam: {kv if kv else 'none'}")
        if kv:
            rk = min(get(res, k, tc, 0)["roll"] for k in kv)
            pk = min(get(res, k, tc, 0)["pitch"] for k in kv)
            drk = min(get(res, k, tc, 0)["roll"] - get(res, k, 0.02, 0)["roll"]
                      for k in kv)
        winners = []
        for u in U:
            n_ok, rolls = 0, []
            for s in seeds:
                ru, rr = get(res, u, tc, s), get(res, u, 0.02, s)
                if not ru["usable"]:
                    continue
                rolls.append(ru["roll"])
                if not kv:
                    n_ok += 1
                    continue
                b = ru["roll"] < rk and ru["pitch"] < pk
                c = (ru["roll"] - rr["roll"]) < drk
                n_ok += bool(b and c)
            noise = True
            if kv and len(rolls) >= 2:
                se = np.std(rolls, ddof=1) / np.sqrt(len(rolls))
                noise = (rk - np.mean(rolls)) > 2 * se
            elif kv:
                noise = False
            print(f"  {u:<4}: (a)(b)(c) in {n_ok}/{len(seeds)} seeds, "
                  f"noise floor {'passed' if noise else 'not passed'}")
            if n_ok >= 4 and noise:
                winners.append(u)
        if winners and not kv:
            print(f"\n  R2: {winners} cope with the foam and no classical layer "
                  f"does -> a universal approximator is NECESSARY here")
        elif winners:
            print(f"\n  R1: {winners} WIN on this foam (beyond seed noise)")
        elif kv:
            print("\n  R3: no universal approximator meets R1 -> classical "
                  "structure suffices on this foam")
        else:
            print("\n  no layer at all is usable on this foam")

        b = get(res, "none", tc, 0) if "none" in layers else None
        if b is not None and kv:
            best = min(get(res, k, tc, 0)["pitch"] for k in kv)
            print(f"  adaptation needed? baseline {b['status']}, |pitch| "
                  f"{b['pitch']:.4f}  vs best classical {best:.4f}")


def save(res, odir, setup):
    odir.mkdir(parents=True, exist_ok=True)
    keys = sorted(next(iter(res.values())).keys())
    with open(odir / "grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer", "timeconst", "seed"] + keys)
        for (L, tc, s), r in sorted(res.items()):
            w.writerow([L, tc, s] + [r[k] for k in keys])
    (odir / "setup.json").write_text(json.dumps(setup, indent=1),
                                     encoding="utf-8")
    print(f"\nwritten: {odir / 'grid.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--soft", type=float, nargs="+", default=[0.05, 0.08],
                    help="foam levels (solref timeconst) for the main grid")
    ap.add_argument("--mass", type=float, default=3.0)
    ap.add_argument("--side", choices=["left", "right"], default="left")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--layers", nargs="+", default=list(LAYERS))
    ap.add_argument("--gamma", type=float, default=GAMMA,
                    help="matched gain (registered: 300); other values are "
                         "exploratory and are labelled so")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel processes (e.g. your CPU core count)")
    a = ap.parse_args()

    import mujoco
    import osqp
    print(f"MuJoCo {mujoco.__version__}, OSQP {osqp.__version__}\n")
    if a.gamma != GAMMA:
        print(f"!! EXPLORATORY gain {a.gamma:g} -- not the registered 300\n")

    if a.calibrate:
        chosen = calibrate(a.mass, a.side, a.jobs)
        if chosen:
            print(f"next: python sweep_sponge.py --soft "
                  + " ".join(f"{c:.2f}" for c in chosen)
                  + f" --jobs {a.jobs}"
                  + (f" --side {a.side}" if a.side != "left" else ""))
        return

    t0 = time.time()
    res = main_grid(a.soft, a.mass, a.side, a.seeds, a.layers, a.gamma, a.jobs)
    decide(res, a.soft, a.seeds, a.layers)
    label = (f"sponge2_m{a.mass:g}_{a.side}_"
             + "-".join(f"{c:.2f}" for c in a.soft)
             + (f"_g{a.gamma:g}" if a.gamma != GAMMA else ""))
    import mujoco
    import osqp
    save(res, Path(__file__).resolve().parent / RESULTS_ROOT / label,
         dict(version=2, mass=a.mass, side=a.side, levels=a.soft,
              seeds=a.seeds, gamma=a.gamma, T=T_RUN, window=T_WINDOW,
              tau_sat_max=TAU_SAT_MAX, mujoco=mujoco.__version__,
              osqp=osqp.__version__, minutes=round((time.time() - t0) / 60, 1)))


if __name__ == "__main__":
    main()

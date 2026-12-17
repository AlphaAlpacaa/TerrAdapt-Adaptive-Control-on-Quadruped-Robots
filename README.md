# TerrAdapt

### When Does Adaptive Control Need a Universal Function Approximator?
*A structure-versus-capacity study on a quadruped robot — KOM 521E Term Project, Istanbul Technical University*

<p align="center">
  <img src="media/terradapt_demo.gif" alt="Unitree A1 walking over the combined course with the adaptive MPC" width="720">
</p>

📄 **Report:** [`stage_b/report/terradapt_report.pdf`](stage_b/report/terradapt_report.pdf)

---

## Overview

Classical adaptive control needs the designer to know the **structure** of the
uncertainty. Neural-network adaptive control drops that requirement but needs
many more parameters. This project measures **when that cost pays off**.

Two papers are the starting point:

- **Sombolestan & Nguyen**, *IEEE T-RO* 40 (2024): adaptive-force-based MPC
  with an L1-type adaptive law for legged locomotion over uneven terrain.
- **Patil, Le, Greene & Dixon**, *IEEE L-CSS* 6 (2022): a Lyapunov-based deep
  neural network (Lb-DNN) whose inner and outer weights are updated by
  Lyapunov-derived laws, with no backpropagation.

I implemented a convex single-rigid-body MPC with an L1-type state predictor on
a simulated **Unitree A1** in **MuJoCo**. Inside that one architecture I
compared **five adaptive layers with 6 to 390 parameters**. All of them use
matched adaptation gains and three random seeds, and every hypothesis test had
its decision rule written before the experiment ran. Every layer keeps the
Lyapunov stability argument of the L1 structure. Eight verification tests
passed, including V̇ ≤ 0 for every layer.

### Key findings

- **Adaptation is necessary.** Without it the robot stalls at 9.01 m and never
  finishes the combined course.
- At a well-chosen gain, **no scenario separated the methods** by success or
  failure.
- **Better estimation ≠ better control.** The best estimator was not the best
  controller.
- Almost all of the measurable benefit came from two classical ingredients:
  **integral action** (6 parameters) and **gait-phase knowledge** (12 parameters).
- A phase-aware classical regressor (M0F, 24 parameters) **beat the
  208-parameter Lb-DNN** on a swinging payload.
- The classical regressor's real advantage is **tolerance to gain mis-tuning**:
  it has the widest gain window.

> **Answer:** a universal function approximator becomes necessary when the
> structure of the disturbance *cannot be written down*. For the disturbances
> studied here (unknown payload, gait-induced leg dynamics, phase-locked
> pendulum) it could.

---

## Adaptive layers compared

| Layer | Form of θ̂ | Params | µs / step | % of 2 ms |
|---|---|---:|---:|---:|
| `none` | no adaptation (baseline MPC) | 0 | – | – |
| `M0I` | β̂ (pure integral action) | 6 | 191 | 9.5 |
| `M0` | α̂‖e‖ + β̂ (Sombolestan & Nguyen) | 12 | 213 | 10.7 |
| `M0F` | M0 + ĉ sin φ + d̂ cos φ (phase-aware) | 24 | 235 | 11.7 |
| `M1` | RBF, 64 Gaussians + bias | 390 | 278 | 13.9 |
| `M2` | Lb-DNN, 2×8 tanh (Patil et al.) | 208 | 522 | 26.1 |

### The ladder: what each step actually solves

| Step | Combined course (9 runs) | Terrain \|θₚ\| | What it solves |
|---|:---:|:---:|---|
| baseline | stalls at 9.01 m | 0.1219 | nothing (the MPC has no integral action) |
| M0I (6) | 6/9 | 0.0200 | **constant disturbance**: pitch 6× better, course completed |
| M0 (12) | **9/9** | 0.0200 | **widens the gain window** upward |
| M0F (24) | 4/9 | **0.0190** | **phase-locked disturbance**: best pitch, narrow window |
| M1 (390) | 5/9 | 0.0231 | best estimator on obstacles; nothing beyond M0 on the pendulum |
| M2 (208) | 6/9 | 0.0253 | what M0F solves, but with 208 parameters; seed-sensitive |

---

## Repository structure

Two stages with different jobs:

- **`stage_a/` — reproduction and validation on the source paper's own plant.**
  No robot, no MuJoCo, pure NumPy. Its job is to show that the approximators
  are implemented correctly *before* they are trusted on a robot, and it is the
  only place where the project can be checked against published numbers.
- **`stage_b/` — the experiment.** The same approximators inside a convex
  SRB-MPC on a simulated Unitree A1. Everything in the report comes from here.

Read `stage_b/` in this order; each group depends only on the ones above it.

### stage_a — reproduction (9 files, ~1 100 lines)

| File | What it is |
|---|---|
| `plant.py` | The test plant of Patil et al. Sec. IV, hand-written RK4, the projection operator |
| `approximators.py` | M0 (linear regressor), M1 (RBF), M2 (Lb-DNN). **The only LReLU implementation in the repo** |
| `run_stage_a.py` | Closed-loop comparison on that plant, Eq. (6) control law |
| `compare_paper_table1.py` | **Reproduction check against Patil et al. Table I.** Results and their interpretation are in the file header |
| `offline_pretrain.py` | Does offline training give the network what adaptation does not? (yes, until adaptation is switched back on) |
| `frozen_vs_adaptive.py` | Why keep the Lyapunov law: an unannounced plant change, frozen vs adaptive vs anchored |
| `verify_jacobian.py` | The Kronecker update rule Λⱼ vs finite differences — the proof that Eqs. (7)/(8) are coded right |
| `generalization.py` | The discriminating test: does the network transfer to an unseen trajectory? Where this project's central finding was first seen |
| `ablation.py` | With and without `k_s sgn(e)` — the paper's own table removes it |
| `make_figure.py` | Stage A summary figure |

### stage_b — 1 · robot physics (3 files)

| File | What it is |
|---|---|
| `a1_params.py` | Mass, inertia, link lengths. All read from the model; tuned values marked `TUNED` |
| `extract_a1.py`, `extract_a1_2.py` | One-time dumps that read those values out of MuJoCo Menagerie. Their output is frozen into `a1_params.py` |
| `a1_kinematics.py` | Forward kinematics and the analytic Jacobian, derived by hand |
| `srb_dynamics.py` | The 13-state single-rigid-body model and its discretisation. **The transpose fix to T-RO Eq. (2) lives here** |

### stage_b — 2 · MuJoCo scenes (7 files)

| File | What it is |
|---|---|
| `make_torque_model.py` | Converts the A1's position servos to torque motors. **Prerequisite for everything else** — `τ = −JᵀRᵀF` is impossible without it |
| `make_terrain_model.py` | Height field: ramp, plateau, rough section, descent |
| `make_obstacle_model.py` | Obstacle field (cubes, planks, logs). **Also builds the combined course used for the main measurement** |
| `make_pendulum_model.py` | The swinging payload — a disturbance M0 cannot represent |
| `make_course_model.py` | Adds the visible payload body to the trunk |
| `build_courses.py` | Separate terrain-only and obstacle-only scenes (videos and quick checks) |
| `course_def.py` | Course definitions without MuJoCo, so the plotting code can import them |

### stage_b — 3 · controller (4 files)

| File | What it is |
|---|---|
| `mpc.py` | Convex SRB-MPC, condensed QP, solved with OSQP. `build_disturbance` puts θ̂ into the prediction model |
| `gait.py` | Trot scheduler, Raibert + capture-point footsteps (T-RO Eq. 14), swing trajectory |
| `controller.py` | The full loop: reference → MPC → swing → joint torques. **The terrain plane fit is here** |
| `adaptive.py` | L1-type state predictor, the Lyapunov `P`, the driving signal `s = −EᵀPẽ` |

### stage_b — 4 · the five adaptive layers (1 file)

| File | What it is |
|---|---|
| `approximators_b.py` | `none` / `M0I` / `M0` / `M0F` / `M1` / `M2`, one interface. **Every comparison in the report is between the classes in this one file** |

### stage_b — 5 · simulation runners (2 files)

| File | What it is |
|---|---|
| `scenario.py` | **The main runner.** One course run with scheduled events, segment statistics. Every sweep calls it; the videos were recorded with it |
| `run_walk.py` | Plain walking run plus the state-reading helpers `scenario.py` uses |

### stage_b — 6 · experiments (7 files)

Each one's decision rule is in its own docstring, written before it ran.

| File | Produces |
|---|---|
| `sweep_robust.py` | Gain × seed completion grid → the gain window |
| `sweep_1b.py` | Three-seed estimation-vs-control comparison → report Table II |
| `sweep_pendulum.py` | The swinging-payload experiment → report §V-E |
| `sweep_warmstart.py` | Retention test → report Table IV |
| `sweep_warmstart_ablation.py` | Is the carried α̂ the cause? (causality, not correlation) |
| `sweep_fricscale.py` | Friction-compensation stability limit (side finding) |
| `sweep_payload_pos.py` | Random payload placement (side finding) |
| `make_sponge_model.py` | 8 cm foam over the whole course; checks that the foam really is softer than the floor |
| `sweep_sponge.py` | Foam experiment: calibration (baseline only) + 8 layers × 5 seeds × {rigid, two foam levels} |
| `check_baseline_robustness.py` | Is the baseline's stall robust to ±2 mm? (it is a 7/18 knife edge) |

### stage_b — 7 · verification (7 files)

Most need no MuJoCo.

| File | Checks |
|---|---|
| `verify_adaptive.py` | Lyapunov residual, Lb-DNN Jacobian, observability, parameter convergence, V̇ ≤ 0, projection bound |
| `verify_srb_mujoco.py` | The SRB model's three assumptions against real multibody physics |
| `verify_mpc.py` | Condensed form vs rollout, standing solution, friction pyramid |
| `verify_frames.py` | World / body / COM frames and the 19.6 mm COM offset |
| `verify_swing.py` | The swing law on an isolated leg |
| `verify_terrain.py` | Do `solref` / `solimp` / `mu` actually act? |
| `test_payload.py` | Derived-reference payload test: θ_z should be −g·dm/m |

### stage_b — 8 · plots and report (6 files)

| File | What it is |
|---|---|
| `plot_run.py` | Nine-panel measurement plots |
| `live_plot.py` | The five-panel live window used in the videos |
| `report/make_figures.py` | Report figures, from recorded data only |
| `report/figure_data.py` | Seed-0 time series for the figures (illustration only) |
| `report/fig_architecture.py` | Fig. 1 block diagram |
| `report/extra_measurements.py` | Timing (Table I) and the payload-step transient |

### stage_b — 9 · legacy (4 files)

Superseded, kept because each is the evidence behind a claim in the report.

| File | Why it is still here |
|---|---|
| `sweep_terrain.py` | The early ladder, run on `run_walk.py` at one unmatched gain. Report Table V, silent bug #5 |
| `compare_tuned.py` | The fix for that gain bug; superseded by `sweep_robust.py` |
| `diag_swing.py` | Found where the 25 mm swing error came from |
| `check_actuation.py` | Found the unread `armature` / `damping` / `frictionloss` |

```
.
├── stage_a/          reproduction on the source paper's plant
├── stage_b/          the experiment (groups 1-9 above)
│   └── report/       LaTeX report, figure scripts, figures
├── media/            README demo GIF
└── requirements.txt
```

---

## Installation

Requires **Python 3.10+** (developed on 3.11).

```bash
git clone <this-repo-url>
cd <repo>
pip install -r requirements.txt

# Robot model (not included in this repo, ~2.5 GB)
git clone https://github.com/google-deepmind/mujoco_menagerie.git
```

`mujoco_menagerie` has to be cloned **into the repository root**. The scripts
find `unitree_a1/` automatically by searching upward from their own folder.

---

## Usage

### Stage A: reproduction on the source paper's plant

```bash
cd stage_a
python compare_paper_table1.py     # reproduction check vs Patil et al. Table I
python verify_jacobian.py          # update law vs finite differences
python run_stage_a.py
python make_figure.py
```

### Stage B: build the scenes (once)

Each script writes into `mujoco_menagerie/unitree_a1/` and needs the output of
the one before it:

```bash
cd stage_b
python make_torque_model.py            # position servos -> torque actuators
python make_course_model.py            # course robot model
python make_terrain_model.py           # ramp + plateau + rough + descent
python make_obstacle_model.py --fixed  # combined course: terrain + 84 fixed obstacles (T = 60 s)
python make_pendulum_model.py          # swinging-payload scene
```

### Stage B: run experiments

```bash
# Compare all methods on the terrain course at a matched gain
python scenario.py --terrain --compare --gamma 300 --payload-pos 0.12 0.05 0.06

# Single method with the live viewer
python scenario.py --obstacles --adaptive M0 --gamma 300 --view

# Main measurement: combined course, 3 gains x 3 seeds
python sweep_robust.py --baseline

# Swinging-payload experiment
python sweep_pendulum.py

# Is the baseline's stall robust? (+-2 mm payload perturbations)
python check_baseline_robustness.py

# Foam: build once, calibrate with the baseline, run the grid
python make_sponge_model.py
python sweep_sponge.py --calibrate --jobs 4          # baseline only, 5 runs
python sweep_sponge.py --soft 0.05 0.08 --jobs 4     # 72 runs

# Foam with the live viewer (video); 0.02 = rigid control arm
python scenario.py --sponge 0.05 --adaptive none --view --live
python scenario.py --sponge 0.05 --adaptive M0 --gamma 300 --view --live
```

Main `scenario.py` options: `--adaptive {none,M0I,M0,M0F,M1,M2}`, `--gamma`,
`--vx`, `--T`, `--seed`, `--terrain`, `--obstacles`, `--pendulum L`,
`--view`, `--live`, `--filter` (turns on the paper's C(s) low-pass filter,
which is off by default).

> Use `--gamma 300` when comparing methods. The default gains differ per
> method and are **not** matched.

### Report figures

```bash
cd stage_b/report
python make_figures.py
python fig_architecture.py
```

---

## Experimental setup (summary)

- **Robot:** torque-controlled Unitree A1 (MuJoCo Menagerie), trot with a 0.40 s period
- **Controller:** convex SRB-MPC, 13-D state, horizon 10 × 30 ms, re-solved every
  20 ms. The low level and the adaptive layer run every 2 ms.
- **Combined course:** flat start → 20 cm ramp (10°) → plateau → rough section
  (±3.5 cm) → descent → 84 fixed obstacles. Finish line at 10.68 m, 60 s limit.
- **Disturbance:** a 3 kg off-centre payload appears at t = 6 s without the
  controller being told about it.
- **Matching:** same adaptation gain γ ∈ {100, 300, 1000} for every method,
  3 seeds per cell. Fully deterministic simulation.

---

## Notes on the re-implementation

- Eq. (2) of Sombolestan & Nguyen (2024) has a **sign error**: it writes
  Θ̇ = R_z ω, but the correct form is Θ̇ = R_zᵀ ω. The code uses the corrected form.
- The paper's low-pass filter C(s) is **off by default**. It measured worse at
  every gain; `--filter` turns it back on.
- The regressor uses the tracking error ‖e‖ (T-RO Eqs. 27/30), not the
  prediction error ‖ẽ‖. Using ‖ẽ‖ creates a quadratic positive-feedback loop.

### Stage A reproduction result

`compare_paper_table1.py` rebuilds Patil et al.'s Table I conditions (231-weight
network, `k₁ = 20`, `V̄ = 5000`, robust term removed) and prints our numbers
beside the published ones. Three seeds:

| configuration | par | e_RMS | paper | e_RMS,SS | paper | f̃_RMS,SS | paper |
|---|---:|---:|---:|---:|---:|---:|---:|
| DNN1 (LReLU) | 231 | 0.1362 | 0.7014 | 0.0031 | 0.0059 | 0.0648 | 0.1204 |
| DNN2 (tanh, Γ = 500) | 231 | 0.1355 | 1.2687 | **0.0004** | 0.0108 | **0.0090** | 0.2178 |
| output layer only | 231 | 0.1343 | 0.6831 | 0.0034 | 0.0105 | 0.0724 | 0.2143 |
| tanh, Γ = 10 → 1 (switched) | 231 | 0.1331 | – | 0.0178 | – | 0.3785 | – |

- The **whole-run `e_RMS` column is not comparable**: it is dominated by the
  initial transient, which `k₁ = 20` alone fixes at 0.158 (measured 0.160 with
  the ρ term off), and the paper states neither `ρ(‖e‖)` nor its steady-state
  window. The steady-state columns agree in order of magnitude.
- **The activation ordering does not reproduce here.** tanh at the paper's
  Γ = 500 beats LReLU at Γ = 10 (f̃ 0.0090 vs 0.0648), stable across seeds.
  Those two rows differ in gain by 50× as well as in activation.
- **tanh is very gain-sensitive on this plant.** The same network at a low
  switched gain (10 → 1) gives f̃ = 0.3785 instead of 0.0090 at the paper's
  constant 500. This is a property of the plant and the activation; it does
  **not** carry over to Stage B as a number. Stage B ran M2 at γ = 100, 300 and
  1000, drives the weights with a different signal (`s = −EᵀPẽ`, acceleration
  units), and M2 got *worse* as its gain rose there.

---

## Open gaps

Found by re-reading both papers after the main measurement.

1. ~~M2 has no weight-space projection.~~ **Withdrawn (17 Dec).** It does:
   `approximators_b.py` projects every layer, `‖vec(V̂ⱼ)‖ ≤ 5000`, the same V̄
   Patil et al. use. The 7 Dec audit missed that line. The bound never binds
   in practice — in the paper either — so the monotone growth of ‖V̂‖ noted in
   report Table V is allowed by both.
2. **M2's activation and gain rule are not the paper's pairing.** Stage B's M2
   is tanh with the *switched* gain rule that Patil et al. give for LReLU; their
   tanh networks use a constant gain. Neither their tanh rule nor an LReLU
   network was run in Stage B. `sweep_sponge.py` runs both (M2c, M2L).
3. **Soft / compliant terrain — tested 17 Dec, null result with a known
   cause.** See *Sponge pad* below.

### Baseline result is a rate, not a fact

The baseline has no weights and no gain, so "stalls in every seed and gain"
was one deterministic run. `check_baseline_robustness.py` moves the payload by
±2 mm (9 runs per cell):

| | baseline completes | M0I (γ = 300) completes |
|---|:---:|:---:|
| MuJoCo 3.3.7 + OSQP 0.6.7 | 2/9 | 9/9 |
| MuJoCo 3.3.7 + OSQP 1.1.3 | 5/9 | 9/9 |
| **pooled** | **7/18** | **18/18** |

Without adaptation the robot fails the combined course in 11 of 18 runs; with
integral action alone it finishes all 18. The pitch result (0.12 rad vs
~0.02 rad) does not depend on this.

### Foam (soft ground)

`make_sponge_model.py` lays 8 cm of compliant foam over the whole course and
starts the robot on it; `sweep_sponge.py` runs 8 layers (the five, plus
M2c = tanh with the paper's constant gain and M2L = LReLU at the paper's LReLU
gain) × 5 seeds × {rigid, foam 0.05, foam 0.08}, with a 3 kg diagonal payload.
Calibration and decision rules are in the file header, written before the runs.

- **First version (3 cm pad with an edge) was discarded.** It measured the
  robot's limits, not the controller's: the thin pad bottomed out in a trot,
  every controller — even without a payload — fell at the soft edge, and the
  joints sat at the 33.5 Nm limit 88–100 % of the time.
- **Calibration (baseline only):** foam 0.03 does not disturb the baseline;
  0.05 and 0.08 raise its pitch 2.3× and 1.85× (trunk 10 cm lower) while its
  joints stay at the limit only 6–10 % of the time → valid levels.
- **Main grid:** see `sonuclar/sponge2_*/grid.csv` and the file header.

> **MuJoCo's contact priority.** The A1 foot geom has `priority="1"`, so it
> dictates every contact parameter against a priority-0 floor. A pad with only
> a soft `solref` would be exactly as stiff as the floor. The pad has
> priority 2 and copies the foot's friction; `make_sponge_model.py` checks the
> extra sinking and fails loudly otherwise.

---

## References

1. M. Sombolestan and Q. Nguyen, "Adaptive-Force-Based Control of Dynamic Legged
   Locomotion Over Uneven Terrain," *IEEE Transactions on Robotics*, vol. 40,
   pp. 2462–2477, 2024.
2. O. S. Patil, D. M. Le, M. L. Greene, and W. E. Dixon, "Lyapunov-Derived
   Control and Adaptive Update Laws for Inner and Outer Layer Weights of a Deep
   Neural Network," *IEEE Control Systems Letters*, vol. 6, pp. 1855–1860, 2022.
3. K. Zakka et al., *MuJoCo Menagerie*,
   https://github.com/google-deepmind/mujoco_menagerie

---

**Author:** Alp Erem, Istanbul Technical University, KOM 521E Term Project

"""
Sponge (compliant) pad on flat ground -- the disturbance class this project's
own introduction names as having no clean regressor.

Why
---
Sombolestan & Nguyen (T-RO 2024) Sec. VI, Eqs. (53)-(56): on soft ground the
commanded ground-reaction force is not achieved, F_a = F_cmd - F_tilde_a,
and the difference folds into the same theta:  theta_F = B^T H_bar F_tilde_a.
They validate it on a double layer of foam (their Fig. 7). Every course in
this project so far was rigid.

Geometry (second version, 17 Dec evening)
-----------------------------------------
An 8 cm foam layer over the WHOLE course, x in [PAD_X0, PAD_X1], and the
robot starts standing on it (hook_for() lifts the initial pose by PAD_H).
Like the double foam of T-RO Sec. VII-A2, which the robot walks on.

Why not the first version (a 3 cm pad from x = 3 to 8 m): it measured the
ROBOT's limits, not the controller's.
  - 3 cm with an impedance starting at zero bottoms out in a trot (two feet
    carry the load), so every step dropped onto the rigid floor below;
  - every controller, even without a payload, fell at the soft pad EDGE;
  - on the pad the joints sat at the 33.5 Nm limit 88-100 % of the time.
With 8 cm and a graded impedance (dmin 0.3 over 8 cm) the joints stay at the
limit 0-14 % of the time, and the baseline's pitch grows from 0.094 to
0.20-0.27 rad while M0I keeps 0.04-0.06 rad (single-seed check).

The control arm uses the SAME pad with the foot's own (rigid) contact
parameters, so the two arms differ only in compliance: same height, same
friction, same starting pose.

The silent bug this file avoids
-------------------------------
The A1 foot geom has priority="1" and its own solimp. In MuJoCo, when two
geoms in contact have different priorities, the contact takes ALL its
parameters (solref, solimp, friction) from the higher-priority geom -- no
mixing. A pad with soft solref and default priority 0 would therefore be
exactly as stiff as the floor, and nothing would report it. The pad gets
priority 2 and copies the foot's friction and condim, so ONLY compliance
changes. check() below measures the sinking and fails loudly if the pad
is not softer than the floor.

Contact parameters (MuJoCo docs, "Solver parameters")
-----------------------------------------------------
  solref = (timeconst, dampratio)   larger timeconst = softer
  solimp = (dmin, dmax, width, midpoint, power)
           impedance ramps from dmin to dmax over 'width' metres of
           penetration
  RIGID = the foot's own values:  solref (0.02, 1), solimp (0.015, 1, 0.02)
  SOFT  = chosen by calibration with the BASELINE ONLY (sweep_sponge.py
          --calibrate), before any adaptive layer is run.

Usage
    python make_sponge_model.py              # build scene_sponge.xml + checks
"""

import numpy as np
import mujoco

from make_course_model import find_model_dir

SCENE_SRC = "scene_course.xml"     # flat floor + payload body
SCENE_DST = "scene_sponge.xml"
PAD_NAME = "sponge"

PAD_X0, PAD_X1 = -1.0, 12.0        # m; covers the whole run, no edge
PAD_HW = 0.60                      # m, half width
PAD_H = 0.08                       # m, thickness (8 cm, does not bottom out)

# Foot's own contact parameters (a1.xml, class "foot")
FOOT_FRICTION = (0.8, 0.02, 0.01)
FOOT_CONDIM = 6
RIGID = dict(solref=(0.02, 1.0), solimp=(0.015, 1.0, 0.02, 0.5, 2.0))

# Graded impedance: from 0.3 at first contact to 0.95 at 8 cm penetration,
# so stiffness rises as the foam is compressed and the foot never reaches
# the floor. solref timeconst is the softness level (sweep_sponge.py
# --calibrate selects it with the baseline only).
SOFT_SOLIMP = (0.3, 0.95, 0.08, 0.5, 2.0)
SOFT = dict(solref=(0.05, 1.0), solimp=SOFT_SOLIMP)


def soft_params(tc):
    """Soft pad at solref timeconst tc; tc <= 0.02 means the rigid arm."""
    return RIGID if tc <= RIGID["solref"][0] else dict(solref=(tc, 1.0),
                                                       solimp=SOFT_SOLIMP)


def pad_xml():
    cx = 0.5 * (PAD_X0 + PAD_X1)
    hx = 0.5 * (PAD_X1 - PAD_X0)
    f = " ".join(f"{v:g}" for v in FOOT_FRICTION)
    sr = " ".join(f"{v:g}" for v in RIGID["solref"])
    si = " ".join(f"{v:g}" for v in RIGID["solimp"])
    return (
        f'\n    <geom name="{PAD_NAME}" type="box" '
        f'pos="{cx:.3f} 0 {PAD_H / 2:.4f}" '
        f'size="{hx:.3f} {PAD_HW:.3f} {PAD_H / 2:.4f}" '
        f'priority="2" condim="{FOOT_CONDIM}" friction="{f}" '
        f'solref="{sr}" solimp="{si}" '
        f'rgba="0.93 0.78 0.30 1"/>'
    )


def pad_id(m):
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, PAD_NAME)
    if gid < 0:
        raise RuntimeError("sponge pad missing -- run make_sponge_model.py")
    return gid


def set_pad(m, params):
    """Switch the pad between RIGID and SOFT (or any dict of the same form)."""
    g = pad_id(m)
    m.geom_solref[g, :] = params["solref"]
    m.geom_solimp[g, :] = params["solimp"]


def hook_for(params):
    """
    model_hook for scenario.run_course: set the pad's contact parameters and
    start the robot standing ON the pad (initial pose lifted by PAD_H).
    run_course calls it once per freshly loaded model.
    """
    def hook(m):
        set_pad(m, params)
        if m.nkey > 0:
            m.key_qpos[0, 2] += PAD_H
    return hook


def standing_sink(m, params, seconds=1.5):
    """
    Drop the robot (zero joint velocity, keyframe pose) onto the pad centre
    with the joints held by a stiff PD and measure how far the feet sink
    below the pad surface. Uses no controller, so it measures the contact
    alone.
    """
    set_pad(m, params)
    d = mujoco.MjData(m)
    if m.nkey > 0:
        d.qpos[:] = m.key_qpos[0]
    q_ref = d.qpos[7:19].copy()
    d.qpos[0] = 0.5 * (PAD_X0 + PAD_X1)
    d.qpos[2] += PAD_H
    mujoco.mj_forward(m, d)
    feet = [g for g in range(m.ngeom)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
            and m.geom_priority[g] == 1]
    for _ in range(int(seconds / m.opt.timestep)):
        d.ctrl[:] = (60.0 * (q_ref - d.qpos[7:19]) - 2.0 * d.qvel[6:18])
        mujoco.mj_step(m, d)
    sink = []
    for g in feet:
        z_bottom = d.geom_xpos[g, 2] - m.geom_size[g, 0]
        sink.append(PAD_H - z_bottom)
    return float(np.mean(sink)), float(d.qpos[2])


def main():
    mdir = find_model_dir()
    text = (mdir / SCENE_SRC).read_text(encoding="utf-8")
    k = text.rfind("</worldbody>")
    if k < 0:
        raise RuntimeError(f"</worldbody> not found in {SCENE_SRC}")
    out = text[:k] + pad_xml() + "\n  " + text[k:]
    (mdir / SCENE_DST).write_text(out, encoding="utf-8")
    print(f"written: {SCENE_DST}  ({mdir})")
    print(f"pad x = {PAD_X0}..{PAD_X1} m, half width {PAD_HW} m, "
          f"thickness {PAD_H * 100:.0f} cm")

    print("\n=== CHECKS ===")
    m = mujoco.MjModel.from_xml_path(str(mdir / SCENE_DST))
    g = pad_id(m)
    feet = [i for i in range(m.ngeom)
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE
            and m.geom_priority[i] == 1]
    print(f"pad priority {m.geom_priority[g]} > foot priority "
          f"{int(m.geom_priority[feet[0]])}  "
          f"({'PASS' if m.geom_priority[g] > m.geom_priority[feet[0]] else 'FAIL'})"
          f"  -- otherwise the foot's parameters win")
    assert m.geom_priority[g] > m.geom_priority[feet[0]]
    same_mu = np.allclose(m.geom_friction[g], m.geom_friction[feet[0]])
    print(f"pad friction = foot friction {m.geom_friction[g].tolist()}  "
          f"({'PASS' if same_mu else 'FAIL'}) -- only compliance may differ")
    assert same_mu

    s_rigid, z_rigid = standing_sink(m, RIGID)
    s_soft, z_soft = standing_sink(m, SOFT)
    print(f"\nstanding sink, rigid pad : {s_rigid * 1000:5.1f} mm  "
          f"(trunk z {z_rigid:.3f} m)")
    print(f"standing sink, soft pad  : {s_soft * 1000:5.1f} mm  "
          f"(trunk z {z_soft:.3f} m)")
    ok = s_soft > s_rigid + 0.005
    print(f"soft pad sinks at least 5 mm more than rigid: "
          f"{'PASS' if ok else 'FAIL'}")
    assert ok, "pad is not softer than the floor -- check priority/solref"
    print(f"\n{SCENE_DST} ready; sweep_sponge.py and scenario.py --sponge "
          f"use it.")


if __name__ == "__main__":
    main()

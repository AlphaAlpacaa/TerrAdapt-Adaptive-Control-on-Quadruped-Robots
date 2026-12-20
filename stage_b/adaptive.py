"""
[KEY 2] Adaptive layer: state predictor + Lyapunov eq. + driving signal s.

    ref ----------------> MPC <------ theta_hat
    x   -----+-----------> |              ^
             |             v              |
             |        foot forces F       |
             v             |              |
         PREDICTOR <-------+              |
             |                            |
     e_tilde = xhat - x                   |
             |                            |
     s = -E'P*e_tilde ---> M0I/M0/M0F/M1/M2 (approximators_b.py)

Where the law comes from:
    real robot : x_dot    = A*x + B*u + E*theta
    predictor  : xhat_dot = A*xhat + B*u + E*theta_hat - lam*(xhat - x)
    subtract   : e_tilde_dot = Ac*e_tilde + E*Delta
                 Ac = A - lam*I ,  Delta = theta_hat - theta

    V    = e_tilde'*P*e_tilde + (1/gamma)*Delta'*Delta
    Vdot = -e_tilde'*Qp*e_tilde
           + 2*Delta'*(E'P*e_tilde) + (2/gamma)*Delta'*theta_hat_dot
    choose theta_hat_dot = -gamma*E'P*e_tilde = gamma*s
      -> last two terms cancel, Vdot = -e_tilde'*Qp*e_tilde <= 0

Why e_tilde and not the tracking error: e_tilde only shows how wrong the
model is. Tracking error also depends on the ref., MPC weights, constraints.

Limits:
  - theta assumed constant. If it changes we only get UUB (bounded error),
    not convergence to 0.
  - P is solved once, for yaw = 0 (test 7 in verify_adaptive.py checks the
    other yaw angles).
  - theta_hat collects everything the SRB model misses, not only terrain.
"""

import numpy as np

from a1_params import MASS_TOTAL, I_COMPOSITE, GRAVITY, Z_COM_NOMINAL
from srb_dynamics import (continuous_matrices, disturbance_matrix,
                          N_STATE)
import approximators_b as ap


# ------------------ Lyapunov equation:  Ac'P + P*Ac = -Qp ------------------

def solve_lyapunov(A_c, Q_p):
    """
    Solves Ac'P + P*Ac = -Qp for P, without scipy's ready function.
    vec() both sides -> normal linear system (13*13 = 169 unknowns):
        (I kron Ac' + Ac' kron I) * vec(P) = -vec(Qp)
    """
    n = A_c.shape[0]
    I = np.eye(n)
    M = np.kron(I, A_c.T) + np.kron(A_c.T, I)
    p = np.linalg.solve(M, -Q_p.ravel(order="F"))   # "F" = column-wise vec
    P = p.reshape((n, n), order="F")
    return 0.5 * (P + P.T)          # clean the rounding, P must be symmetric


def lyapunov_residual(A_c, P, Q_p):
    """Put P back in the eq., should be ~0."""
    return float(np.linalg.norm(A_c.T @ P + P @ A_c + Q_p))


# ------------------ features (inputs of RBF / DNN / M0F) -------------------
#
# x, y position is NOT here, otherwise the NN could memorise the course.
# Gait phase is here because the swing legs shake the body every step (about
# +-1.4 m/s^2 around a mean of -1.63), without it M0 would have an unfair
# advantage. sin/cos because the raw phase jumps 1 -> 0.
FEATURE_NAMES = ["vx", "vy", "vz", "wx", "wy", "wz", "roll", "pitch",
                 "dz", "sin_phi", "cos_phi"]
N_FEATURE = len(FEATURE_NAMES)

# divide by these -> every feature ~O(1) (RBF centres are in [-1.5, 1.5])
FEATURE_SCALE = np.array([0.5, 0.3, 0.2,      # m/s
                          1.0, 1.0, 1.0,      # rad/s
                          0.15, 0.15,         # rad
                          0.02,               # m (height deviation)
                          1.0, 1.0])          # sin/cos already O(1)


def features(x, phase=0.0, terrain_h=0.0):
    """
    xi (11x1) from the state x.
    phase: gait phase 0..1 (FR leg), terrain_h: estimated ground height (m)

    Height must be relative to the ground! With the absolute height, on the
    0.19 m plateau the scaled value was 9.2, all gaussians ~0 and M1 was
    just its bias on 55% of the course.
    """
    x = np.asarray(x, float)
    ph = 2.0 * np.pi * float(phase)
    return np.array([x[6], x[7], x[8],          # vx vy vz
                     x[9], x[10], x[11],        # wx wy wz
                     x[3], x[4],                # roll pitch
                     x[2] - float(terrain_h) - Z_COM_NOMINAL,
                     np.sin(ph), np.cos(ph)])


# ------------------ the adaptive layer itself ------------------------------

class AdaptiveLayer:
    """
    Predictor + one of the approximators. step() is called every 2 ms.

    kind        : "none", "M0I", "M0", "M0F", "M1", "M2"
    lam         : predictor gain (Lambda = lam*I)
    q_vel       : Qp weight on the velocity states
    theta_max   : max ||theta_hat||
    emag_source : "tracking" -> ||e|| like the paper (eq. 27/30)
                  "prediction" -> ||e_tilde||, my first version, worse
    use_filter  : C(s) low-pass of the paper (eq. 33/45), wn = omega_n

    C(s) is OFF because I measured it (completed runs, 54 runs total,
    sweep_robust.py --filter-compare):
        gamma   off   on
         100    8/9   6/9
         300    9/9   6/9
        1000    3/9   3/9
    Reason not clear, maybe because the paper's MPC is 300 Hz and mine 50 Hz.
    """

    def __init__(self, kind="M0", lam=20.0, q_pos=1.0, q_vel=10.0,
                 theta_max=80.0, mass=MASS_TOTAL, I_body=None,
                 dt=0.002, seed=0, use_filter=False, omega_n=60.0, zeta=0.7,
                 emag_source="tracking", **approx_kw):
        self.kind = kind
        self.mass = mass
        self.I_body = I_COMPOSITE if I_body is None else I_body
        self.lam = lam
        self.dt = dt
        self.theta_max = theta_max
        self.use_filter = bool(use_filter)
        self.omega_n = float(omega_n)
        self.zeta = float(zeta)
        if emag_source not in ("tracking", "prediction"):
            raise ValueError("emag_source: 'tracking' or 'prediction'")
        self.emag_source = emag_source

        # Ac and P: solved only once, yaw = 0, nominal standing feet
        feet0 = np.array([[0.183, -0.132, 0.0], [0.183, 0.132, 0.0],
                          [-0.183, -0.132, 0.0], [-0.183, 0.132, 0.0]])
        A0, _ = continuous_matrices(0.0, feet0, np.array([0.0, 0.0, 0.25]),
                                    mass, self.I_body)
        self.A0 = A0
        self.A_c = A0 - lam * np.eye(N_STATE)
        q = np.full(N_STATE, q_pos)
        q[6:12] = q_vel          # theta acts only on these rows
        q[12] = 1e-3             # gravity state, just so Qp > 0
        self.Q_p = np.diag(q)
        self.P = solve_lyapunov(self.A_c, self.Q_p)
        self.E = disturbance_matrix(mass, self.I_body, 0.0)
        self.EtP = self.E.T @ self.P          # E'P, 6x13

        # pick the approximator
        if kind == "none":
            self.approx = None
        else:
            kw = dict(seed=seed)
            if kind in ("M1", "M2"):
                kw["scale"] = FEATURE_SCALE      # only the networks need it
            kw.update(approx_kw)
            self.approx = ap.make(kind, N_FEATURE, **kw)

        self.xhat = None
        self.theta = np.zeros(ap.N_THETA)       # raw one, for the predictor
        self.theta_mpc = np.zeros(ap.N_THETA)   # the one the MPC gets
        self._cf_y = np.zeros(ap.N_THETA)       # C(s) states: y
        self._cf_v = np.zeros(ap.N_THETA)       # ... and dy/dt
        self.e_tilde = np.zeros(N_STATE)
        self.e_track = np.zeros(N_STATE)
        self.s = np.zeros(ap.N_THETA)
        self.vdot = 0.0
        self._pending = None

    def reset(self, x0):
        self.xhat = np.asarray(x0, float).copy()
        self._cf_y[:] = 0.0
        self._cf_v[:] = 0.0
        # warm start: load the old weights after the reset
        if self._pending is not None and self.approx is not None:
            self.approx.set_weights(self._pending)
            self._pending = None

    def load_weights(self, w):
        """Warm start. If the run did not start yet, waits for reset()."""
        if self.approx is None:
            raise ValueError("no adaptation -- no weights to load")
        self._pending = np.asarray(w, dtype=np.float64).copy()
        if self.xhat is not None:          # already running
            self.approx.set_weights(self._pending)
            self._pending = None

    def _apply_filter(self, th, dt):
        """
        C(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)
        as states:  y' = v ,  v' = wn^2*(th - y) - 2*zeta*wn*v
        v is updated first (semi-implicit), plain Euler was close to unstable
        """
        wn, z = self.omega_n, self.zeta
        self._cf_v += dt * (wn * wn * (th - self._cf_y)
                            - 2.0 * z * wn * self._cf_v)
        self._cf_y += dt * self._cf_v
        return self._cf_y.copy()

    def step(self, x, u, foot_pos, dt=None, phase=0.0, terrain_h=0.0,
             e_track=None):
        """
        One step (2 ms):
          1) e_tilde = xhat - x ,  s = -E'P*e_tilde
          2) w = w + dt*w_dot             (w_dot from the approximator)
          3) theta_hat = new estimate, limited to theta_max
          4) xhat = xhat + dt*xhat_dot
        x: state (13), u: foot forces of the previous step (12),
        foot_pos: 4x3 world, e_track: x - x_ref
        """
        dt = self.dt if dt is None else dt
        x = np.asarray(x, float)
        if self.approx is None:
            return np.zeros(ap.N_THETA)
        if self.xhat is None:
            self.reset(x)

        psi = x[5]
        A, B = continuous_matrices(psi, foot_pos, x[0:3], self.mass, self.I_body)

        # 1) predictor error -> driving signal
        self.e_tilde = self.xhat - x
        self.s = -(self.EtP @ self.e_tilde)

        # ||e|| for M0/M0F. Must be the TRACKING error: with ||e_tilde|| the
        # update has gamma*||e_tilde||^2 in it and blows up
        # (M0, gamma=1000: 0/3 runs ok, with ||e||: 3/3)
        if e_track is not None:
            self.e_track = np.asarray(e_track, float)
        if self.emag_source == "tracking" and e_track is not None:
            emag = float(np.linalg.norm(self.e_track[0:12]))   # w/o gravity state
        else:
            emag = float(np.linalg.norm(self.e_tilde))

        # 2) update the weights (Euler)
        w = self.approx.pack()
        xi = features(x, phase, terrain_h)
        wdot = self.approx.adapt_rate(xi, self.s, emag)
        self.approx.unpack(w + dt * wdot)

        # 3) new theta_hat, cut if too big
        th = self.approx.estimate(xi, emag)
        nrm = np.linalg.norm(th)
        if nrm > self.theta_max:
            th = th * (self.theta_max / nrm)
        self.theta = th

        # only the MPC copy is filtered, predictor needs the raw one
        # (otherwise the cross term in Vdot does not cancel)
        self.theta_mpc = self._apply_filter(th, dt) if self.use_filter else th.copy()

        # 4) predictor:  xhat_dot = A*xhat + B*u + E*theta_hat - lam*e_tilde
        xhat_dot = (A @ self.xhat + B @ np.asarray(u, float)
                    + self.E @ self.theta - self.lam * self.e_tilde)
        self.xhat = self.xhat + dt * xhat_dot
        self.xhat[12] = GRAVITY          # g does not change

        # Vdot = -e_tilde'*Qp*e_tilde, only for logging
        self.vdot = -float(self.e_tilde @ self.Q_p @ self.e_tilde)
        return self.theta_mpc

    def lyapunov(self):
        """V = e_tilde'*P*e_tilde + ||w||^2/gamma  -> (total, error, weights)"""
        ve = float(self.e_tilde @ self.P @ self.e_tilde)
        vw = 0.0 if self.approx is None else self.approx.lyapunov_weight_term()
        return ve + vw, ve, vw

    @property
    def n_weights(self):
        return 0 if self.approx is None else self.approx.n_weights

    @property
    def name(self):
        return "none (baseline)" if self.approx is None else self.approx.name

"""
[KEY 1] The adaptive layers: M0I, M0, M0F, M1 (RBF), M2 (Lb-DNN).

All of them estimate the same thing: theta (6x1) = the body acceleration
that the simple MPC model does not know about (3 linear + 3 angular).

What goes in:
    xi   : features (velocities, roll/pitch, gait phase...), see adaptive.py
    s    : = -E'P*e_tilde, comes from the Lyapunov derivation in adaptive.py
    emag : ||e||, only M0 and M0F use it

Same idea in every class:  w_dot = gamma * (d theta_hat / d w)' * s
    -> the cross term in Vdot cancels, Vdot = -e_tilde'*Qp*e_tilde <= 0

layer | theta_hat                          | # of params
M0I   | beta                               | 6
M0    | alpha*||e|| + beta                 | 12
M0F   | M0 + c*sin(phi) + d*cos(phi)       | 24
M1    | W'*phi(xi)                         | 390
M2    | V2'*tanh(V1'*tanh(V0'*xi))         | 208

Refs: M0  Sombolestan & Nguyen 2024, eq. 27/30 and 40/41
      M1  Sanner & Slotine 1992 + sigma-mod.
      M2  Patil et al. 2022, eq. 3-8
      projection: Lavretsky & Gibson 2011, App. E
"""

import numpy as np

N_THETA = 6          # 3 lin. acc + 3 ang. acc


def projection(theta, y, bound):
    """
    Keeps ||theta|| <= bound. y is the update we want to apply.
    On the border, if y points outward -> remove the outward part:
        y - (theta'*y)*theta / ||theta||^2
    Does not break the Lyapunov proof (only makes Vdot smaller).
    """
    n = np.linalg.norm(theta)
    if n < bound:              # inside, nothing to do
        return y
    outward = float(theta @ y)
    if outward <= 0.0:         # on the border but going back in
        return y
    return y - outward * theta / (n ** 2)


# ===================== M0 : classical regressor =============================

class M0_LinearRegressor:
    """
    theta_hat = alpha*||e|| + beta        (12 params)

    alpha_dot = gamma * s * ||e||
    beta_dot  = gamma * s
    This is the main paper's version, we choose the regressor by hand.
    """

    name = "M0 (alpha*||e|| + beta)"

    def __init__(self, n_in=None, n_out=N_THETA, gamma=50.0, bound=500.0,
                 seed=0):
        self.n = n_out
        self.gamma = gamma
        self.bound = bound
        # small random start
        rng = np.random.default_rng(seed)
        self.alpha = rng.uniform(0.0, 0.01, size=n_out)
        self.beta = rng.uniform(0.0, 0.01, size=n_out)

    @property
    def n_weights(self):
        return 2 * self.n

    # get/set: for warm start (save the weights, load them in the next run)
    def get_weights(self):
        return np.array(self.pack(), dtype=np.float64).copy()

    def set_weights(self, w):
        w = np.asarray(w, dtype=np.float64).ravel()
        if w.size != self.n_weights:
            raise ValueError(f"{self.name}: got {w.size} weights, "
                             f"expected {self.n_weights}")
        self.unpack(w.copy())

    # pack/unpack: all params <-> one long vector, so the integration step
    # in adaptive.py is the same for every layer
    def pack(self):
        return np.concatenate([self.alpha, self.beta])

    def unpack(self, w):
        self.alpha = w[: self.n].copy()
        self.beta = w[self.n:].copy()

    def estimate(self, xi, emag):
        return self.alpha * emag + self.beta

    def adapt_rate(self, xi, s, emag):
        alpha_dot = self.gamma * s * emag
        beta_dot = self.gamma * s
        # projection so the params stay bounded
        alpha_dot = projection(self.alpha, alpha_dot, self.bound)
        beta_dot = projection(self.beta, beta_dot, self.bound)
        return np.concatenate([alpha_dot, beta_dot])

    def lyapunov_weight_term(self):
        # weight part of V: ||w||^2 / gamma
        return (self.alpha @ self.alpha + self.beta @ self.beta) / self.gamma


# ===================== M0I : only integral action ===========================

class M0I_PureIntegral(M0_LinearRegressor):
    """
    theta_hat = beta,  beta_dot = gamma*s      (6 params)

    M0 without the alpha term. Added to see if M0 is really more than an
    integrator.
    """

    name = "M0I (beta, pure integral)"

    def __init__(self, n_in=None, n_out=N_THETA, gamma=50.0, bound=500.0,
                 seed=0):
        # alpha is drawn in super() and thrown away -> beta starts from
        # exactly the same numbers as in M0
        super().__init__(n_in, n_out, gamma, bound, seed)
        self.alpha = np.zeros(n_out)

    @property
    def n_weights(self):
        return self.n

    def pack(self):
        return self.beta.copy()

    def unpack(self, w):
        self.beta = w.copy()

    def estimate(self, xi, emag):
        return self.beta.copy()

    def adapt_rate(self, xi, s, emag):
        beta_dot = self.gamma * s
        return projection(self.beta, beta_dot, self.bound)

    def lyapunov_weight_term(self):
        return (self.beta @ self.beta) / self.gamma


# ===================== M0F : M0 + gait phase ================================

class M0F_PhaseRegressor(M0_LinearRegressor):
    """
    theta_hat = alpha*||e|| + beta + c*sin(phi) + d*cos(phi)     (24 params)

    c_dot = gamma * s * sin(phi)
    d_dot = gamma * s * cos(phi)
    phi = gait phase. Still classical (linear in params), but it knows that
    the disturbance repeats every step. Question: does M2 win because it is
    a NN, or just because it sees the phase?
    """

    name = "M0F (alpha*||e|| + beta + phase)"

    def __init__(self, n_in=None, n_out=N_THETA, gamma=50.0, bound=500.0,
                 seed=0):
        super().__init__(n_in, n_out, gamma, bound, seed)
        # start at 0 -> same start as M0
        self.c = np.zeros(n_out)
        self.d = np.zeros(n_out)

    @property
    def n_weights(self):
        return 4 * self.n

    def pack(self):
        return np.concatenate([self.alpha, self.beta, self.c, self.d])

    def unpack(self, w):
        n = self.n
        self.alpha = w[:n].copy()
        self.beta = w[n:2*n].copy()
        self.c = w[2*n:3*n].copy()
        self.d = w[3*n:].copy()

    @staticmethod
    def _sc(xi):
        # sin/cos of the phase = last 2 features
        return float(xi[-2]), float(xi[-1])

    def estimate(self, xi, emag):
        sn, cs = self._sc(xi)
        return self.alpha * emag + self.beta + self.c * sn + self.d * cs

    def adapt_rate(self, xi, s, emag):
        sn, cs = self._sc(xi)
        g = self.gamma
        # same law 4 times, only the regressor changes: ||e||, 1, sin, cos
        alpha_dot = projection(self.alpha, g * s * emag, self.bound)
        beta_dot = projection(self.beta, g * s, self.bound)
        c_dot = projection(self.c, g * s * sn, self.bound)
        d_dot = projection(self.d, g * s * cs, self.bound)
        return np.concatenate([alpha_dot, beta_dot, c_dot, d_dot])

    def lyapunov_weight_term(self):
        return (self.alpha @ self.alpha + self.beta @ self.beta
                + self.c @ self.c + self.d @ self.d) / self.gamma


# ===================== M1 : RBF network =====================================

class M1_RBF:
    """
    theta_hat = W' * phi(xi)           W: 65x6 -> 390 params
    phi_i = exp( -||xi - c_i||^2 / (2*width^2) )     64 gaussians + 1 bias

    W_dot = gamma*phi*s' - sigma*gamma*W
            (learning)     (sigma-mod: pulls W to 0, so no drift without PE)

    Only W is learned, the centres c_i are fixed.
    """

    name = "M1 (RBF)"

    # sigma=0.0005 is from test 4b in verify_adaptive.py (est. error:
    # sigma 0 -> 0.060, 0.0005 -> 0.066, 0.002 -> 0.130, 0.01 -> 0.468)
    def __init__(self, n_in, n_out=N_THETA, n_centers=64, width=1.0,
                 gamma=30.0, sigma=0.0005, scale=None, seed=0,
                 centers=None, bias=True):
        self.n_in = n_in
        self.n = n_out
        self.width = width
        self.gamma = gamma
        self.sigma = sigma
        self.scale = np.ones(n_in) if scale is None else np.asarray(scale, float)
        rng = np.random.default_rng(seed)
        if centers is None:
            # 11 inputs -> a grid would need way too many centres, so random
            self.centers = rng.uniform(-1.5, 1.5, size=(n_centers, n_in))
        else:
            self.centers = np.asarray(centers, float)
        # bias is needed: in steady state xi ~ 0 and all gaussians are ~0.08,
        # so a constant disturbance can't be learned well without it
        self.bias = bool(bias)
        self.L = self.centers.shape[0] + (1 if self.bias else 0)
        self.W = rng.uniform(0.0, 0.01, size=(self.L, n_out))

    @property
    def n_weights(self):
        return self.L * self.n

    def get_weights(self):
        return np.array(self.pack(), dtype=np.float64).copy()

    def set_weights(self, w):
        w = np.asarray(w, dtype=np.float64).ravel()
        if w.size != self.n_weights:
            raise ValueError(f"{self.name}: got {w.size} weights, "
                             f"expected {self.n_weights}")
        self.unpack(w.copy())

    def pack(self):
        return self.W.ravel().copy()

    def unpack(self, w):
        self.W = w.reshape(self.L, self.n).copy()

    def _phi(self, xi):
        """phi(xi) = [1, gauss_1 ... gauss_64]"""
        z = np.asarray(xi, float) / self.scale        # normalise first
        d2 = np.sum((self.centers - z) ** 2, axis=1)  # dist^2 to each centre
        g = np.exp(-d2 / (2.0 * self.width ** 2))
        return np.concatenate([[1.0], g]) if self.bias else g

    def estimate(self, xi, emag=None):
        return self.W.T @ self._phi(xi)

    def adapt_rate(self, xi, s, emag=None):
        phi = self._phi(xi)
        learn = self.gamma * np.outer(phi, s)
        leak = self.sigma * self.gamma * self.W      # sigma-mod
        W_dot = learn - leak
        return W_dot.ravel()

    def lyapunov_weight_term(self):
        return float(np.sum(self.W * self.W)) / self.gamma


# ===================== M2 : Lyapunov-based DNN ==============================

class M2_LbDNN:
    """
    Patil et al. 2022.   2 hidden layers x 8 neurons, 208 params

    Network (eq. 3-4):
        Phi_0 = V0' * [xi; 1]
        Phi_j = Vj' * act(Phi_{j-1})      j = 1..k
        theta_hat = Phi_k

    Update (eq. 7-8), for each layer j:
        Omega_j  = (Vk'*act'_k) * ... * (V_{j+1}'*act'_{j+1})
        Lambda_j = Omega_j * kron(I, v_j')      v_j = input of layer j
        vec(Vj)_dot = proj( gamma * Lambda_j' * s )

    Not normal NN training! No data set, no loss, no optimizer. Lambda_j is
    d theta_hat / d Vj, and the law is picked so the cross term in Vdot
    cancels. Lambda_j is checked w/ finite differences in verify_adaptive.py.
    """

    name = "M2 (Lb-DNN)"

    def __init__(self, n_in, n_out=N_THETA, n_hidden=2, width=8,
                 activation="tanh", gamma=10.0, bound=5000.0, seed=0,
                 switch_gain=True, switch_thresh=None, gamma_low=None,
                 scale=None):
        self.n_in = n_in
        self.n = n_out
        self.k = n_hidden
        self.activation = activation
        self.gamma = gamma
        self.bound = bound
        self.switch_gain = switch_gain
        self.scale = np.ones(n_in) if scale is None else np.asarray(scale, float)

        # layer sizes: [in+1, 8, 8, out]   (+1 = bias)
        self.L = [n_in + 1] + [width] * self.k + [n_out]

        # init like in the paper: inner layers U(0, 0.5), last one U(0, 0.01)
        rng = np.random.default_rng(seed)
        self.V = []
        for j in range(self.k + 1):
            hi = 0.01 if j == self.k else 0.5
            self.V.append(rng.uniform(0.0, hi, size=(self.L[j], self.L[j+1])))
        self._shapes = [v.shape for v in self.V]
        self._sizes = [v.size for v in self.V]

        # Switched gain. Paper: gamma = 10 if ||V_tilde|| <= 5, else 1.
        # V_tilde = weight error, can't be known -> I use ||V_hat|| instead.
        # ||V_hat|| only grows, so the threshold is relative to the start
        # (3*w0). Ratio 10:1 is same as the paper.
        w0 = np.sqrt(sum(float(np.sum(v * v)) for v in self.V))
        self.switch_thresh = (3.0 * w0 if switch_thresh is None
                              else float(switch_thresh))
        self.gamma_low = (gamma / 10.0 if gamma_low is None
                          else float(gamma_low))
        self.w0 = w0

    @property
    def n_weights(self):
        return sum(self._sizes)

    def get_weights(self):
        return np.array(self.pack(), dtype=np.float64).copy()

    def set_weights(self, w):
        w = np.asarray(w, dtype=np.float64).ravel()
        if w.size != self.n_weights:
            raise ValueError(f"{self.name}: got {w.size} weights, "
                             f"expected {self.n_weights}")
        self.unpack(w.copy())

    def pack(self):
        return np.concatenate([v.ravel() for v in self.V])

    def unpack(self, w):
        idx = 0
        for j, (shp, sz) in enumerate(zip(self._shapes, self._sizes)):
            self.V[j] = w[idx: idx + sz].reshape(shp).copy()
            idx += sz

    def _act(self, y):
        """tanh (or leaky relu). Last neuron is the bias, always 1."""
        if self.activation == "lrelu":
            out = np.where(y >= 0.0, y, 0.01 * y)
        else:
            out = np.tanh(y)
        out = out.copy()
        out[-1] = 1.0
        return out

    def _act_grad(self, y):
        """act'(y) as a diagonal matrix. tanh' = 1 - tanh^2"""
        if self.activation == "lrelu":
            dd = np.where(y >= 0.0, 1.0, 0.01)
        else:
            dd = 1.0 - np.tanh(y) ** 2
        dd = dd.copy()
        dd[-1] = 0.0                  # bias is constant -> derivative 0
        return np.diag(dd)

    def _forward(self, xi):
        """Forward pass. Also keeps the middle values, the update needs them."""
        z = np.asarray(xi, float) / self.scale
        xia = np.concatenate([z, [1.0]])
        Phi_list = [self.V[0].T @ xia]        # before activation
        phi_list, dphi_list = [], []          # after activation, derivative
        for j in range(1, self.k + 1):
            y = Phi_list[j - 1]
            phi_list.append(self._act(y))
            dphi_list.append(self._act_grad(y))
            Phi_list.append(self.V[j].T @ phi_list[-1])
        return Phi_list[-1], Phi_list, phi_list, dphi_list, xia

    def estimate(self, xi, emag=None):
        return self._forward(xi)[0]

    def _omega(self, j, phi_list, dphi_list):
        """
        Omega_j = chain rule from the output back to layer j+1:
            (Vk'*act'_k) * ... * (V_{j+1}'*act'_{j+1})
        Last layer (j = k): nothing to multiply -> identity.
        """
        M = np.eye(self.L[self.k + 1])
        for l in range(self.k, j, -1):
            M = M @ (self.V[l].T @ dphi_list[l - 1])
        return M

    def jacobian_block(self, xi, j):
        """Lambda_j = d theta_hat / d vec(Vj'). Only used in the test."""
        _, _, phi_list, dphi_list, xia = self._forward(xi)
        Omega = self._omega(j, phi_list, dphi_list)
        v = xia if j == 0 else phi_list[j - 1]
        return np.kron(Omega, v.reshape(1, -1))

    def adapt_rate(self, xi, s, emag=None):
        _, _, phi_list, dphi_list, xia = self._forward(xi)

        # 1) pick the gain (high at the start, low when the weights got big)
        gam = self.gamma
        if self.switch_gain:
            w_norm = np.sqrt(sum(float(np.sum(v * v)) for v in self.V))
            if w_norm > self.switch_thresh:
                gam = self.gamma_low

        # 2) same law for every layer
        rates = []
        for j in range(self.k + 1):
            Omega = self._omega(j, phi_list, dphi_list)
            v = xia if j == 0 else phi_list[j - 1]    # input of layer j
            Lam = np.kron(Omega, v.reshape(1, -1))
            V_dot = gam * (Lam.T @ s)
            # kron gives the order of Vj', we store Vj -> transpose back
            V_dot = V_dot.reshape(self.L[j + 1], self.L[j]).T.ravel()
            # each layer has its own bound, ||Vj|| <= 5000
            rates.append(projection(self.V[j].ravel(), V_dot, self.bound))
        return np.concatenate(rates)

    def lyapunov_weight_term(self):
        return sum(float(np.sum(v * v)) for v in self.V) / self.gamma


def make(kind, n_in, **kw):
    """Name -> layer object, e.g. make('M2', 11, gamma=300)."""
    table = {"M0": M0_LinearRegressor, "M0I": M0I_PureIntegral,
             "M0F": M0F_PhaseRegressor,
             "M1": M1_RBF, "M2": M2_LbDNN}
    if kind not in table:
        raise ValueError(f"unknown approximator: {kind}")
    return table[kind](n_in=n_in, **kw)

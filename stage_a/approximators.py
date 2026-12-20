"""
[KEY 5] Stage A: M0, M1 (RBF), M2 (Lb-DNN) -- makalenin 2 durumlu tesisi icin.
Robot yok. Amac: agi robota koymadan once dogru kodladigimi gormek.

Hepsinde ayni fonksiyonlar var:
    estimate(x, xd, e)   -> Phi_hat      (f(x) icin tahmin)
    adapt_rate(x, xd, e) -> agirlik turevi
    pack() / unpack()    -> agirliklar <-> tek uzun vektor (RK4 icin)
    lyapunov_weight_term() -> V'nin agirlik kismi

Stage B'den farki: burada surucu sinyal direkt e = x - xd,
Stage B'de s = -E'P*e_tilde.

Kaynak: M0  Sombolestan & Nguyen 2024, denk. 30, 40, 41
        M1  Sanner & Slotine 1992 + sigma-mod.
        M2  Patil vd. 2022, denk. 3-8
"""

import numpy as np
from plant import projection


# ===================== M0 : klasik regresor =================================

class M0_LinearRegressor:
    """
    Phi_hat = alpha*||e|| + beta
    alpha_dot = gamma*e*||e||  ,  beta_dot = gamma*e
    (makalede e yerine -B'P*e_tilde var, burada ref. model yok)
    """

    name = "M0 (alpha*||e|| + beta)"

    def __init__(self, n=2, gamma=50.0, bound=500.0, seed=0):
        self.n = n
        self.gamma = gamma
        self.bound = bound
        rng = np.random.default_rng(seed)
        self.alpha = rng.uniform(0.0, 0.01, size=n)
        self.beta = rng.uniform(0.0, 0.01, size=n)

    @property
    def n_weights(self):
        return 2 * self.n

    def pack(self):
        return np.concatenate([self.alpha, self.beta])

    def unpack(self, w):
        self.alpha = w[: self.n].copy()
        self.beta = w[self.n :].copy()

    def estimate(self, x, xd, e):
        return self.alpha * np.linalg.norm(e) + self.beta

    def adapt_rate(self, x, xd, e):
        e_norm = np.linalg.norm(e)
        alpha_dot = self.gamma * e * e_norm
        beta_dot = self.gamma * e
        # projeksiyon: parametreler sinirda kalsin
        alpha_dot = projection(self.alpha, alpha_dot, self.bound)
        beta_dot = projection(self.beta, beta_dot, self.bound)
        return np.concatenate([alpha_dot, beta_dot])

    def lyapunov_weight_term(self):
        # (||alpha||^2 + ||beta||^2)/gamma. Ideal degerler bilinmiyor, o yuzden
        # hata yerine agirligin kendi normu
        return (self.alpha @ self.alpha + self.beta @ self.beta) / self.gamma


# ===================== M1 : RBF agi =========================================

class M1_RBF:
    """
    Phi_hat = W' * phi(z)
    phi_i = exp( -||z - c_i||^2 / (2*width^2) )

    W_dot = gamma*phi*e' - sigma*gamma*W
    2. terim = sigma-mod: PE yoksa agirlik kaymasin diye. Bedeli: hata tam 0
    olmuyor, kucuk bir bolgede kaliyor (UUB).
    Merkezler 5x5 izgara (girdi 2 boyutlu, izgara yetiyor).
    """

    name = "M1 (RBF)"

    def __init__(self, n=2, n_centers_per_dim=5, z_range=(-3.0, 3.0),
                 width=1.0, gamma=30.0, sigma=0.01, seed=0):
        self.n = n
        grid = np.linspace(z_range[0], z_range[1], n_centers_per_dim)
        # 5x5 izgara -> 25 merkez
        cx, cy = np.meshgrid(grid, grid, indexing="ij")
        self.centers = np.stack([cx.ravel(), cy.ravel()], axis=1)  # (L, 2)
        self.L = self.centers.shape[0]
        self.width = width
        self.gamma = gamma
        self.sigma = sigma
        rng = np.random.default_rng(seed)
        self.W = rng.uniform(0.0, 0.01, size=(self.L, n))

    @property
    def n_weights(self):
        return self.L * self.n

    def pack(self):
        return self.W.ravel().copy()

    def unpack(self, w):
        self.W = w.reshape(self.L, self.n).copy()

    def _phi(self, z):
        d2 = np.sum((self.centers - z) ** 2, axis=1)
        return np.exp(-d2 / (2.0 * self.width ** 2))

    def estimate(self, x, xd, e):
        # girdi xd (x degil): makale agi xd ile besliyor, kiyas adil olsun.
        # f(x)-f(xd) farkini rho(||e||)*e terimi kapatiyor
        return self.W.T @ self._phi(xd)

    def adapt_rate(self, x, xd, e):
        phi = self._phi(xd)
        ogren = self.gamma * np.outer(phi, e)
        sizinti = self.sigma * self.gamma * self.W     # sigma-mod
        W_dot = ogren - sizinti
        return W_dot.ravel()

    def lyapunov_weight_term(self):
        return float(np.sum(self.W * self.W)) / self.gamma


# ===================== M2 : Lyapunov tabanli DNN ============================

class M2_LbDNN:
    """
    Patil vd. 2022

    Ag (denk. 3-4):
        Phi_0 = V0' * [xd; 1]
        Phi_j = Vj' * act(Phi_{j-1})     j = 1..k
        Phi_hat = Phi_k

    Guncelleme (denk. 7-8):
        Omega_j  = (Vk'*act'_k) * ... * (V_{j+1}'*act'_{j+1})
        Lambda_j = Omega_j * kron(I, v_j')      v_j = j. katmanin girdisi
        vec(Vj)_dot = proj( gamma * Lambda_j' * e )

    Backprop/egitim degil: kural, Vdot'taki capraz terim gitsin diye seciliyor.
    vec() satir satir (numpy'nin C duzeni, makalede de boyle).
    act = lrelu (DNN1) ya da tanh (DNN2)
    """

    name = "M2 (Lb-DNN)"

    def __init__(self, n=2, n_hidden=2, width=6, activation="lrelu",
                 gamma=10.0, bound=5000.0, seed=0,
                 switch_gain=True, switch_thresh=5.0, gamma_low=1.0):
        # switch_gain (makaleden): ||V_tilde|| <= 5 ise gamma = 10, degilse 1.
        # V_tilde bilinmiyor (ideal agirlik yok) -> yerine ||V_hat|| kullandim.
        self.n = n
        self.k = n_hidden                      # gizli katman sayisi
        self.activation = activation
        self.gamma = gamma
        self.bound = bound
        self.switch_gain = switch_gain
        self.switch_thresh = switch_thresh
        self.gamma_low = gamma_low

        # katman boyutlari: [n+1, width, ..., width, n]   (+1 = bias)
        self.L = [n + 1] + [width] * self.k + [n]

        rng = np.random.default_rng(seed)
        # baslangic makaledeki gibi: ic U(0,0.5), cikis U(0,0.01)
        self.V = []
        for j in range(self.k + 1):
            hi = 0.01 if j == self.k else 0.5
            self.V.append(rng.uniform(0.0, hi, size=(self.L[j], self.L[j + 1])))

        self._shapes = [v.shape for v in self.V]
        self._sizes = [v.size for v in self.V]

    @property
    def n_weights(self):
        return sum(self._sizes)

    def pack(self):
        return np.concatenate([v.ravel() for v in self.V])

    def unpack(self, w):
        idx = 0
        for j, (shp, sz) in enumerate(zip(self._shapes, self._sizes)):
            self.V[j] = w[idx: idx + sz].reshape(shp).copy()
            idx += sz

    def _act(self, y):
        """lrelu ya da tanh. Son noron bias, hep 1."""
        if self.activation == "lrelu":
            out = np.where(y >= 0.0, y, 0.01 * y)
        else:
            out = np.tanh(y)
        out = out.copy()
        out[-1] = 1.0
        return out

    def _act_grad(self, y):
        """act'(y), kosegen matris. Bias sabit -> turevi 0."""
        if self.activation == "lrelu":
            d = np.where(y >= 0.0, 1.0, 0.01)
        else:
            d = 1.0 - np.tanh(y) ** 2
        d = d.copy()
        d[-1] = 0.0
        return np.diag(d)

    def _forward(self, xd):
        """
        Ileri gecis. Ara degerleri de donuyor, guncellemede lazim:
        Phi_list = akt. oncesi, phi_list = akt. sonrasi, dphi_list = turev
        """
        xda = np.concatenate([xd, [1.0]])
        Phi_list = [self.V[0].T @ xda]            # Phi_0
        phi_list = []
        dphi_list = []
        for j in range(1, self.k + 1):
            y = Phi_list[j - 1]
            phi_list.append(self._act(y))
            dphi_list.append(self._act_grad(y))
            Phi_list.append(self.V[j].T @ phi_list[-1])
        return Phi_list[-1], Phi_list, phi_list, dphi_list, xda

    def estimate(self, x, xd, e):
        Phi, *_ = self._forward(xd)
        return Phi

    def _omega(self, j, phi_list, dphi_list):
        """
        Omega_j = cikistan j+1. katmana kadar zincir kurali
                = (Vk'*act'_k) * ... * (V_{j+1}'*act'_{j+1})
        Son katmanda (j = k) carpilacak bir sey yok -> birim matris.
        """
        M = np.eye(self.L[self.k + 1])
        for l in range(self.k, j, -1):
            M = M @ (self.V[l].T @ dphi_list[l - 1])
        return M

    def adapt_rate(self, x, xd, e):
        _, _, phi_list, dphi_list, xda = self._forward(xd)
        rates = []

        # 1) kazanc sec
        gam = self.gamma
        if self.switch_gain:
            w_norm = np.sqrt(sum(float(np.sum(v * v)) for v in self.V))
            if w_norm > self.switch_thresh:
                gam = self.gamma_low

        # 2) her katman icin ayni kural
        for j in range(self.k + 1):
            Omega = self._omega(j, phi_list, dphi_list)
            v = xda if j == 0 else phi_list[j - 1]     # katmanin girdisi
            Lam = np.kron(Omega, v.reshape(1, -1))
            V_dot = gam * (Lam.T @ e)
            # kron Vj' sirasinda veriyor, biz Vj tutuyoruz -> devrigini al
            V_dot = V_dot.reshape(self.L[j + 1], self.L[j]).T.ravel()
            rates.append(projection(self.V[j].ravel(), V_dot, self.bound))

        return np.concatenate(rates)

    def lyapunov_weight_term(self):
        return sum(float(np.sum(v * v)) for v in self.V) / self.gamma

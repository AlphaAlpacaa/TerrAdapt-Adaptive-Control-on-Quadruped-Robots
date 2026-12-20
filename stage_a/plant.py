"""
[KEY 5] Stage A tesisi (Patil vd. 2022, Bolum IV) + RK4 + projeksiyon.

    x_dot = f(x) + u ,   x 2 boyutlu
    f(x)  = [ x1*x2*tanh(x2) + sech(x1)^2 ;  sech(x1+x2)^2 - sech(x2)^2 ]
    xd(t) = [ sin(2t) ; -cos(t) ] ,   x(0) = [1 ; 2]

    kontrol (denk. 6):
    u = xd_dot - rho(||e||)*e - k1*e - ks*sgn(e) - Phi_hat ,  e = x - xd
"""

import numpy as np

def sech(z):
    """1/cosh(z). clip: buyuk z'de tasma olmasin."""
    return 1.0 / np.cosh(np.clip(z, -300.0, 300.0))


def f_true(x):
    """Gercek f(x). Kontrolcu bunu bilmiyor, ag tahmin ediyor."""
    x1, x2 = x[0], x[1]
    return np.array([
        x1 * x2 * np.tanh(x2) + sech(x1) ** 2,
        sech(x1 + x2) ** 2 - sech(x2) ** 2,
    ])


def x_desired(t):
    """Referans xd ve turevi."""
    xd = np.array([np.sin(2.0 * t), -np.cos(t)])
    xd_dot = np.array([2.0 * np.cos(2.0 * t), np.sin(t)])
    return xd, xd_dot


def rho_gain(e_norm):
    """
    rho(||e||) = 1 + 2||e|| + ||e||^2
    Makale rho'yu vermiyor, sadece "artan fonksiyon" diyor. Isi f(x)-f(xd)
    farkini kapatmak. Katsayilari ben sectim.
    """
    return 1.0 + 2.0 * e_norm + 1.0 * e_norm ** 2


def rk4_step(deriv, state, t, dt):
    """Klasik RK4, tek adim. deriv(t, state) -> turev."""
    k1 = deriv(t, state)
    k2 = deriv(t + 0.5 * dt, state + 0.5 * dt * k1)
    k3 = deriv(t + 0.5 * dt, state + 0.5 * dt * k2)
    k4 = deriv(t + dt, state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def projection(theta, y, bound):
    """
    ||theta|| <= bound kalsin. y = uygulanacak guncelleme.
    Sinirdaysa ve y disari bakiyorsa disari giden kismi at:
        y - (theta'*y)*theta / ||theta||^2
    Lyapunov ispatini bozmuyor (Lavretsky & Gibson 2011, Ek E).
    """
    n = np.linalg.norm(theta)
    if n < bound:              # icerde, dokunma
        return y
    outward = float(theta @ y)
    if outward <= 0.0:         # sinirda ama iceri gidiyor
        return y
    return y - outward * theta / (n ** 2)

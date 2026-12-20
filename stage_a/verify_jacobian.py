"""
[KEY 5] Lb-DNN guncelleme kurali dogru mu kodlandi?

Kural (Patil denk. 7-8) su turevi kullaniyor:
    Lambda_j = Omega_j * kron(I, v_j')  =  d Phi / d vec(Vj)   olmali

Bu esitlik bozuksa Vdot'taki capraz terim gitmez, ispat da gecmez.
Test: Lambda_j'yi sonlu farkla karsilastir,  (Phi(V+h) - Phi(V-h)) / 2h.
En kolay yapilan hatalar: vec sirasi (satir/sutun) ve kron'un sirasi.

Robota gecmeden once bunu calistir: hata robotta aranirsa cok zor bulunur.
"""

import numpy as np
from approximators import M2_LbDNN


def numeric_jacobian(net, xd, j, eps=1e-6):
    """Sayisal: her agirligi +-eps oynat, cikisa bak."""
    V0 = net.V[j].copy()
    rows, cols = V0.shape
    J = np.zeros((net.n, rows * cols))
    flat = V0.ravel().copy()          # satir satir
    for idx in range(rows * cols):
        up = flat.copy(); up[idx] += eps
        dn = flat.copy(); dn[idx] -= eps
        net.V[j] = up.reshape(rows, cols)
        f_up, *_ = net._forward(xd)
        net.V[j] = dn.reshape(rows, cols)
        f_dn, *_ = net._forward(xd)
        J[:, idx] = (f_up - f_dn) / (2.0 * eps)
    net.V[j] = V0
    return J


def analytic_jacobian(net, xd, j):
    """Formul: Lambda_j = kron(Omega_j, v_j')"""
    _, _, phi_list, dphi_list, xda = net._forward(xd)
    Omega = net._omega(j, phi_list, dphi_list)
    v = xda if j == 0 else phi_list[j - 1]
    Lam = np.kron(Omega, v.reshape(1, -1))

    # kron Vj' sirasinda, sayisal olan Vj sirasinda -> sutunlari cevir
    n = net.n
    Lj, Ljp1 = net.L[j], net.L[j + 1]
    Lam = Lam.reshape(n, Ljp1, Lj).transpose(0, 2, 1).reshape(n, Lj * Ljp1)
    return Lam


def main():
    print("Lb-DNN Jacobian dogrulamasi (analitik Lambda_j  vs  sonlu fark)\n")
    rng = np.random.default_rng(7)

    for activation in ["tanh", "lrelu"]:
        print(f"--- aktivasyon: {activation} ---")
        for k, width in [(1, 4), (2, 6), (3, 5)]:
            net = M2_LbDNN(n=2, n_hidden=k, width=width,
                           activation=activation, seed=3)
            ok_all = True
            for _ in range(5):
                xd = rng.uniform(-2.0, 2.0, size=2)
                for j in range(net.k + 1):
                    Ja = analytic_jacobian(net, xd, j)
                    Jn = numeric_jacobian(net, xd, j)
                    err = np.max(np.abs(Ja - Jn))
                    scale = max(np.max(np.abs(Jn)), 1e-9)
                    if err / scale > 1e-5:
                        ok_all = False
                        print(f"  k={k} w={width} katman j={j}: "
                              f"BAGIL HATA {err/scale:.2e}  <-- UYUSMUYOR")
            status = "gecti" if ok_all else "KALDI"
            print(f"  k={k} gizli katman, genislik {width}: {status}")
        print()


if __name__ == "__main__":
    main()

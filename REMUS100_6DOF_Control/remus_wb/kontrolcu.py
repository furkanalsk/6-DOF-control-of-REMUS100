"""
LQR (Bryson kuralı) ve kutup yerleştirme kontrolcüleri.
A, B: son elde edilen matrisler (tam çözüm, Jacobian; W = B, xg = yg = 0, Kprop = 0, u0 = 1.8 m/s)
Durumlar: [u v w p q r x y z phi theta psi]     Girişler: [T ds dr]

Kontrol yasası:   U = U* - K (x - x* - r)
  x*  : denge noktası (u = 1.8, z = z0, diğer her şey 0; x* = 1.8 t)
  r   : rotadan gelen referans sapması (y_ref, z_ref, psi_ref, theta_ref, r_ref)
"""
import numpy as np
import scipy.linalg as sl
from scipy.signal import place_poles
import math

D2R = np.pi / 180

A = np.array([
    [-0.18593, 0,        -0.10291, 0,  0.01135, 0,        0, 0, 0,   0,        0.01349, 0  ],
    [ 0,      -0.95941,   0,       0,  0,      -0.68194,  0, 0, 0,  -0.22080,  0,       0  ],
    [-0.00039, 0,        -0.93851, 0,  0.70657, 0,        0, 0, 0,   0,        0.02075, 0  ],
    [ 0,      -2.31674,   0,       0,  0,       2.69984,  0, 0, 0, -24.22114,  0,       0  ],
    [ 0.01343, 0,         5.41090, 0, -0.59669, 0,        0, 0, 0,   0,       -0.70930, 0  ],
    [ 0,      -5.40836,   0,       0,  0,      -0.59017,  0, 0, 0,  -0.05116,  0,       0  ],
    [ 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,    0  ],
    [ 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,    1.8],
    [ 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, -1.8, 0  ],
    [ 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,    0  ],
    [ 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,    0  ],
    [ 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,    0  ]])
B = np.zeros((12, 3))
B[:6] = [[ 0.03188,  0.04377,  0      ],
         [ 0,        0,        0.41530],
         [ 0.00007, -0.40607,  0      ],
         [ 0,        0,        1.00285],
         [-0.00230, -2.30113,  0      ],
         [ 0,        0,       -2.29585]]
C = np.eye(12)
D = np.zeros((12, 3))

# ---------------------------------------------------------------- LQR: Bryson kuralı
#   Q_ii = 1 / x_max^2,  R_jj = 1 / u_max^2   (x_max: o durum için kabul edilebilen en büyük sapma)
#                 u      v     w     p         q         r         x    y     z     phi       theta    psi
X_MAX = np.array([0.25,  0.4,  0.25, 30 * D2R, 15 * D2R, 10 * D2R, 1.0, 0.10, 0.15, 25 * D2R, 4 * D2R, 3 * D2R])
#                 T [N]  ds          dr
U_MAX = np.array([12,    13.6 * D2R, 13.6 * D2R])
# Önceki değerlerden farklar:
#   theta 12 -> 4 deg : derinlik pitch üzerinden değişir (z_dot = w - u0*theta); pitch referansı sıkı izlenince
#                       stern plane daha erken ve daha çok döner, araç istenen derinliğe hızlı oturur.
#   z     0.25 -> 0.15 m : derinlik hatası daha pahalı (0.05 m'nin altı 1 m'lik basamakta fini doyumda tutup
#                       kararsızlaştırıyor, bu yüzden 0.15 seçildi).
#   psi   10 -> 3 deg : rota açısı referansı sıkı izlenir; dönüşlerde gecikme ve tepe aşması azalır.
#   y     0.15 -> 0.10 m : yanal sapma daha pahalı.
#   ds, dr 10/12 -> 13.6 deg : R, finin gerçek sınırına göre seçildi (kontrolcü finin tamamını kullanabilir).


def K_lqr():
    Q = np.diag(1 / X_MAX ** 2); R = np.diag(1 / U_MAX ** 2)
    P = sl.solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ P)


# ---------------------------------------------------------------- kutup yerleştirme
ts_req    = 12.0   # ister: %2 yerleşme süresi <= 12 s
OS_req    = 5.0    # ister: aşma <= %5
ts_design = 8.0    # tasarım değeri (yakın kutuplar için pay bırakıldı)

_ln_os = math.log(OS_req / 100)
zeta  = -_ln_os / math.sqrt(math.pi ** 2 + _ln_os ** 2)   # 0.690
sigma = -4 / ts_design                                     # -0.5
wn    = abs(sigma) / zeta                                  # 0.725 rad/s
wd    = wn * math.sqrt(1 - zeta ** 2)                      # 0.524 rad/s

P_POLES = np.array([
    complex(sigma,  wd), complex(sigma, -wd),     # baskın çift (+0.267 ve orijindeki bir kutup)
    -1.2, -0.8,                                   # kararsızlar aynalandı (+1.192, +0.797)
    -0.6, -0.7, -0.9,                             # orijindekiler (baskın çiftin soluna)
    -0.65,                                        # ileri hız kutbu (-0.186 -> -0.65)
    -2.5997, -2.7228,                             # zaten kararlı olanlar (yerinde bırakıldı)
    complex(-1.5,  4.7), complex(-1.5, -4.7)      # roll (zeta = 0.30)
])


def K_pp():
    return place_poles(A, B, P_POLES, method="YT", maxiter=1000).gain_matrix


def kazanc(ad, dosya=""):
    if dosya:
        K = np.loadtxt(dosya, delimiter=",")
        assert K.shape == (3, 12), "K 3x12 olmalı (satırlar: T, ds, dr)"
        return K
    return K_lqr() if ad == "lqr" else K_pp()


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    for ad in ["lqr", "pp"]:
        K = kazanc(ad)
        cl = np.sort_complex(np.linalg.eigvals(A - B @ K))
        print(f"== {ad}\nK =\n{K}\nkutuplar: {np.round(cl, 3)}\nsönüm: {np.round(-cl.real / np.abs(cl), 3)}")

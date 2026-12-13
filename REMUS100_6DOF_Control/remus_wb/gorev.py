"""
Görev: 5 m derinlikte referans çubukları arasında slalom (x = 40-80 m), sonra 10 m'ye iniş ve 5 m'ye çıkış.
Rota x'e göre tanımlı (SNAME: x ileri, y sağ, z aşağı). Her fonksiyon türevleriyle birlikte döner.
"""
import numpy as np

POLE_Y = -3.0                                   # çubuk hattı (MuJoCo y = +3)
SLALOM_POLES = [50.0, 70.0, 90.0]
A_SL = 1.5                                      # çubuktan yanal geçiş mesafesi [m]
ENTRY, EXIT = (25.0, 40.0), (80.0, 95.0)
Z1, Z2 = 5.0, 10.0
DIVE, CLIMB = (120.0, 160.0), (200.0, 240.0)
X_END = 275.0


def _ss(x, a, b):
    """C2 yumuşak basamak (6s^5-15s^4+10s^3): değer, 1. ve 2. türev. Eğrilik süreklidir -> r_ref sıçramaz."""
    s = np.clip((x - a) / (b - a), 0.0, 1.0); L = b - a
    return (6 * s**5 - 15 * s**4 + 10 * s**3, (30 * s**4 - 60 * s**3 + 30 * s**2) / L,
            (120 * s**3 - 180 * s**2 + 60 * s) / L**2)


def _lat(x):
    """y(x) = w(x) * (POLE_Y - A_SL sin(pi (x-45)/10)),  w: girişte 0->1, çıkışta 1->0 (C2)."""
    x = np.atleast_1d(np.asarray(x, float))
    a, ap, app = _ss(x, *ENTRY); b, bp, bpp = _ss(x, *EXIT)
    w, wp, wpp = a - b, ap - bp, app - bpp
    k = np.pi / 10.0
    g = POLE_Y - A_SL * np.sin(k * (x - 45.0)); gp = -A_SL * k * np.cos(k * (x - 45.0)); gpp = A_SL * k**2 * np.sin(k * (x - 45.0))
    return w * g, wp * g + w * gp, wpp * g + 2 * wp * gp + w * gpp


def _smooth(x, a, b):
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * s), (0.5 * np.pi * np.sin(np.pi * s) / (b - a)) * ((x > a) & (x < b))


def ref_path(x):
    """x'e göre: y, dy/dx, d2y/dx2, z, dz/dx (skaler x için skaler döner)."""
    skaler = np.ndim(x) == 0
    y, yp, ypp = _lat(x)
    s1, d1 = _smooth(np.atleast_1d(x), *DIVE)
    s2, d2 = _smooth(np.atleast_1d(x), *CLIMB)
    z = Z1 + (Z2 - Z1) * (s1 - s2); zp = (Z2 - Z1) * (d1 - d2)
    out = (y, yp, ypp, z, zp)
    return tuple(float(o[0]) for o in out) if skaler else out


def faz(x):
    if x < ENTRY[0]:  return "duz seyir"
    if x < EXIT[1]:   return "slalom"
    if x < DIVE[0]:   return "duz seyir"
    if x < DIVE[1]:   return "10 m'ye inis"
    if x < CLIMB[0]:  return "10 m seyir"
    if x < CLIMB[1]:  return "5 m'ye cikis"
    return "5 m seyir"

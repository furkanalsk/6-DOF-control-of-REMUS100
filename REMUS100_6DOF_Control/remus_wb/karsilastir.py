"""İki koşunun (sonuc_lqr.csv, sonuc_pp.csv) karşılaştırma grafiği ve özet tablosu.
Kullanım:  python karsilastir.py      (önce iki simülasyonu çalıştırın)"""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gorev as G, model_wb as MW
from simulasyon import CI, ozet

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
for k, ad, renk in (("lqr", "LQR (temel Bryson)", "tab:blue"), ("pp", "Kutup yerleştirme", "tab:red")):
    f = os.path.join(HERE, f"sonuc_{k}.csv")
    if os.path.exists(f):
        R[k] = (np.loadtxt(f, delimiter=",", skiprows=1), ad, renk)
if not R:
    raise SystemExit("önce: python simulasyon.py --kontrolcu lqr --headless  ve  --kontrolcu pp --headless")

xs = np.linspace(0, G.X_END, 1500); yr, _, _, zr, _ = G.ref_path(xs)
fig, ax = plt.subplots(5, 1, figsize=(13, 16))
ax[0].plot(xs, yr, "k--", lw=1.5, label="referans")
ax[0].plot(G.SLALOM_POLES, [G.POLE_Y] * 4, "o", color="0.4", ms=7, label="slalom çubukları")
ax[1].plot(xs, zr, "k--", lw=1.5, label="referans")
for k, (L, ad, c) in R.items():
    x = L[:, CI["x_x"]]; t = L[:, 0]
    ax[0].plot(x, L[:, CI["x_y"]], color=c, label=ad)
    ax[1].plot(x, L[:, CI["x_z"]], color=c, label=ad)
    ax[2].plot(t, np.degrees(L[:, CI["ds"]]), color=c, label=f"{ad} δs")
    ax[3].plot(t, np.degrees(L[:, CI["dr"]]), color=c, label=f"{ad} δr")
    ax[4].plot(t, np.degrees(L[:, CI["x_phi"]]), color=c, label=f"{ad} roll")
ax[0].invert_yaxis(); ax[0].set_ylabel("y [m]"); ax[0].set_title("Üstten görünüm")
ax[1].invert_yaxis(); ax[1].set_ylabel("derinlik [m]"); ax[1].set_xlabel("x [m]")
ax[2].set_ylabel("δs [°]"); ax[3].set_ylabel("δr [°]"); ax[4].set_ylabel("roll [°]"); ax[4].set_xlabel("t [s]")
for a in ax[2:4]:
    a.axhline(13.6, color="k", ls=":", lw=0.8); a.axhline(-13.6, color="k", ls=":", lw=0.8)
for a in ax:
    a.grid(alpha=0.3); a.legend(fontsize=8, ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "karsilastirma.png"), dpi=110)

satir = [("yanal sapma maks [m]", "yanal_maks", 2), ("yanal sapma rms [m]", "yanal_rms", 2),
         ("derinlik sapması maks [m]", "derinlik_maks", 2), ("derinlik sapması rms [m]", "derinlik_rms", 2),
         ("δs maks [°]", "ds_maks", 1), ("δr maks [°]", "dr_maks", 1), ("δr doyumda [%]", "dr_doyum", 1),
         ("roll maks [°]", "roll_maks", 1), ("pitch maks [°]", "pitch_maks", 1), ("ortalama itki [N]", "T_ort", 2)]
O = {k: ozet(v[0]) for k, v in R.items()}
print(f"{'':28s}" + "".join(f"{R[k][1]:>22s}" for k in O))
for lab, key, d in satir:
    print(f"{lab:28s}" + "".join(f"{O[k][key]:>22.{d}f}" for k in O))
print(f"{'çubuğa en yakın [m]':28s}" + "".join(f"{min(O[k]['cubuk']):>22.2f}" for k in O))
print("grafik: karsilastirma.png")

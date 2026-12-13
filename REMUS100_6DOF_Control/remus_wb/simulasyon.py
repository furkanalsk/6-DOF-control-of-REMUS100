"""
REMUS 100 - MuJoCo simülasyonu: LQR (temel Bryson) ve kutup yerleştirme kontrolcüleri.

Varsayımlar: W = B, K_prop = 0, x_g = y_g = 0, u0 = 1.8 m/s.
Hareket denklemleri: Prestero 6 SD (model_wb.py, RK4, 200 Hz) - A ve B bu modelin doğrusallaştırması.
Kontrolcü: 100 Hz, U = U* - K (x - x* - r), bütün durumlar ölçülüyor (C = I).
Finler: ±13.6° sınır, servo hızı 60°/s.  Renkler: delta_s SARI, delta_r TURUNCU.

İki kontrolcüyü aynı anda izlemek için iki ayrı terminalde:
    python simulasyon.py --kontrolcu lqr
    python simulasyon.py --kontrolcu pp
Diğer kullanımlar:
    python simulasyon.py --kontrolcu lqr --headless            # pencere yok: CSV + grafik
    MUJOCO_GL=egl python simulasyon.py --kontrolcu pp --video pp.mp4
    python simulasyon.py --kontrolcu pp --K-dosya K_matlab.csv  # MATLAB'daki K ile (satırlar T, ds, dr)
    python karsilastir.py                                       # iki koşunun karşılaştırma grafiği
Seçenekler: --hiz 2 (zaman hızlandırma), --gurultu (sensör gürültüsü), --akinti 0,0.1,0
"""
import os, sys, time, argparse, subprocess

# VS Code (snap) terminali eski GTK/GIO yollarını ortama ekler; MuJoCo penceresi açılırken çökebilir.
# Yalnızca "snap" içeren değişkenler temizlenir (normal terminalde hiçbir etkisi yoktur).
for _k in ("GTK_PATH", "GTK_EXE_PREFIX", "GTK_IM_MODULE_FILE", "GIO_MODULE_DIR", "GSETTINGS_SCHEMA_DIR",
           "LOCPATH", "GDK_PIXBUF_MODULE_FILE", "GDK_PIXBUF_MODULEDIR"):
    if "snap" in os.environ.get(_k, ""):
        os.environ.pop(_k, None)
if "snap" in os.environ.get("XDG_DATA_DIRS", ""):
    os.environ["XDG_DATA_DIRS"] = ":".join(p for p in os.environ["XDG_DATA_DIRS"].split(":") if "snap" not in p) \
        or "/usr/local/share:/usr/share"

import numpy as np
import mujoco
import model_wb as MW
import kontrolcu as KC
import gorev as G

HERE = os.path.dirname(os.path.abspath(__file__))
D2R = np.pi / 180
DT_C, DT_P = 0.01, 0.005                    # kontrol 100 Hz, fizik 200 Hz
FIN_HIZ = 60 * D2R                           # servo hız sınırı [rad/s]
T_MIN, T_MAX = 0.0, MW.TRIM_T + 10.0
SIG = np.array([0.01, 0.01, 0.01, 0.05 * D2R, 0.05 * D2R, 0.05 * D2R, 0.5, 0.5, 0.02, 0.2 * D2R, 0.2 * D2R, 0.5 * D2R])
ADLAR = {"lqr": "LQR (temel Bryson)", "pp": "Kutup yerlestirme"}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ============================================================== kontrolcü
class Kontrolcu:
    def __init__(self, K):
        self.K = K
        self.Xs, self.Us = MW.trim()
        self.r = np.zeros(12)

    def referans(self, x_abs):
        yr, yp, ypp, zr, zp = G.ref_path(x_abs)
        r = np.zeros(12)
        r[5] = MW.U0 * ypp / (1 + yp ** 2) ** 1.5          # dönüş hızı (rota eğriliği)
        r[7] = yr                                          # yanal konum
        r[8] = zr - MW.Z0                                  # derinlik
        r[10] = -np.arctan(zp)                             # iniş / çıkış eğimi için pitch
        r[11] = np.arctan(yp)                              # rota teğeti
        return r

    def __call__(self, t, y):
        xs = self.Xs.copy(); xs[6] = MW.U0 * t             # x* = 1.8 t
        self.r = self.referans(y[6])
        e = y - xs - self.r; e[11] = wrap(e[11])
        return self.Us - self.K @ e


# ============================================================== araç (fizik + fin servoları)
class Arac:
    def __init__(self, current=None):
        self.X, U = MW.trim()
        self.fin = np.zeros(2)                             # gerçek fin açıları [ds, dr]
        self.T = U[0]
        self.current = current
        self.prop = 0.0

    def adim(self, Ucmd):
        T = float(np.clip(Ucmd[0], T_MIN, T_MAX))
        hedef = np.clip(Ucmd[1:], -MW.DSMAX, MW.DSMAX)
        self.fin += np.clip(hedef - self.fin, -FIN_HIZ * DT_C, FIN_HIZ * DT_C)   # servo hız sınırı
        self.T = T
        for _ in range(int(round(DT_C / DT_P))):
            self.X = MW.rk4(self.X, np.array([T, self.fin[0], self.fin[1]]), DT_P, self.current)
        self.prop += 30.0 * DT_C * np.sqrt(max(T, 0))
        return np.array([T, self.fin[0], self.fin[1]])


# ============================================================== MuJoCo sahnesi
def ned_to_mj(p):
    return np.array([p[0], -p[1], -p[2]])


class Sahne:
    TT = np.diag([1.0, -1.0, -1.0])

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "remus100_wb.xml"))
        self.d = mujoco.MjData(self.m)
        self.bid = self.m.body("remus100").id
        j = lambda n: self.m.joint(n).qposadr[0]
        self.q_ep, self.q_es = j("elevator_port"), j("elevator_starboard")
        self.q_ru, self.q_rl = j("rudder_upper"), j("rudder_lower")
        self.q_pr = j("prop_spin")
        xs = np.arange(0.0, G.X_END + 0.1, 1.5)
        yr, _, _, zr, _ = G.ref_path(xs)
        self.ref_pts = [ned_to_mj((a, b, c)) for a, b, c in zip(xs, yr, zr)]

    def guncelle(self, arac):
        X = arac.X
        R = self.TT @ MW.J1(X[9:12]) @ self.TT               # NED gövde -> MuJoCo gövde
        quat = np.zeros(4); mujoco.mju_mat2Quat(quat, R.flatten())
        self.d.qpos[0:3] = ned_to_mj(X[6:9]); self.d.qpos[3:7] = quat
        ds, dr = arac.fin
        self.d.qpos[self.q_ep], self.d.qpos[self.q_es] = ds, -ds   # SARI: arka kenar aşağı = +ds
        self.d.qpos[self.q_ru], self.d.qpos[self.q_rl] = dr, -dr   # TURUNCU: arka kenar iskeleye = +dr
        self.d.qpos[self.q_pr] = arac.prop
        mujoco.mj_forward(self.m, self.d)

    @staticmethod
    def _kapsul(scn, p0, p1, rgba, w):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.asarray(p0, float), np.asarray(p1, float))
        scn.ngeom += 1

    def ciz(self, scn, iz):
        for a, b in zip(self.ref_pts[:-1], self.ref_pts[1:]):
            self._kapsul(scn, a, b, (0.1, 0.9, 1.0, 0.85), 0.025)          # referans rota: camgöbeği
        for xp in G.SLALOM_POLES:
            self._kapsul(scn, (xp, -G.POLE_Y, -6.0), (xp, -G.POLE_Y, -4.0), (0.9, 0.1, 0.1, 1), 0.07)
        for a, b in zip(iz[:-1], iz[1:]):
            self._kapsul(scn, a, b, (0.2, 1.0, 0.2, 0.9), 0.02)            # gerçek iz: yeşil


def panel(ad, t, X, U, kc):
    yr, zr = kc.r[7], kc.r[8] + MW.Z0
    sol = ("Kontrolcu\nZaman\nFaz\nx\ny (ref)\nDerinlik (ref)\nRota (ref)\nRoll / Pitch\n"
           "delta_s  [SARI]\ndelta_r  [TURUNCU]\nItki")
    sag = (f"{ad}\n{t:6.1f} s\n{G.faz(X[6])}\n{X[6]:6.1f} m\n{X[7]:+5.2f} ({yr:+5.2f}) m\n"
           f"{X[8]:5.2f} ({zr:5.2f}) m\n{np.degrees(X[11]):+6.1f} ({np.degrees(kc.r[11]):+6.1f}) deg\n"
           f"{np.degrees(X[9]):+5.1f} / {np.degrees(X[10]):+5.1f} deg\n{np.degrees(U[1]):+6.1f} deg\n"
           f"{np.degrees(U[2]):+6.1f} deg\n{U[0]:5.2f} N")
    return sol, sag


# ============================================================== ana döngü
def calistir(a):
    K = KC.kazanc(a.kontrolcu, a.K_dosya)
    ad = ADLAR[a.kontrolcu] + (" (dosyadan K)" if a.K_dosya else "")
    print(f"{ad}\nK =\n{np.round(K, 4)}\nkapali cevrim kutuplari: {np.round(np.sort_complex(np.linalg.eigvals(KC.A - KC.B @ K)), 3)}")
    current = [float(s) for s in a.akinti.split(",")] if a.akinti else None
    arac, kc, sahne = Arac(current), Kontrolcu(K), Sahne()
    rng = np.random.default_rng(a.seed)
    log, iz = [], []
    st = dict(t=0.0, k=0, U=np.array([MW.TRIM_T, 0, 0]))

    def tick():
        y = arac.X.copy()
        if a.gurultu:
            y = y + SIG * rng.standard_normal(12)
        Ucmd = kc(st["t"], y)
        st["U"] = arac.adim(Ucmd)
        if st["k"] % 50 == 0:
            iz.append(ned_to_mj(arac.X[6:9]))
        log.append(np.concatenate([[st["t"]], arac.X, kc.r, Ucmd, st["U"]]))
        st["t"] += DT_C; st["k"] += 1
        if st["k"] % 100 == 0 and not a.sessiz:
            X = arac.X
            print(f"\r[{a.kontrolcu}] t={st['t']:6.1f}s  x={X[6]:6.1f}  y={X[7]:+5.2f}({kc.r[7]:+5.2f})  "
                  f"z={X[8]:5.2f}({kc.r[8] + MW.Z0:5.2f})  ds={np.degrees(st['U'][1]):+5.1f}  "
                  f"dr={np.degrees(st['U'][2]):+5.1f}  T={st['U'][0]:4.1f}   ", end="", flush=True)

    bitti = lambda: arac.X[6] >= G.X_END or st["t"] > a.sure

    if a.video:
        W_, H_ = 1280, 720
        r = mujoco.Renderer(sahne.m, H_, W_)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = sahne.bid
        cam.distance, cam.elevation, cam.azimuth = a.mesafe, -30, 25
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 19)
        except Exception:
            font = ImageFont.load_default()
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{W_}x{H_}", "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                                 "yuv420p", "-crf", "23", "-preset", "veryfast", a.video], stdin=subprocess.PIPE)
        sonraki = 0.0
        while not bitti():
            tick()
            if st["t"] >= sonraki:
                sonraki += a.hiz / 25
                sahne.guncelle(arac); r.update_scene(sahne.d, cam); sahne.ciz(r.scene, iz)
                img = Image.fromarray(r.render()); dr_ = ImageDraw.Draw(img)
                sol, sag = panel(ad, st["t"], arac.X, st["U"], kc)
                dr_.rectangle([8, 8, 560, 268], fill=(0, 0, 0))
                dr_.multiline_text((16, 14), sol, fill=(255, 255, 255), font=font, spacing=3)
                dr_.multiline_text((250, 14), sag, fill=(255, 255, 255), font=font, spacing=3)
                # fin göstergeleri
                for i, (lab, col, val) in enumerate([("ds", (255, 230, 0), st["U"][1]), ("dr", (255, 115, 0), st["U"][2])]):
                    y0 = H_ - 90 + i * 40; x0 = 120
                    dr_.text((16, y0 - 4), lab, fill=col, font=font)
                    dr_.rectangle([x0, y0, x0 + 400, y0 + 20], outline=(200, 200, 200))
                    dr_.line([x0 + 200, y0, x0 + 200, y0 + 20], fill=(200, 200, 200))
                    w = int(200 * val / MW.DSMAX)
                    dr_.rectangle([x0 + 200 + min(0, w), y0 + 3, x0 + 200 + max(0, w), y0 + 17], fill=col)
                dr_.text((560, H_ - 30), "camgobegi: referans  yesil: iz  kirmizi: slalom",
                         fill=(255, 255, 255), font=font)
                proc.stdin.write(np.asarray(img).tobytes())
        proc.stdin.close(); proc.wait()
        print("\nvideo:", a.video)
    elif a.headless:
        while not bitti():
            tick()
    else:
        from mujoco import viewer as mjviewer
        with mjviewer.launch_passive(sahne.m, sahne.d, show_left_ui=False, show_right_ui=False) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; v.cam.trackbodyid = sahne.bid
            v.cam.distance, v.cam.elevation, v.cam.azimuth = a.mesafe, -30, 25
            t0 = time.time(); kaydedildi = False
            while v.is_running():
                kare = time.time()
                if not bitti():
                    # simülasyonu duvar saatine yetiştir (çizim ne kadar sürerse sürsün gerçek zamanda kalır)
                    hedef = (kare - t0) * a.hiz
                    n = 0
                    while st["t"] < hedef and not bitti() and n < 300:
                        tick(); n += 1
                    if n == 300:                                   # bilgisayar yetişemiyorsa geri kalmayı kabul et
                        t0 = kare - st["t"] / a.hiz
                elif not kaydedildi:
                    print("\nGOREV TAMAMLANDI - pencereyi kapatabilirsiniz")
                    kaydet(np.array(log), a); kaydedildi = True    # pencere açıkken kaydet
                with v.lock():
                    sahne.guncelle(arac)
                    v.user_scn.ngeom = 0
                    sahne.ciz(v.user_scn, iz)
                # set_texts görüntüleyici kilidini kendisi bekler: v.lock() İÇİNDE çağrılırsa pencere
                # kilitlenir ("yanıt vermiyor / force quit"). Bu yüzden kilidin DIŞINDA çağrılıyor.
                if hasattr(v, "set_texts"):
                    sol, sag = panel(ad + ("  [BITTI]" if kaydedildi else ""), st["t"], arac.X, st["U"], kc)
                    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, sol, sag))
                v.sync()
                time.sleep(max(0.0, 1 / 30 - (time.time() - kare)))  # ~30 kare/s, pencereye nefes aldır
            if not kaydedildi and log:
                kaydet(np.array(log), a)                           # pencere erken kapatıldıysa da kaydet
        return None
    print()
    return np.array(log)


# ============================================================== kayıt + özet
COLS = (["t"] + [f"x_{n}" for n in "u v w p q r x y z phi theta psi".split()]
        + [f"r_{n}" for n in "u v w p q r x y z phi theta psi".split()]
        + ["T_cmd", "ds_cmd", "dr_cmd", "T", "ds", "dr"])
CI = {c: i for i, c in enumerate(COLS)}


def ozet(L):
    c = lambda n: L[:, CI[n]]
    x, y, z = c("x_x"), c("x_y"), c("x_z")
    yr, _, _, zr, _ = G.ref_path(x)
    cub = []
    for xp in G.SLALOM_POLES:
        if x.max() >= xp:
            i = np.argmin(abs(x - xp)); cub.append(np.hypot(x[i] - xp, y[i] - G.POLE_Y))
    doyum = lambda s: 100 * np.mean(np.abs(c(s)) >= MW.DSMAX - 1e-6)
    return dict(sure=L[-1, 0], yanal_maks=np.max(abs(y - yr)), yanal_rms=np.sqrt(np.mean((y - yr) ** 2)),
                derinlik_maks=np.max(abs(z - zr)), derinlik_rms=np.sqrt(np.mean((z - zr) ** 2)),
                cubuk=cub, ds_maks=np.degrees(np.max(abs(c("ds")))), dr_maks=np.degrees(np.max(abs(c("dr")))),
                ds_doyum=doyum("ds"), dr_doyum=doyum("dr"),
                roll_maks=np.degrees(np.max(abs(c("x_phi")))), pitch_maks=np.degrees(np.max(abs(c("x_theta")))),
                T_ort=np.mean(c("T")))


def grafik(L, ad, fname):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = lambda n: L[:, CI[n]]
    xs = np.linspace(0, G.X_END, 1500); yr, _, _, zr, _ = G.ref_path(xs)
    fig, ax = plt.subplots(4, 1, figsize=(13, 13), gridspec_kw=dict(height_ratios=[1.3, 1, 1, 1]))
    a = ax[0]
    a.plot(xs, yr, "c-", lw=2.2, label="referans rota"); a.plot(c("x_x"), c("x_y"), "g-", lw=1.5, label="gerçek iz")
    pol = np.arange(0, 300, 10.0); a.plot(pol, np.full_like(pol, G.POLE_Y), "o", color="0.5", ms=4, label="çubuklar")
    a.plot(G.SLALOM_POLES, [G.POLE_Y] * 4, "ro", ms=7, label="slalom çubukları")
    a.set_xlim(0, G.X_END); a.invert_yaxis(); a.set_ylabel("y [m]"); a.set_title(f"{ad} - üstten görünüm"); a.legend(fontsize=8, ncol=4)
    a = ax[1]
    a.plot(xs, zr, "c-", lw=2.2, label="referans"); a.plot(c("x_x"), c("x_z"), "g-", lw=1.5, label="gerçek")
    a.invert_yaxis(); a.set_xlim(0, G.X_END); a.set_xlabel("x [m]"); a.set_ylabel("derinlik [m]"); a.legend(fontsize=8)
    a = ax[2]
    a.plot(c("t"), np.degrees(c("ds")), color="#e6c800", lw=1.4, label=r"$\delta_s$ (sarı)")
    a.plot(c("t"), np.degrees(c("dr")), color="#ff7300", lw=1.4, label=r"$\delta_r$ (turuncu)")
    a.axhline(13.6, color="r", ls="--", lw=0.8); a.axhline(-13.6, color="r", ls="--", lw=0.8)
    a.set_ylabel("fin [°]"); a.legend(fontsize=8)
    a = ax[3]
    a.plot(c("t"), np.degrees(c("x_phi")), label="roll φ"); a.plot(c("t"), np.degrees(c("x_theta")), label="pitch θ")
    a.plot(c("t"), c("T") - MW.TRIM_T, label="ΔT [N]"); a.set_xlabel("t [s]"); a.legend(fontsize=8)
    for a in ax: a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fname, dpi=110); plt.close(fig)


def kaydet(L, a):
    out = os.path.join(HERE, f"sonuc_{a.kontrolcu}")
    np.savetxt(out + ".csv", L, delimiter=",", header=",".join(COLS), comments="", fmt="%.6g")
    grafik(L, ADLAR[a.kontrolcu], out + ".png")
    o = ozet(L)
    print(f"süre {o['sure']:.0f} s | yanal sapma maks {o['yanal_maks']:.2f} m, rms {o['yanal_rms']:.2f} m | "
          f"derinlik sapması maks {o['derinlik_maks']:.2f} m, rms {o['derinlik_rms']:.2f} m")
    print("çubuklara en yakın mesafe [m]:", np.round(o["cubuk"], 2))
    print(f"fin maks: ds {o['ds_maks']:.1f}° (doyumda %{o['ds_doyum']:.1f}), dr {o['dr_maks']:.1f}° (doyumda %{o['dr_doyum']:.1f}) | "
          f"roll maks {o['roll_maks']:.1f}°, pitch maks {o['pitch_maks']:.1f}° | ortalama itki {o['T_ort']:.2f} N")
    print("kaydedildi:", out + ".csv", out + ".png", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kontrolcu", choices=["lqr", "pp"], default="lqr")
    p.add_argument("--K-dosya", type=str, default="")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--video", type=str, default="")
    p.add_argument("--hiz", type=float, default=1.0, help="zaman hızlandırma (pencere ve video)")
    p.add_argument("--mesafe", type=float, default=7.0, help="kamera uzaklığı [m]")
    p.add_argument("--sure", type=float, default=400.0)
    p.add_argument("--gurultu", action="store_true")
    p.add_argument("--akinti", type=str, default="")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--sessiz", action="store_true")
    a = p.parse_args()
    L = calistir(a)
    if L is not None:
        kaydet(L, a)

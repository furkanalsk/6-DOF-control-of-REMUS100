# REMUS 100 – LQR ve Kutup Yerleştirme, MuJoCo karşılaştırması

**Varsayımlar:** W = B, K_prop = 0, x_g = y_g = 0, u0 = 1.8 m/s, giriş sırası [T δs δr].
**Renkler:** δs (yatay finler) SARI, δr (dikey finler) TURUNCU.

## Dosyalar
| dosya | içerik |
|---|---|
| `model_wb.py` | Prestero 6 SD doğrusal olmayan model (tam M⁻¹, RK4), denge noktası, sayısal Jacobian |
| `kontrolcu.py` | Son A, B, C = I₁₂, D = 0; temel Bryson LQR (K_lqr) ve kutup yerleştirme (K_pp) |
| `gorev.py` | Slalom (x = 50, 60, 70, 80 m çubukları) + 5 → 10 → 5 m derinlik rotası |
| `simulasyon.py` | Simülasyon + MuJoCo görüntüsü + CSV/grafik kaydı |
| `karsilastir.py` | İki koşunun karşılaştırma grafiği ve tablosu |
| `remus100_wb.xml`, `meshes/` | Sahne ve araç |

## İki terminalde aynı anda çalıştırma
```bash
pip install mujoco numpy scipy matplotlib pillow
# Terminal 1
python simulasyon.py --kontrolcu lqr
# Terminal 2
python simulasyon.py --kontrolcu pp
```
İki pencere açılır; ikisi de gerçek zamanda ilerler, böylece aynı anı yan yana izlersiniz.
Pencereler üst üste açılırsa birini kenara sürükleyin. Daha hızlı izlemek için `--hiz 2`.
Kapanınca her terminal `sonuc_lqr.csv / .png` veya `sonuc_pp.csv / .png` yazar; ardından
`python karsilastir.py` → `karsilastirma.png`.

Seçenekler: `--headless` (pencere yok), `--video dosya.mp4` (MUJOCO_GL=egl ile),
`--K-dosya K.csv` (MATLAB'da `writematrix(K,'K.csv')` ile kaydedilen 3×12 K), `--gurultu`
(sensör gürültüsü), `--akinti 0,0.1,0` (m/s, NED), `--mesafe 5` (kamera).

## Nasıl çalışıyor
* Araç hareketi Prestero denklemlerinden (A ve B'nin türetildiği model) RK4 ile 200 Hz'de hesaplanıyor; MuJoCo
  3B sahne ve görüntüleme için kullanılıyor (konum/yönelim ve fin açıları her adımda MuJoCo'ya yazılıyor).
* Kontrol 100 Hz: `U = U* − K (x − x* − r)`, U* = [5.2488 N, 0, 0], x* = trim (x ekseni boyunca hata
  sıfır alınıyor: x durumu ileri konumdur, izlenmiyor).
* Referanslar birbiriyle tutarlı: ψ_ref = atan(dy/dx), r_ref = 1.8·eğrilik, θ_ref = −atan(dz/dx), y_ref, z_ref.
  Rota eğriliği sürekli (C2), bu yüzden dümende ani sıçrama yok.
* Fin sınırı ±13.6°, servo hızı 60°/s; itki 0 – 15.25 N.

## Sonuçlar (bu paketteki koşu)
| | LQR (temel Bryson) | Kutup yerleştirme |
|---|---|---|
| yanal sapma maks / rms [m] | 0.67 / 0.18 | 0.84 / 0.21 |
| derinlik sapması maks / rms [m] | 0.19 / 0.07 | 0.94 / 0.36 |
| δr maks [°] | 10.4 | 12.6 |
| δs maks [°] | 1.6 | 1.6 |
| roll maks [°] | 3.0 | 3.3 |
| çubuğa en yakın [m] | 1.31 | 1.21 |

## Görev bitince
Pencere kapanmaz, panelde `[BITTI]` yazar ve sonuçlar o anda kaydedilir; iki aracın son durumunu
karşılaştırdıktan sonra pencereyi kapatın. Pencereyi erken kapatırsanız o ana kadarki kayıt yazılır.

## Ubuntu notu
VS Code (snap) terminalinde pencere açılmazsa: `env -i HOME=$HOME DISPLAY=$DISPLAY PATH=$PATH python simulasyon.py ...`
(`simulasyon.py` snap GTK değişkenlerini zaten temizliyor.)

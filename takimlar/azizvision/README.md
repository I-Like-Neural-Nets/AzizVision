# AzizVision

Sabit sokak ve yaya geçidi kamerasında yayanın 17 eklemli gelecek pozunu (yeşil hayalet iskelet) ve yaklaşan aracın rotasını 0,5–2,0 saniye ileri tahmin ederek çevrimdışı proaktif çarpışma uyarısı (TTC) üreten Edge AI sistemi.

## Problem ve kullanım senaryosu

Yaya geçitlerinde ve dar sokaklarda klasik kamera sistemleri yalnızca yayanın o anki kutusunu tespit eder; yayanın kaldırımda duracağını mı yoksa yaklaşan bir aracın şeridine adım atacağını mı ayırt edemez. Bu gecikme, 40–50 km/sa hızla gelen bir araç için kritik fren mesafesinin kaybedilmesine yol açar.

AzizVision, bulut gecikmesi ve gizlilik riski olmadan tamamen **T3 Gemstone O1** kartı üzerinde çevrimdışı çalışır. Kalça yönelimi, omuz dönüşü ve adım ivmesini analiz ederek yayanın +0,5 s, +1,0 s ve +2,0 s sonraki 17 eklemli iskeletini (yeşil hayalet iskelet) ve aracın tahmini rotasını çıkarır; şerit poligonu üzerinde kesişim (TTC) öngördüğünde erken uyarı verir.

## Donanım düzeneği

- **Hedef kart:** T3 Gemstone O1 (TI AM67A / J722S — 4× Cortex-A53, 2× C7x DSP + MMA, 4 TOPS INT8).
- **Kamera:** Sabit sokak/yaya geçidi konumuna yerleştirilmiş USB UVC veya MIPI CSI RGB kamera (20 FPS, 640×360 / 640×480 yerel okuma).
- **İşletim sistemi ve SDK:** T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai 11.0` (`edgeai-tidl-tools 11_00_06_00`).
- **Ağ:** Çıkarım ve değerlendirme sırasında %100 çevrimdışı (sıfır bulut/sunucu bağlantısı).

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (referans OS'taki TI onnxruntime, numpy ve opencv korunur)
pip install -r takimlar/azizvision/requirements.txt

# İsteğe bağlı: T3-GEM-O1 üzerinde TIDL 11.0 (11_00_06_00) derlemesi
python3 takimlar/azizvision/training/tidl_derle.py \
  --onnx takimlar/azizvision/model/simlpe_2d.onnx \
  --cikti-dir takimlar/azizvision/model/simlpe_2d_tidl --tensor-bits 16

# Canlı uygulamayı çalıştırma (C7x için root gerekir)
# Varsayılanlar: titreme telafisi otomatik, araç tespiti 2 karede bir, iki aşamalı boru hattı
cd takimlar/azizvision && sudo python3 src/canli.py --kaynak 0 --model-dir model --maksimum-hiz
#   --seri                     en düşük gecikme (boru hattı kapalı)
#   --titreme-telafi kapali    kamera hareketi telafisini kapat
#   --arac-aralik 1            araç tespiti her karede
#   --poz-aralik 2             poz tespitini iki karede bir çalıştır
#   --hizli                    poz=2, araç=3 karede bir; düşük gecikmeli hızlı profil
#   --maksimum-hiz              poz=3, araç=5 karede bir; en yüksek verim profili

# Hız profilleri geniş görüntüyü 640 px'e küçültür, tahmin geçmişini modelin 20 Hz zaman tabanına
# yeniden örnekler ve iki TIDL C7x'ine dağıtır; arada son iz/Kalman kullanılır.
# 2. C7x açılamazsa otomatik olarak C7x-1'e, TIDL açılamazsa CPU'ya döner. Doğruluğu O1'de ölçün.
# Kamera FPS'i yanlış okunuyorsa --fps ile kaynak hızını verin; --model-fps eğitim hızıdır (20).

# Uzun süreli uçtan uca stres testi (4 yaya, tam sistem)
sudo python3 src/stres_testi.py --kare 2000 --yaya 4 --maksimum-hiz --boru

# test-seti/ ile çevrimdışı değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim azizvision
```

Canlı hat hız profilleri, algılama aralıkları, C7x çekirdek ataması ve O1 ölçüm adımları için [performans yöntemleri](docs/PERFORMANS_YONTEMLERI.md) notuna bakın.

## Model

- **Mimari:** Üç aşamalı hibrit hat: (1A) `YOLOX-s-human-pose-ti-lite` (640×640, 17 COCO eklem, 274/274 C7x düğümü), (1B) `YOLOX-nano-lite` (416×416, araç tespiti, 283/283 C7x düğümü), (2B) özel eğitimli 2B `siMLPe` DCT-MLP (`SiMLPe2D`, 96 kanal × 4 blok, 231.010 parametre, girdi/çıktı `(1, 34, 1, 24)` 4B NCHW, yalnızca `Conv`, `Relu`, `Add`, **43/43 %100 C7x düğümü**) + (2A/3) Singer sönümlü ivme Kalman filtresi, ağaç sıralı kemik uzunluğu projeksiyonu ve şerit poligonu TTC motoru.
- **Model biçimi:** ONNX (opset 13, statik `(1, 34, 1, 24)`) + T3-GEM-O1 için `edgeai-tidl-tools 11_00_06_00` 16-bit derleme artefaktları (`model/simlpe_2d_tidl/`, 2,0 MB).
- **Model dosyaları:** Özel eğitilmiş `model/simlpe_2d.onnx` (907 KB), `model/simlpe_2d_tidl/` (43/43 C7x, 1 alt-graf) ve `model/kalibrasyon.json` doğrudan `takimlar/azizvision/model/` klasöründedir; `YOLOX-Pose` (`ONR-KD-7060`) ve `YOLOX-Nano` (`ONR-OD-8200`) referans O1 SDK'daki `/opt/model_zoo/` altında TIDL 11.0 derlenmiş olarak hazırdır.
- **Görev türü:** 2B insan poz öngörüsü (17 eklem, +0,5/+1,0/+2,0 sn) + araç yörünge tahmini ve proaktif TTC çarpışma uyarısı.
- **Başarım metriği ve gerekçesi:** Birincil metrik **`N-MPJPE@1.0s`** (gövde boyuna göre normalize ortalama eklem konum hatası, düşük daha iyi). Yayanın 1 saniye sonraki duruş ve adım yönünü kameraya olan uzaklıktan bağımsız ölçtüğü için doğrudan erken uyarı kalitesini yansıtır; `bone_len_err_pct` ve `ttc_warning_f1` ile desteklenir.
- **Eğitim verisi:** Açık lisanslı **CMU MoCap** (2.548 BVH dosyası → 4 sanal sokak kamerası açısı, 20 FPS, özne-ayrık **97.364 eğitim / 20.928 doğrulama** DCT penceresi) ve **JAAD gerçek sokak videoları** (CC BY 4.0, 346 klip, 1920×1080). JAAD'de her yaya kutusu kırpılıp kendi `YOLOX-s-pose` modelimizle 17 eklem çıkarılmış (`training/jaad_poz_cikar.py`), izler kalite filtresinden geçirilip 30→20 FPS'e örneklenmiştir (`training/jaad_poz_pencere.py`). JAAD'in resmî video-ayrık bölümü kullanılır: **7.882 eğitim** (200 video), **297 doğrulama** (29 video), **1.337 test** (117 video) penceresi. Böylece model, ileride sahada göreceği dedektör gürültüsünü taşıyan gerçek yürüyüşlerle eğitilir. Depoya yalnız sayısal eklem koordinatları girer; görüntü, yüz ya da kişisel veri girmez. Ön işlenmiş CMU paketi GitHub Release `data-v1` olarak paylaşılmıştır.
- **Test verisi:** `takimlar/azizvision/test-seti/` iki kaynaktan oluşur. (1) 5 kontrollü sentetik senaryo × 80 kare = **400 kare** (640×360 JPG, araç ve TTC olayları içerir; `dizi_001..005`). (2) **JAAD resmî test bölümünden 24 gerçek video dizisi** (14 video, 1.803 kare @20 FPS, `dizi_101..124`). Bu diziler sabit kameralıdır, yani yalnız ego aracın durduğu anlar seçilmiştir (kavşak kamerası senaryosu). Seçim kuralları önceden sabitlendi (`training/gercek_test_seti_uret.py`) ve yalnız `etiketler.json` (sayısal eklemler) içerir, görüntü içermez. Hiçbir test videosu eğitimde ya da model seçiminde kullanılmamıştır. `degerlendir.sh`, kaynak bazlı metrikleri (`sentetik_*`, `jaad_gercek_*`) `ek_metrikler` altında ayrıca raporlar.
- **Eğitim süreci:** `training/egit_ongorucu.py` ile PyTorch üzerinde (RTX 4060) eğitilmiştir: 15 epoch, AdamW (`lr=1.5e-3`, CosineAnnealingLR) ve fizik-bilgili kayıp (`L = L_pos + 0.5*L_vel + 0.3*L_bone + 0.1*L_acc`). Eğitim verisi CMU ile 4 kez tekrarlanan JAAD eğitim pencerelerinin karışımıdır. En iyi epoch, **JAAD gerçek-video doğrulama** `N-MPJPE@1.0s` değerine göre seçilir. Singer Kalman parametreleri (α, σ ölçeği, R çarpanı; 36 aday) yine yalnız JAAD doğrulamasında seçilmiştir (`training/gercek_kalibre.py`). Split-conformal `q90` belirsizlik eşikleri `training/kalibre_et.py` ile hesaplanır. Gerçek videoda, kökü de içeren tam hata için ayrı bir kalibrasyon yapılmıştır; JAAD testinde %88,6 kapsama verir (hedef %90).
- **Hızlandırıcıya derleme:** `training/tidl_derle.py` ile `edgeai-tidl-tools 11_00_06_00` (AM67A araç seti, WSL Ubuntu 22.04) kullanılarak **16-bit** (`--tensor-bits 16`) derlenmiştir (`model/simlpe_2d_tidl/`). Kalibrasyon seti 64 penceredir: girdi ve çıktı tepe değerine göre seçilmiş 24 uç pencere + 40 rastgele CMU/JAAD eğitim penceresi. INT8 ile 16-bit TIDL PC emülatöründe karşılaştırıldı; emülatörün sonucu kart ölçümüyle birebir aynıdır (0.52871). INT8, gerçek videoda ML kazancının yaklaşık üçte ikisini siliyordu (aşağıdaki nicemleme satırına bakın). Doğrulanan `allowedNode.txt` çıktısı: **43 / 43 düğüm C7x DSP, 0 CPU düğümü, 1 alt-graf**.
- **Hızlandırıcıda / CPU'da çalışan kısım:** `YOLOX-Pose`, `YOLOX-Nano` ve `simlpe_2d.onnx` C7x/MMA hızlandırıcısında (`TIDLExecutionProvider`); çoklu takipçi, Singer Kalman, kemik projeksiyonu ve TTC poligon kesişimi (<1 ms) Cortex-A53 CPU üzerinde çalışır.
- **Hazır model kullanıldıysa:** Ön uç tespit için TI Edge AI Model Zoo (Apache-2.0) `YOLOX-s-human-pose-ti-lite` ve `YOLOX-nano-lite` kullanılır; ana öngörü modeli `simlpe_2d.onnx` sıfırdan tarafımızca eğitilmiştir.

## Sonuçlar

Gerçek **T3 Gemstone O1 (`o1-04`, TI AM67A / J722S, `t3-gem-o1-edgeai 11.0`)** kartı üzerinde ağ-izole `sudo python3 olcum/calistir.py --takim azizvision` (`basarili`, `tidl_c7x_aktif = 1`) ile elde edilen resmî sonuçlar:

| Metrik | Değer (T3-GEM-O1 `TIDLExecutionProvider` — Resmî `olcum/calistir.py`) |
|---|---|
| `N-MPJPE@1.0s` (AzizVision Hibrit, 16-bit C7x; 5 sentetik + 24 gerçek dizi, 118 pencere) | **0.52370** (FP32 CPU: 0.50349) |
| `N-MPJPE@0.5s` / `@2.0s` (16-bit C7x) | **0.26813** / **1.31198** |
| ↳ Yalnız sentetik diziler `@0.5s` / `@1.0s` (30 pencere) | **0.19916** / **0.32373** (önceki model, INT8: 0.21618 / 0.33588) |
| ↳ Yalnız gerçek JAAD dizileri `@0.5s` / `@1.0s` (88 pencere) | **0.29164** / **0.59187** (Kalman: 0.30359 / 0.59740; Zero-Vel: 0.86997 / 1.77607) |
| Kemik uzunluğu hatası (`bone_len_err_pct`) | **0.00008%** (~%0,0) |
| TTC Erken Uyarı F1 / Ortalama Erken Uyarı Süresi | **0.9164** / **0.398 s** |
| Resmî `olcum/calistir.py` öngörü aşaması FPS / Ort. / p95 (bkz. Ölçüm notları) | **74.18 FPS** / **13.48 ms** / **14.59 ms** |
| JAAD resmî test bölümü, hibrit `N-MPJPE@1.0s` (1.337 pencere, 117 video, FP32) | **1.128** (önceki model 1.209, **−%6,7**; Zero-Vel 2.350) |
| CMU MoCap Doğrulama `N-MPJPE@1.0s` (20.928 pencere) | **0.2468** (Zero-Vel: 0.2884, **−%14,4**) |
| JAAD gerçek-video doğrulama, lokal poz `N-MPJPE@1.0s` (297 pencere) | **0.231** (Zero-Vel: 0.294, **−%21**) |

**Gerçek veri ve model boyutu ablasyonu** (JAAD resmî test bölümü, 1.337 pencere, hibrit `N-MPJPE@1.0s`, FP32; Singer parametreleri her satırda JAAD doğrulamasında ayrı seçilmiştir):

| Öngörü modeli | Eğitim verisi | JAAD test @1.0s |
|---|---|---:|
| 64 kanal (önceki teslim, Singer varsayılan) | CMU | 1.209 |
| 64 kanal (önceki teslim, Singer JAAD-val ayarlı) | CMU | 1.176 |
| 96 kanal | CMU | 1.167 |
| 64 kanal | CMU + JAAD | 1.141 |
| **96 kanal (teslim)** | **CMU + JAAD** | **1.128** |

**Hızlandırıcı nicemleme karşılaştırması** (JAAD test, 446 pencere, hibritin Kalman'a göre kazancı @1.0s; TIDL PC emülatörü, kart ölçümüyle birebir doğrulandı): FP32 −%1,45; INT8 −%0,42; 16-bit −%0,79; **16-bit + uç-pencere kalibrasyonu −%0,91 (teslim)**. Öngörü modeli küçük olduğundan 16-bit'in hız maliyeti ihmal edilebilir: öngörü aşaması 75,6 FPS'ten 74,2 FPS'e iner.

**Uçtan uca stres testi** (`src/stres_testi.py`, T3-GEM-O1, üç model C7x'te seri, 2.000 kare, kare başına ön/son işleme dahil):

| Ölçüt | Değer |
|---|---|
| Uçtan uca FPS / ortalama gecikme | **11,20** / 89,24 ms |
| Gecikme p50 / p95 / p99 / en kötü | 88,92 / 91,19 / 95,19 / 104,41 ms |
| Aşama ortalamaları (poz / araç / öngörü) | 55,98 / 19,54 / 13,72 ms |
| İlk 200 kare / son 200 kare ortalaması (ısıl kısma) | 89,25 / 89,85 ms |
| SoC sıcaklığı başı → sonu (en yüksek bölge) | 60,80 → 66,40 °C |
| Bellek (RSS) başı → sonu | 563,20 → 563,60 MB |

**Kalabalık, hız ve titreme iyileştirmeleri — kart ölçümü** (`src/stres_testi.py`, T3-GEM-O1, üç model C7x; 1–5. satırlar 400 kare, 6. satır 2.000 kare; `--yaya 4`: öngörü aşaması aynı anda 4 yayayı izler):

| Yapılandırma | Uçtan uca FPS | Gecikme ort. / p99 | Öngörü aşaması |
|---|---:|---:|---:|
| 1 · Önceki hat, 1 yaya | 11,19 | 89,3 / 92,7 ms | 13,7 ms |
| 2 · Önceki hat, 4 yaya (kişi başına `ongor`) | 7,73 | 129,4 / 138,9 ms | 52,9 ms |
| 3 · + toplu öngörü (`ongor_toplu`) | 10,01 | 99,9 / 104,9 ms | 24,4 ms |
| 4 · + araç tespiti 2 karede bir (`--arac-aralik 2`) | 11,05 | 90,5 / 106,1 ms | 24,6 ms |
| 5 · + iki aşamalı boru hattı | 13,18 | 151,6 / 193,5 ms | 45,8 ms |
| **6 · + titreme telafisi (tam sistem, 2.000 kare)** | **13,38** | 149,5 / 159,6 ms | 54,6 ms |

- **Toplu öngörü:** Singer Kalman, medyanlar ve kemik projeksiyonu kişi ekseninde vektörleşir; yalnız DCT-MLP kişi başına C7x'te çalışır, çünkü TIDL derlemesi sabit tek örneklidir (batch=1). Kartın CPU'sunda öngörü süresi 1 yaya 14,8 → 13,7 ms, 4 yaya 55,0 → 26,5 ms, 8 yaya 110,9 → 43,3 ms (2,6×). Sonuçlar kişi başına `ongor` ile aynıdır; `tests/test_ongor_toplu.py` bunu doğrular. 4 yayalı sahnede uçtan uca hız %29,5 artar (7,73 → 10,01 FPS).
- **Araç tespiti atlama:** Tespit yapılmayan karelerde araç kutusu Singer Kalman ile şimdiki zamana ilerletilir. Aynı kutuyu tekrar ölçüm olarak vermek Kalman'a sahte "durdu" bilgisi olurdu; bu yüzden takipçi o karede araç izlerine dokunmaz.
- **Boru hattı ödünleşimi:** C7x bir sonraki karenin tespitini yaparken CPU bu karenin takip, öngörü ve çizimini yapar. Verim 4 yayada 7,73'ten 13,38 FPS'e çıkar (+%73). Kare başına gecikme ise iki aşama süresine uzar (~150 ms). Öngörü 1–2 s ileriye baktığı için bu gecikme uyarı süresinin küçük bir kısmıdır. En düşük gecikme için `src/canli.py --seri` kullanılabilir. Öngörü aşamasının boru hattında uzaması, tespit iş parçacığının ön/son işlemesiyle CPU paylaşımından gelir.
- **Kararlılık:** 2.000 karede ilk ve son 200 kare ortalaması 150,0 / 149,4 ms, yani ısıl kısma yok. En yüksek SoC sıcaklığı 68,5 °C. Bellek ilk karelerde ~15 MB artıp sabitlenir (400 karede +12 MB, 2.000 karede +15 MB), doğrusal sızıntı yok.

**Kamera titremesi telafisi** (`src/kamera_hareketi.py`, ek donanım gerektirmez): Her karede yaya ve araç kutuları maskelenir, arka plandaki köşe noktaları Lucas–Kanade optik akışla izlenir ve RANSAC ile benzerlik dönüşümü (öteleme + dönme + ölçek) kestirilir. Telafi uyarlamalıdır: son 10 karedeki RMS kamera hareketi görüntü genişliğinin %0,08'ini (1920 px'te ~1,5 px) aşarsa, takipçideki tüm geçmiş ve Kalman durumları şimdiki kare koordinatlarına taşınır. Eşik JAAD sabit kamera karelerinde ölçülen dağılımdan seçilmiştir: sabit kamerada kare başına hareket p50 0,51 px, p90 1,04 px; hafif titremede ~2,6 px. Doğrulama `training/titreme_dogrula.py` ile yapılır. JAAD resmî test bölümünün 109 sabit kamera penceresinde video karelerine ve eklemlere gerçekçi direk sallanması + titreme eklenir; kestirici yalnız bozulmuş görüntüyü görür:

| Titreme senaryosu (1920 px) | Telafisiz `N-MPJPE@1.0s` | Uyarlamalı telafi | Kusursuz telafi (üst sınır) | Değişim |
|---|---:|---:|---:|---:|
| Titreme yok | 0.49178 | 0.48877 (pencerelerin %0,9'unda devreye girdi) | — | maliyet yok |
| Hafif (±4 px sallanma, 1 px titreme, ±0,1°) | 0.54621 | 0.50786 | 0.49176 | **−%7,0** |
| Orta (±10 px, 2 px, ±0,3°) | 0.79333 | 0.50406 | 0.49175 | **−%36,5** |
| Şiddetli (±20 px, 4 px, ±0,6°) | 0.72789 | 0.50365 | 0.49180 | **−%30,8** |

Telafili sonuç ~0,504'te sabitlenir; kusursuz telafiye göre kalan ~%2,5'lik fark kestirim hatasından gelir. Bunun büyük kısmı, JAAD'de "duran" aracın kamerasının kendi küçük hareketinin de telafi edilmesidir. Kartta kestirim, boru hattında CPU paylaşımıyla birlikte kare başına 17,5 ms sürer ve ana iş parçacığında tespitle paralel çalışır.

**T3-GEM-O1 Donanım Hız Karşılaştırması — C7x DSP (`TIDLExecutionProvider`) vs Cortex-A53 CPU (`CPUExecutionProvider`):**

| Aşama / Model | C7x Düğüm (Alt-graf) | C7x DSP Ort. / p95 | C7x FPS | Cortex-A53 CPU Ort. | CPU FPS | Hızlanma |
|---|---|---:|---:|---:|---:|---:|
| Stage 1A · `YOLOX-s-pose` (640×640) | **274 / 274** (%100, 1) | **43.14 ms** / 43.29 ms | **23.18** | 3.178,96 ms | 0.31 | **73.7×** |
| Stage 1B · `YOLOX-nano-veh` (416×416) | **283 / 283** (%100, 1) | **10.14 ms** / 10.43 ms | **98.65** | 386,86 ms | 2.58 | **38.2×** |
| Stage 2B · `simlpe_2d` (1×34×1×24, özel) | **43 / 43** (%100, 1) | **1.53 ms** / 1.73 ms | **653.19** | 1,66 ms | 601.21 | **1.1×** |
| **Toplam 3-Model Çıkarım (seri, tek C7x)** | **600 / 600 (%100 C7x)** | **54.81 ms** | **18.24** | 3.567,48 ms | 0.28 | **65.1×** |

> Model bazlı süreler karttaki `TIDLExecutionProvider` ve `CPUExecutionProvider` ile (rastgele girdi, ısınma sonrası ortalama; 17 Aralık 2026) ölçülmüştür. `simlpe_2d` satırı önceki 64 kanallı INT8 modele aittir; teslim edilen 96 kanallı 16-bit modelin etkisi yukarıdaki öngörü aşaması (`olcum/calistir.py`) ve stres testi satırlarında görülür. Toplam satır üç modelin seri toplamıdır; `simlpe_2d` küçük olduğundan CPU'da da hızlıdır, kazanç YOLOX aşamalarındadır.

**4’lü Ablasyon Karşılaştırması (`test-seti/` tamamı: 5 sentetik + 24 gerçek dizi, 118 pencere; T3-GEM-O1 C7x 16-bit, düşük daha iyi):**

| Yöntem | N-MPJPE @ 0.5s | N-MPJPE @ 1.0s | N-MPJPE @ 2.0s |
|---|---:|---:|---:|
| A · Sabit Konum (Zero-Velocity) | 0.79939 | 1.57886 | 3.27119 |
| B · Yalnız Singer Kalman | 0.30023 | **0.52269** | 1.31910 |
| C · Yalnız 2B DCT-MLP (`simlpe_2d.onnx`) | 0.78938 | 1.58874 | 3.29392 |
| **D · AzizVision Hibrit (Kalman + DCT-MLP + Kemik)** | **0.26813** | 0.52370 | **1.31198** |

Hibrit; 0,5 s ve 2,0 s ufuklarında ve yalnız gerçek dizilerde (0.59187'ye karşı 0.59740) en iyi sonucu verir. 1,0 s'de birleşik sette Kalman'ın 0,001 gerisindedir. Bu fark, sentetik dizilerdeki yürüyüş döngüsü etkisinden gelir (aşağıdaki nota bakın).

### Ölçüm notları ve sınırlamalar

- **Metrik gerekçesi:** Proje bir yayanın geleceğini öngörür; bu yüzden ana metrik, gövde boyuna göre normalize edilmiş ortalama eklem hatasıdır (`N-MPJPE@1.0s`). Normalizasyon, kameraya yakın ve uzak yayaları aynı ölçekte karşılaştırır. 1,0 s, kentsel hızda bir aracın fren kararı için anlamlı bir uyarı süresidir. 0,5 s ve 2,0 s ufukları ayrıca raporlanır.
- **`fps` ve gecikme alanları** `degerlendir.sh` içinde yalnızca öngörü aşamasını (`PozOngorucu.ongor`) ölçer. Uçtan uca kamera hattının hızı (YOLOX-Pose + YOLOX-Nano + öngörü, seri) yukarıdaki model bazlı tablodaki toplam satırdır.
- **Değerlendirme girdisi:** `degerlendir.sh` eklem konumlarını test setinin etiketlerinden okur; YOLOX dedektörleri yalnızca canlı demoda (`src/canli.py`) çalışır. Sentetik dizilerde doğruluk algılama hatasını içermez. JAAD dizilerinin etiketleri ise YOLOX-Pose çıktısıdır; yani dedektörün titreşimini ve eklem kaçırmalarını taşır.
- **Test seti:** Sentetik kısım (`training/sentetik_test_seti_uret.py`, 5 dizi, 30 pencere) TTC/araç senaryolarını, gerçek JAAD kısmı (24 dizi, 88 pencere) gerçek yürüyüş ve dedektör gürültüsünü ölçer. Birleşik `N-MPJPE@1.0s` gerçek diziler eklendiği için önceki yalnız-sentetik sürümle (0.33588) doğrudan karşılaştırılamaz; karşılaştırma için kaynak bazlı satırlara bakın.
- **Gerçek etiketlerin niteliği:** JAAD dizilerindeki eklemler insan eliyle değil, yüksek çözünürlüklü kırpılmış kutularda `YOLOX-s-pose` ile çıkarılmış sözde etiketlerdir. Bu nedenle ölçülen hata, "dedektörün göreceği iskeletin geleceğini" tahmin etme hatasıdır; bu da sahadaki kullanım biçimiyle örtüşür.
- **Ego hareket:** JAAD kamerası araç içindedir. Test dizileri ego aracın durduğu anlardan seçilmiştir; hareketli-kamera pencereleri (JAAD test bölümünün çoğu) yalnız eğitim ve ayrı raporda kullanılır.
- **Stres testi:** `src/stres_testi.py`, üç modeli (YOLOX-Pose + YOLOX-Nano + öngörü) art arda 2.000 kare çalıştırır. Uçtan uca gecikme (ort/p50/p95/p99/en kötü), ilk ve son 200 karenin karşılaştırması (ısıl kısma), SoC sıcaklık seyri ve bellek (RSS) değişimi raporlanır.
- **Ablasyonda 1,0 s ufku:** Yürüyüş döngüsü yaklaşık 1,0–1,1 s sürdüğü için "son pozu sabit tut" taban modeli tam 1,0 s'de bacakları yine benzer fazda yakalar. Bu nedenle "Yalnız Singer Kalman" satırı 1,0 s'de hibrite yakın ya da ondan iyi çıkabilir; hibritin üstünlüğü 0,5 s ufkunda ve döngüden sapan hareketlerde (durma, dönme) belirgindir.

## Demo videosu

T3-GEM-O1 kartında kesintisiz 30–90 saniyelik canlı demo videosu saha çekimi tamamlandığında YouTube (liste dışı / herkese açık) bağlantısı olarak eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde mimari tasarım incelemesi, veri ön işleme betikleri, PyTorch/ONNX eğitim hattı, birim testleri ve dokümantasyon taslakları için Devin (Cognition AI) kodlama asistanı; kart üzerindeki kurulum, model/TIDL artefakt entegrasyonu, hata ayıklama ve ölçümler için Claude Code (Anthropic) kullanılmıştır; tüm kodlar ve deney sonuçları ekip tarafından denetlenmektedir.

## Takım ve lisans

- **Takım:** AzizVision
- **Takım Kaptanı:** `zynordev`
- **Üyeler:** `zynordev` (diğer ekip üyelerinin GitHub kullanıcı adları teslim öncesi eklenecektir)
- **Danışman:** Takım başvuru formunda beyan edilecektir
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** CMU MoCap (`una-dinosauria/cmu-mocap`, akademik/açık kullanım), JAAD (`ykotseruba/JAAD`; anotasyonlar MIT, video klipleri CC BY 4.0 — Rasouli, Kotseruba, Tsotsos, "Are They Going to Cross?", ICCVW 2017; videolardan yalnızca sayısal eklem koordinatları türetilmiş, görüntü depoya konmamıştır), TI Edge AI Model Zoo / YOLOX-Lite (Apache-2.0), PyTorch (BSD-3-Clause), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime (MIT).

# AzizVision — T3 Gemstone Challenge · Edge AI Teknik Proje Dokümanı

> **Proje:** Sabit Sokak / Yaya Geçidi Kamerasında Gerçek Zamanlı, Fizik-Destekli Yaya Poz Öngörüsü ve Yaya–Araç Proaktif Çarpışma Uyarı Sistemi (**AzizVision**)  
> **Hedef Donanım:** T3 Gemstone O1 (TI AM67A / J722S · 4 TOPS Çift C7x/MMA)  
> **Referans Ortam:** T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) · `t3-gem-o1-edgeai 11.0` (`edgeai-tidl-tools 11_00_06_00`)  
> **Referans Repo / Fork:** `t3gemstone/challenge-01` → `I-Like-Neural-Nets/AzizVision` (`takimlar/azizvision/`)  
> **Teslim Tarihi:** 20 Aralık 2026, 23.59 TSİ (İlk 10 finalist: 27 Aralık 2026 · Final teslimi: 21 Ocak 2027, 23.59 TSİ · Final Günü: 23 Ocak 2027)

---

## 1. Yönetici Özeti ve Kazanma Tezi

10 Aralık 2026 itibarıyla `t3gemstone/challenge-01` üzerindeki 40 halka açık fork’un tamamı incelendiğinde, uygulama geliştiren 12 takımın neredeyse tamamı klasik **nesne tespiti** (YOLOX) veya **semantik segmentasyon** (UNet) üzerine odaklanmaktadır. **Gerçek zamanlı 2B insan poz çıkarımı + geleceğe dönük iskelet/yörünge öngörüsü** geliştiren başka bir proje bulunmamaktadır.

**AzizVision’ın derece getirecek 4 temel farkı:**

1. **Kutu takibinin ötesinde, iskelet-tabanlı proaktif TTC uyarısı:** Mevcut yol kenarı sistemleri (NAVIBox, PAVE, ORBRO) yalnızca dikdörtgen kutu takip ettiği için yaya yola adım attıktan sonra tepki verir. AzizVision ise yayanın **17 eklemli 2B iskeletini** çıkarıp **+0,5 s, +1,0 s ve +2,0 s** sonraki **yeşil hayalet iskeletini** + yaklaşan aracın yörüngesini birlikte öngörerek yaya henüz kaldırım kenarından yola yönelirken **TTC (çarpışmaya kalan süre)** uyarısı üretir.
2. **Çift-Aşamalı, Tamamen C7x/MMA Hızlandırıcılı Hibrit Mimari:**
   - **Aşama 1A & 1B (Yaya Pozu + Araç Tespiti — C7x/MMA):** TI Edge AI Model Zoo’daki `YOLOX-s-human-pose-ti-lite` (COCO 17 eklem, 640×640 `uint8`, NMS dahil TIDL INT8 + 16-bit karma hassasiyet) ve yaklaşan araçlar için hafif `YOLOX-nano-lite` / `YOLOX-tiny-lite` (416×416 `uint8`, 2. C7x çekirdeğinde paralel).
   - **Aşama 2 (Özgün Eğitilmiş Öngörü Modeli — C7x/MMA):** Frekans uzayında (DCT) çalışan, RNN/Transformer içermeyen, ~140 bin parametreli **2B siMLPe / DCT-MLP** artık (residual) ağı. Şartname md. 4’teki **“model eğitmek puan kazandırır”** ve **“hızlandırıcı kullanımı değerlendirilir”** kriterlerinin ikisini birden doğrudan karşılar.
   - **Aşama 3 (Matematiksel & Fiziksel Kısıt + TTC Katmanı — CPU):** Yaya kalça-kökü ve rijit araç yörüngesi için **sönümlü ivmeli (Singer/OU) Kalman filtresi** + tüm eklemler için **kemik uzunluğu korunumu (kinematik projeksiyon)**, anatomik hız sınırı ve yol düzlemi homografisiyle **yaya–araç TTC erken uyarısı**.
3. **Jüriye Gözle Kanıtlanabilen Canlı Demo:** Ekranda anlık iskelet + yeşil hayalet iskeletin ve yaklaşan aracın öngörülen yolunun yanında, *1 saniye önceki yeşil tahminin izi* anlık gerçek kişiyle üst üste çizilir; yaya henüz aracın önüne adım atmadan yeşil hayalet araç koridoruyla kesiştiğinde **TTC erken uyarısı** tetiklenir.
4. **Bilimsel Ölçüm ve Sıfır Sürpriz Teslim:** Aynı `test-seti/` üzerinde 4 yöntemi (Zero-Velocity, Yalnız Kalman, Yalnız DCT-MLP, Hibrit + Fizik Kısıtı) karşılaştıran ablasyon tablosu, kamera mesafesinden bağımsız **N-MPJPE** metriği, O1’de internetsiz `olcum/calistir.py` doğrulaması ve `olcum/kontrol.py` 0 hata / 0 uyarı uyumu.

---

## 2. Problem Tanımı ve Şartname Uyumu (Madde 4, 5, 8)

### 2.1 Kullanım Senaryosu: Sabit Sokak / Yaya Geçidi Kamerasında Proaktif Yaya–Araç Çarpışma Uyarısı

Kontrolsüz yaya geçitleri, sokak çıkışları, kampüs içi yollar ve otopark geçişlerinde yalnızca yayanın veya aracın *anlık* kutusunu tespit etmek yeterli değildir; fren mesafesi ve insan tepki süresi nedeniyle sistemin **0,5–2,0 saniye sonra** yayanın aracın önüne adım atıp atmayacağını vücut yönelimi ve iskelet hareketinden önceden öngörmesi gerekir.

**Neden tamamen kart üzerinde (Edge)?**
- **Gecikme:** Proaktif durdurma/uyarı kapalı döngüdür; görüntüyü buluta gönderip yanıt beklemek tepki penceresini tüketir.
- **Kesintisizlik:** Ağ koptuğunda güvenlik sistemi duramaz; kurulum sonrası internet bağlantısı gerektirmez.
- **Mahremiyet:** Kamera görüntüsü cihaz dışına çıkmaz; dış sistemlere gerekirse yalnızca anonim iskelet/uyarı sinyali aktarılır.

### 2.2 Şartname Madde 8 (Etik, Güvenlik ve Kişisel Veriler) Uyumu

Resmî şartname md. 8 gereğince:
- Proje **zarar vermek, aldatmak veya izinsiz izlemek** amacıyla tasarlanamaz (aksine içerik jüri kararıyla değerlendirme dışı bırakılır). Bu nedenle tüm dokümantasyon, kod ve demo yalnızca **sivil sokak / yaya geçidi yaya–araç çarpışma önleme** çerçevesinde tutulur.
- Açık kaynak repoda, `test-seti/` içinde ve demo videosunda **kişisel veri** (yüz, araç plakası, kimlik, ad-soyad) bulunmamalıdır; test karelerinde **tüm yüzler ve araç plakaları** bulanıklaştırılır, çekimler yalnızca kontrollü alanda izinli yetişkin gönüllüler ve takıma ait/plakası kapalı araçlarla yapılır.
- **18 yaşından küçük** kişilere ait görüntüler veli izni olsa dahi kesinlikle kullanılmaz; yalnızca açık rızalı yetişkin gönüllüler veya açık lisanslı akademik poz veri setleri kullanılır.

---

## 3. Uçtan Uca Sistem Mimarisi (T3 Gemstone O1)

```text
[USB UVC / MIPI CSI Kamera (1280x720 @ 20-30 FPS)]
                      │
                      ▼ (CPU — Ön İşleme: Letterbox 640x640 uint8)
┌──────────────────────────────────────────────────────────────────┐
│ AŞAMA 1 — POZ ÇIKARIMI (TI AM67A C7x/MMA · TIDL 11.0 INT8+FP16) │
│ Model: YOLOX-s-human-pose-ti-lite (ONR-KD-7060, 17 COCO eklem)  │
│ Çıktı: [kutu (x1,y1,x2,y2), skor, 17 × (kx, ky, kp_conf)]       │
└──────────────────────────────────────────────────────────────────┘
                      │
                      ▼ (CPU — Çoklu Kişi Takibi + Tampon)
┌──────────────────────────────────────────────────────────────────┐
│ TAKİP & AYRIŞTIRMA (ByteTrack/IoU + Son T=20 Kare Kayar Pencere) │
│ • Kök konumu: r_t = (sol_kalça + sağ_kalça) / 2                  │
│ • Gövde ölçeği: s_t = ||omuz_orta - kalça_orta|| (medyan)        │
│ • Normalize lokal poz: p_t = (k_t - r_t) / s_t  ∈ R^(17×2)       │
└──────────────────────┬───────────────────────┬───────────────────┘
                       │                       │
         (Kök Yörüngesi)                       (Lokal Duruş Dizisi)
                       ▼                       ▼
┌─────────────────────────────────┐  ┌─────────────────────────────────────┐
│ AŞAMA 2A — FİZİK (CPU, <0.2 ms) │  │ AŞAMA 2B — ÖĞRENİLMİŞ ML (C7x/MMA)  │
│ Sönümlü İvmeli Kalman (Singer)  │  │ 2B DCT-MLP (siMLPe) · ~140K param   │
│ • Gelecek kök: r̂(t+Δt)          │  │ • Girdi: (1, 34, 1, 24) DCT tensörü │
│ • Belirsizlik: (σ_x, σ_y)       │  │ • Çıktı: Artık Δp̂_(t+1:t+N)         │
└──────────────────────┬──────────┘  └──────────────────┬──────────────────┘
                       └───────────────┬────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────┐
│ AŞAMA 3 — KİNEMATİK FİZİK PROJEKSİYONU (CPU, <0.2 ms)            │
│ • Dünya koordinatına geri dönüş: k̂ = r̂ + s_t · (p_T + Δp̂)        │
│ • Kemik uzunluğu korunumu (ağaç sırasıyla medyan kemik proj.)    │
│ • Anatomik maksimum eklem hızı kısıtı + Konformal belirsizlik    │
└──────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────────┐
│ AŞAMA 4 — PROAKTİF UYARI & YEŞİL HAYALET GÖRSELLEŞTİRME          │
│ • Anlık iskelet (mavi) + +Δt yeşil hayalet iskelet + σ hâlesi    │
│ • Sanal tehlike bölgesi kesişimi → Erken Uyarı (lead time, ms)   │
│ • 1 sn gecikmeli doğrulama izi (canlı isabet kanıtı)             │
└──────────────────────────────────────────────────────────────────┘
```

### Donanım Kaynak Paylaşımı (Şartname md. 4 Gereği Raporlanacak Tablo)

| Bileşen | Çalıştığı Birim | Hassasiyet / Biçim | Hedef Süre (O1) |
|---|---|---|---|
| Kare yakalama + letterbox + `uint8` paketleme | ARM Cortex-A53 (CPU) | `uint8` | ~3–5 ms |
| **Aşama 1:** `YOLOX-s-human-pose-ti-lite` (NMS dahil) | **C7x/MMA (TIDL 11.0)** | INT8 + 16-bit başlık | ~18–28 ms |
| Takip + kök/ölçek normalizasyonu + Singer Kalman | ARM Cortex-A53 (CPU) | FP32 | <0,5 ms |
| **Aşama 2B:** 2B DCT-MLP (`siMLPe-2D`) öngörücü | **C7x/MMA (TIDL 11.0)** | INT8 | ~0,5–1,5 ms |
| Kinematik kemik projeksiyonu + bölge kontrolü + çizim | ARM Cortex-A53 (CPU) | FP32 | ~2–4 ms |
| **Uçtan uca toplam (boru hatlı)** | **C7x + A53 paralel** | **Çevrimdışı** | **~25–35 ms (~28–35 FPS)** |

---

## 4. Ayrıntılı ML, Matematik ve Fizik Tasarımı

### 4.1 Aşama 1 — Poz Çıkarımı (`YOLOX-s-human-pose-ti-lite`)

- **Kaynak:** TI `edgeai-modelzoo` (`ONR-KD-7060-human-pose-yolox-s-640x640`, Apache-2.0 / TI Model Zoo lisansı).
- **Neden bu model?**
  - Isı haritasız (heatmap-free) tek aşamalı mimaridir; alt-üst eşleme (bottom-up grouping) gerektirmez.
  - `yolox_s_pose_ti_lite_640_20220301_model.prototxt` dosyasında `num_keypoint: 17`, `keypoint_confidence: true`, `code_type: CODE_TYPE_YOLO_X` ve `nms_param` tanımlıdır; yani **kutu çözme ve NMS katmanı da C7x hızlandırıcısında çalışır**.
- **Kritik optimizasyonlar:**
  1. **`uint8` giriş dönüşümü:** ONNX grafının başına `Cast(UINT8 → FLOAT)` düğümü eklenir; A53 işlemcisi her karede 4 kat büyük float32 tensör hazırlamak zorunda kalmaz.
  2. **Karma hassasiyet (Mixed Precision):** İlk `Conv` çıkışı ve `prototxt`’taki 3 ölçekli (`stride 8, 16, 32`) algılama/eklem regresyon başlıkları **16-bit** tutulur; kalan gövde **8-bit (INT8)** çalışır. Bu sayede eklem koordinatlarında kuantizasyon kayması önlenir.
  3. **Düşük güvenli eklem yönetimi:** `kp_conf < 0.30` olan (örtülü) eklemler doğrudan Kalman/DCT-MLP’ye gürültü olarak verilmez; önceki geçerli kare + kemik kısıtı ile kısa süreli maskelenir.

### 4.2 Aşama 2A — Kök Yörüngesi: Sönümlü İvmeli (Singer) Kalman Filtresi

Mevcut `takimlar/azizvision/src/ongoru.py` içindeki sabit ivmeli (CA) Kalman filtresi şu denklemi kullanır:

$$x(t+Delta t) = x(t) + v(t)Delta t + rac{1}{2}a(t)Delta t^2$$

**Sorun:** İnsan hareketinde ivme 1–3 saniye sabit kalmaz (kişi adım atar, yavaşlar, döner). Ölçüm gürültüsünden doğan küçük bir $a(t)$ hatası $Delta t^2$ ile büyüyerek 2–3 saniyede yeşil iskeleti ekrandan fırlatır.

**Çözüm — Sönümlü İvme (Singer / Ornstein–Uhlenbeck) Modeli:**
İvmenin $	au = 1/alpha$ zaman sabitiyle üstel olarak sıfıra sönümlendiği varsayılır ($alpha in [1.5, 2.5]	ext{ s}^{-1}$, yani $	au approx 0.4	ext{–}0.65	ext{ s}$):

$$dot{a}(t) = -alpha a(t) + w(t)$$

Tek eksen durum vektörü $mathbf{x}_t = [p_t, v_t, a_t]^	op$ için kapalı form durum geçiş matrisi $F(Delta t)$:

$$F(Delta t) = egin{bmatrix} 1 & Delta t & dfrac{alpha Delta t - 1 + e^{-alpha Delta t}}{alpha^2} \[8pt] 0 & 1 & dfrac{1 - e^{-alpha Delta t}}{alpha} \[6pt] 0 & 0 & e^{-alpha Delta t} end{bmatrix}$$

- Kısa ufukta ($Delta t le 0.5	ext{ s}$) ivmeyi yakalar, orta ufukta ($Delta t = 1	ext{–}2	ext{ s}$) ivmeyi yumuşakça sönümleyerek sabit hız momentumuna döner; kuadratik patlama oluşmaz.
- Kovaryans yayılımı $P(t+Delta t) = F(Delta t) P_t F(Delta t)^	op + Q(Delta t)$ her ufuk için **1-sigma belirsizlik elipsi** $(sigma_x(Delta t), sigma_y(Delta t))$ üretir.
- **Ufuk seçimi:** 0,5 s, 1,0 s ve 2,0 s (isteğe bağlı 3,0 s referans). 3 s sonrası insan niyetinin rastgeleliği (yön değiştirme entropisi) arttığı için 10 s tahminin fiziksel olarak anlamsız olduğu, hata–ufuk eğrisiyle README’de kanıtlanır.

### 4.3 Aşama 2B — Özgün Eğitilecek ML Modeli: 2B DCT-MLP (`siMLPe-2D`)

Yarışmada derece almak için kritik parça, **kendi eğittiğimiz ve TIDL 11.0’da %100 C7x’e derlenen** hafif hareket öngörü ağıdır.

**Neden `siMLPe` (Guo et al., WACV 2023) tabanlı DCT-MLP?**
- Literatürde RNN, GCN ve Transformer tabanlı milyonlarca parametreli modelleri yalnızca **~0,14M (140 bin) parametre** ile geçen kanıtlanmış mimaridir.
- İçinde **RNN, LSTM, GRU veya Self-Attention yoktur**; yalnızca doğrusal dönüşüm (`Conv2d 1×1`), normalizasyon (`BatchNorm2d` / `LayerNorm`) ve aktivasyon (`ReLU` / `SiLU`) içerir.
- Bu operatörlerin tamamı **TI TIDL 11.0 (C7x/MMA)** tarafından tek bir alt-grafta (%100 C7x, 0 CPU düğümü) hızlandırılır.

#### Veri Temsili ve Ön İşleme
- **Gözlem penceresi:** $T = 20$ kare (20 FPS’te 1,0 s geçmiş).
- **Öngörü penceresi:** $N = 40$ kare (20 FPS’te 2,0 s gelecek → 10. kare = 0,5 s, 20. kare = 1,0 s, 40. kare = 2,0 s). Toplam dizi uzunluğu $M = T + N = 60$.
- **Kök-göreceli ve ölçek-bağımsız eklemler:**
  $$	ilde{k}_{t,j} = rac{k_{t,j} - r_t}{s_{	ext{torso}}}, qquad j in {0,dots,16}$$
  ($C = 17 	imes 2 = 34$ kanal; kamera mesafesi ve çözünürlükten bağımsız).
- **Son kare doldurma (Padding Trick):** Gözlenen $X_{1:T} in mathbb{R}^{T 	imes 34}$ dizisinin sonuna son kare $X_T$, $N$ kez kopyalanarak $	ilde{X} in mathbb{R}^{M 	imes 34}$ elde edilir.
- **Ayrık Kosinüs Dönüşümü (DCT):** Sabit ortogonal matris $D in mathbb{R}^{M 	imes M}$:
  $$D_{u,v} = sqrt{rac{2}{M}} rac{1}{sqrt{1 + delta_{u,0}}} cos!left(rac{pi}{2M}(2v+1)u
ight)$$
  Yalnızca ilk $K = 24$ düşük frekanslı DCT bileşeni tutulur (yüksek frekanslı tespit titremesini doğal olarak süzer).

#### TIDL-Dostu 4B NCHW Ağ Mimarisi (`siMLPe-2D-TIDL`)
TIDL 11.0, 4 boyutlu `(N, C, H, W)` tensörlerde `Conv2d(1×1)` katmanlarında en yüksek C7x/MMA verimini verir. Bu nedenle giriş tensörü `(1, 34, 1, 24)` olarak biçimlendirilir:

1. **Giriş Projeksiyonu:** `Conv2d(34 → 64, kernel=1×1)` + `BatchNorm2d` + `ReLU`
2. **$L = 8$ Artık MLP Bloğu (her blokta):**
   - **Zamansal/Frekans Karıştırma (Temporal Mix):** `Transpose(0,3,2,1)` → `Conv2d(24 → 24, 1×1)` → `BatchNorm2d` → `ReLU` → `Conv2d(24 → 24, 1×1)` → `Transpose(0,3,2,1)` + Artık Toplam (`Add`)
   - **Eklem/Kanal Karıştırma (Spatial Mix):** `Conv2d(64 → 64, 1×1)` → `BatchNorm2d` → `ReLU` → `Conv2d(64 → 64, 1×1)` + Artık Toplam (`Add`)
   *(Not: TIDL derleyicisinde `Transpose` sayısını sıfırlamak için zamansal karıştırma doğrudan `Conv2d(64 → 64, kernel=(1, 24), groups=64)` derinlik-ayrılabilir konvolüsyon olarak da yazılabilir — sıfır `Transpose`, %100 C7x garantili.)*
3. **Çıkış Projeksiyonu:** `Conv2d(64 → 34, kernel=1×1)` → Frekans uzayında artık $Delta Y in mathbb{R}^{1 	imes 34 	imes 1 	imes 24}$
4. **IDCT + Artık Ekleme:**
   $$hat{X}_{1:M} = 	ilde{X}_{1:M} + D_{:, 1:K}^	op (Delta Y)$$
- **Parametre sayısı:** ~120K–160K (~0,5 MB FP32 ONNX, ~160 KB INT8 TIDL).

#### Fizik-Destekli Kayıp Fonksiyonu (Training Loss)
Model yalnızca son konum hatasıyla değil, hareketin fiziksel tutarlılığıyla eğitilir:

$$mathcal{L} = mathcal{L}_{	ext{pos}} + 0.5,mathcal{L}_{	ext{vel}} + 0.3,mathcal{L}_{	ext{bone}} + 0.1,mathcal{L}_{	ext{acc}}$$

- **$mathcal{L}_{	ext{pos}}$ (Eklem Konum Kaybı):** Ufuk ağırlıklı Smooth-L1 / L2 hatası (1,0 s ve 2,0 s adımlarında kayma cezalandırılır).
- **$mathcal{L}_{	ext{vel}}$ (Hız Kaybı):** $rac{1}{N-1}sum_t |(hat{X}_{t+1}-hat{X}_t) - (X_{t+1}-X_t)|_2$ — siMLPe makalesinde doğruluğu en çok artıran bileşen.
- **$mathcal{L}_{	ext{bone}}$ (Kemik Uzunluğu Kaybı):** 14 ana kemik segmenti $(i,j) in mathcal{E}$ için $|hat{k}_{t,j}-hat{k}_{t,i}|_2$ ile gerçek kemik uzunluğu arasındaki fark.
- **$mathcal{L}_{	ext{acc}}$ (Düzgünlük / İvme Düzenlileştirmesi):** İkinci fark $|hat{X}_{t+1}-2hat{X}_t+hat{X}_{t-1}|_2^2$ ile yapay titremeyi engeller.

### 4.4 Aşama 3 — Çıkarım Zamanı Kinematik Projeksiyon ve Belirsizlik Kalibrasyonu

Ağın tahmin ettiği iskeletin anatomik olarak bozulmamasını **garanti etmek** için her öngörü karesinde şu deterministik fizik adımları uygulanır:

1. **Kişiye Özel Kemik Uzunluğu Kestirimi:** Son $T$ karede güveni yüksek ($c_i, c_j ge 0.4$) eklem çiftlerinin medyan uzunlukları $ar{L}_{ij}$ hesaplanır.
2. **Ağaç Sırasıyla Kinematik Projeksiyon:** Kök (kalça ortası) sabitlenerek omuz → dirsek → bilek ve kalça → diz → ayak bileği sırasıyla:
   $$hat{k}'_j = hat{k}'_i + ar{L}_{ij} rac{hat{k}_j - hat{k}_i}{|hat{k}_j - hat{k}_i|_2 + epsilon}$$
   **Sonuç:** Kemik uzunluğu ihlali matematiksel olarak **%0,0**’a iner.
3. **Konformal / Ampirik Belirsizlik Kalibrasyonu:** Doğrulama setinde her ufuk $h in {0.5, 1.0, 2.0}	ext{ s}$ için normalleştirilmiş hata dağılımının %90 yüzdeliği $q_{90}(h)$ hesaplanır. Canlı çalışmada kök belirsizlik elipsi $q_{90}(h)$ ile ölçeklenir ve yeşil hayalet iskeletin opaklığı $alpha(h) = 	ext{clip}(0.85 - 0.25 h, 0.25, 0.85)$ olarak ayarlanır.

---

## 5. Eğitim Verisi, Veri Artırma ve Bağımsız `test-seti/`

### 5.1 Eğitim Verisi (Açık Lisanslı 2B/3B İskelet Dizileri)

Model **yalnızca 2B eklem koordinatları** ile eğitildiği için ham görüntü barındırmadan çok büyük ve temiz veriyle hızla eğitilebilir:
- **Birincil kaynaklar:**
  - **AMASS / Human3.6M / CMU Motion Capture (3B → 2B çoklu sanal kamera projeksiyonu):** 3B iskeletler 8 farklı kamera yatay/düşey açısına ve uzaklığına projekte edilerek 17 COCO eklemine eşlenir (100 bin+ temiz yürüyüş, dönme, eğilme, uzanma, durma penceresi).
  - **Penn Action / PoseTrack (gerçek video 2B poz dizileri):** Gerçek kamera tespit gürültüsünü öğrenmek için ek ince ayar.
  - **Kendi izinli kayıtlarımız (opsiyonel):** Kontrollü otopark/kampüs yolunda izinli yetişkin gönüllülerle çekilip `YOLOX-Pose`’dan geçirilen poz dizileri (yalnızca eğitim bölümünde; test ortamından ve kişilerinden tamamen ayrı).
- **Eğitim veri artırma (Domain Gap kapatma):**
  - Rastgele sol–sağ aynalama (sol/sağ eklem indeksleri takas edilerek),
  - Hız ölçekleme ($0.75	imes 	ext{–} 1.30	imes$ zamansal yeniden örnekleme),
  - **Sentetik poz tespit gürültüsü:** Eklemlere $mathcal{N}(0, 0.015cdot s_{	ext{torso}})$ Gauss gürültüsü + %5 rastgele eklem düşürme (occlusion) — böylece ağ, gerçek O1 kamerasından gelen gürültülü `YOLOX-Pose` çıktısına dayanıklı olur.
- **Eğitim maliyeti:** ~140K parametreli model tek bir GPU’da (Colab/yerel) 100 epoch için **~5–10 dakika** sürer.

### 5.2 Bağımsız `test-seti/` Tasarımı (Şartname md. 5 ve md. 8)

Şartname gereği `test-seti/` repo içinde yer almalı, en fazla ~500 kare/örnek sınırına uymalı, **eğitimde hiç kullanılmamış gerçek görüntülerden** oluşmalı ve **kişisel veri / 18 yaş altı görüntü içermemelidir**.

`test-set-formats.md` dosyasındaki **“Diğer”** bölümüne uygun önerilen yapı:

```text
takimlar/azizvision/test-seti/
├── README.md                  # Biçim, lisans, anonimleştirme ve çekim açıklaması
├── meta.json                  # FPS (20), ufuklar [0.5, 1.0, 2.0], yol şeridi / kaldırım poligonları
└── diziler/
    ├── dizi_001/              # Yetişkin gönüllü + plakası bulanık araç, yüz bulanık, ~80 JPG (~4 sn)
    │   ├── 0001.jpg ... 0080.jpg
    │   └── etiketler.json     # Kare bazlı GT 17 eklem + araç kutusu + TTC risk olayı
    ├── dizi_002/              # Kaldırım kenarında yürüme + ani durma (yanlış alarm testi)
    ├── dizi_003/              # Yaklaşan araç önüne adım atma (erken TTC uyarı testi)
    ├── dizi_004/              # Ani yön değiştirme + hızlanma
    └── dizi_005/              # Çoklu yaya + araç geçişi
```

- Toplam **5–6 kısa dizi × ~80 kare = ~400–480 JPG kare** (640×360 veya 640×480 sıkıştırılmış JPG: toplam ~15–25 MB — GitHub için çok hafif, ≤500 örnek önerisine tam uyumlu).
- **Uçtan uca değerlendirme:** `degerlendir.sh`, bu JPG kareleri sırasıyla **Aşama 1 (`YOLOX-Pose`, C7x)** + **Aşama 2–3 (Kalman + `DCT-MLP`, C7x + Kinematik Projeksiyon)** hattından internetsiz geçirir; üretilen $+0.5	ext{ s}, +1.0	ext{ s}, +2.0	ext{ s}$ tahminlerini gelecek karelerdeki yer-gerçeği eklemlerle kıyaslar ve `$CIKTI_DIZINI/sonuc.json` dosyasını yazar.

---

## 6. Değerlendirme Metrikleri, Ablasyon ve `sonuc.json` Sözleşmesi

### 6.1 Ana ve Yardımcı Metrikler

| Metrik | Tanım | Neden Bu Metrik? |
|---|---|---|
| **`N-MPJPE@1.0s` (Ana metrik)** | $+1.0	ext{ s}$ ufukta 17 eklemin ortalama Öklid hatasının gövde boyuna ($s_{	ext{torso}}$) oranı | Piksel hatası kamera mesafesine göre değişir; gövde boyuna normalize hata farklı sahnelerde adil kıyaslama sağlar (0,25 = gövde boyunun %25’i kadar sapma). |
| `n_mpjpe_0.5s` / `n_mpjpe_2.0s` | Kısa ve orta ufuk hata profili | Modelin zamanla nasıl bozulduğunu şeffaf gösterir. |
| `root_fde_1.0s` | Kalça/gövde merkezi son nokta hatası (normalize) | Küresel konum öngörüsünü duruş öngörüsünden ayırır. |
| `bone_len_err_pct` | Öngörülen iskelette ortalama kemik uzunluğu sapması (%) | Fiziksel kısıt katmanının anatomik tutarlılığını kanıtlar (hedef: **%0,0**). |
| `ttc_warning_f1` & `ttc_lead_time_s` | Yaya–araç çarpışma riskini (TTC) önceden bildirme F1’i ve ortalama erken uyarı süresi (sn) | Uygulamanın gerçek yol güvenliği değerini ölçer. |
| `fps`, `gecikme_ort_ms`, `gecikme_p95_ms` | Uçtan uca hız ve gecikme (O1 C7x vs CPU karşılaştırmalı) | Gerçek zamanlılık ve hızlandırıcı katkısını kanıtlar. |

### 6.2 Jüriyi İkna Edecek 4’lü Ablasyon Tablosu (README’ye Konacak)

| Yöntem | N-MPJPE @0.5s | N-MPJPE @1.0s | N-MPJPE @2.0s | Kemik Hatası (%) | O1 FPS |
|---|---:|---:|---:|---:|---:|
| 1. Zero-Velocity (son pozu sabit tut) | *ölçülecek* | *ölçülecek* | *ölçülecek* | 0,0 | — |
| 2. Yalnız Sönümlü Kalman (fizik) | *ölçülecek* | *ölçülecek* | *ölçülecek* | 0,0 | — |
| 3. Yalnız 2B DCT-MLP (öğrenilmiş) | *ölçülecek* | *ölçülecek* | *ölçülecek* | >0 | — |
| **4. AzizVision Hibrit (Kalman + DCT-MLP + Kemik Proj.)** | **en düşük** | **en düşük** | **en düşük** | **0,0** | **25–35** |

### 6.3 `sonuc.json` Örnek Çıktısı (`olcum/calistir.py` Uyumlu)

```json
{
  "metrik_adi": "N-MPJPE@1.0s",
  "metrik_degeri": 0.241,
  "fps": 29.4,
  "gecikme_ort_ms": 34.0,
  "gecikme_p95_ms": 38.6,
  "ornek_sayisi": 420,
  "ek_metrikler": {
    "n_mpjpe_0.5s": 0.132,
    "n_mpjpe_1.0s": 0.241,
    "n_mpjpe_2.0s": 0.418,
    "taban_zero_vel_1.0s": 0.485,
    "taban_kalman_1.0s": 0.312,
    "bone_len_err_pct": 0.0,
    "root_fde_1.0s": 0.195,
    "ttc_warning_f1": 0.91,
    "ttc_lead_time_s": 0.85,
    "tidl_c7x_fps": 29.4,
    "cpu_only_fps": 1.6
  }
}
```

---

## 7. TI TIDL 11.0 Derleme ve Donanım Tuzakları

Diğer yarışmacıların kart deneyimlerinden ve TI SDK 11.0 belgelerinden doğrulanan kritik noktalar:

1. **Sürüm Kilidi (En Kritik Tuzak):** Derleme mutlaka **`edgeai-tidl-tools 11_00_06_00`** (SDK 11.0 / `t3-gem-o1-edgeai 11.0`) ile yapılmalıdır. `11_00_08_00` ile derlenen artifact’lar kartta `TIVX_CMD_NODE_CREATE failed` hatası verir.
2. **Ortam Değişkenleri:** `olcum/calistir.py` `/opt/t3-edgeai-env` dosyasını kendisi yükler ve `degerlendir.sh`’ı `unshare` ile **internetsiz** çalıştırır. Derlenmiş TIDL dosyaları (`subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin`, `allowedNode.txt`, `onnxrtMetaData.txt`) repo içinde `model/` altında (veya SHA256 doğrulamalı `model/indir.txt` üzerinden HuggingFace/Kaggle’da) hazır bulunmalıdır.
3. **C7x / CPU Düğüm Raporu:** Derleme sonrası `allowedNode.txt` ayrıştırılarak her iki model için toplam düğüm, C7x düğümü ve CPU’da kalan düğüm sayıları `README.md`’ye yazılır (şartname md. 4 zorunluluğu).
4. **ONNX Runtime Sağlayıcı Seçimi:** Kod önce `TIDLExecutionProvider` (kartta), bulunamazsa geliştirme için `CPUExecutionProvider` kullanacak şekilde temiz bir geri dönüş (fallback) içermelidir; ancak hangi sağlayıcının kullanıldığı loglarda açıkça yazılmalıdır.
5. **Bağımlılık Sabitleme (`olcum/kontrol.py`):**
   - `requirements.txt`’deki her paket `paket==surum` biçiminde sabitlenmeli (referans imajda zaten bulunan `numpy`, `opencv`, `onnxruntime` paketleri gereksiz yere yeniden kurulmamalı; mümkünse boş veya minimal tutulmalı).
   - `apt.txt` kullanılıyorsa `paket=tam-surum` biçiminde olmalı; mümkünse boş bırakılmalı.

---

## 8. Hedef Repo Yapısı (`takimlar/azizvision/`)

Mevcut `I-Like-Neural-Nets/AzizVision` (`e5223ee`) iskeletinin üzerine kurulacak tam klasör yapısı:

```text
takimlar/azizvision/
├── LICENSE                       # MIT ([takım adı] doldurulmuş)
├── README.md                     # Tüm şablon başlıkları korunmuş, Türkçe, ablasyon + O1 sonuçları
├── apt.txt                       # Boş (referans ortam yeterli)
├── requirements.txt              # Boş veya == ile sabitlenmiş minimal ek paketler
├── degerlendir.sh                # İnternetsiz uçtan uca test-seti değerlendirmesi → sonuc.json
├── docs/
│   ├── duzenek.jpg               # Fiziksel O1 + kamera düzeneği fotoğrafı
│   └── mimari.png                # Sistem mimarisi + hata-ufuk grafiği
├── model/
│   ├── yolox_s_pose_640.onnx     # Aşama 1: uint8 girişli poz modeli (veya indir.txt + SHA256)
│   ├── yolox_s_pose_640.prototxt # TIDL meta-arch (17 keypoint + NMS)
│   ├── yolox_pose_tidl/          # TIDL 11_00_06_00 derlenmiş artifact'lar
│   ├── yolox_nano_veh_416.onnx   # Aşama 1B: uint8 girişli araç tespiti ONNX (veya indir.txt)
│   ├── yolox_veh_tidl/           # TIDL 11_00_06_00 araç tespiti artifact'ları
│   ├── simlpe_2d.onnx            # Aşama 2B: Kendi eğittiğimiz 2B DCT-MLP öngörücü (~500 KB)
│   ├── simlpe_2d_tidl/           # TIDL 11_00_06_00 derlenmiş artifact'lar
│   └── kalibrasyon.json          # Konformal q90 belirsizlik eşikleri & medyan ölçekler
├── src/
│   ├── poz_motoru.py             # YOLOX-Pose ONNX/TIDL sarmalayıcı + ön/son işleme
│   ├── arac_motoru.py            # Araç tespiti (YOLOX-nano/tiny) ONNX/TIDL sarmalayıcı
│   ├── takipci.py                # Çoklu yaya & araç takibi + T=20 kare tamponu
│   ├── ongoru.py                 # Singer (sönümlü ivmeli) Kalman + DCT-MLP + kemik projeksiyonu
│   ├── guvenlik.py               # Yol düzlemi homografisi + yaya–araç TTC erken uyarı mantığı
│   ├── degerlendir.py            # Uçtan uca test-seti değerlendirme + 4'lü ablasyon + sonuc.json
│   └── canli.py                  # O1 canlı kamera + yeşil hayalet iskelet + gecikmeli iz arayüzü
├── training/
│   ├── veri_hazirla.py           # AMASS/Human3.6M/2B poz dizilerinden pencere + DCT hazırlığı
│   ├── model_simlpe.py           # 2B DCT-MLP (TIDL-dostu 4B Conv1x1) PyTorch tanımı
│   ├── egit_ongorucu.py          # Fizik-destekli kayıp ile eğitim + ONNX export
│   ├── kalibre_et.py             # Doğrulama setinde q90 konformal belirsizlik kalibrasyonu
│   └── tidl_derle.py             # edgeai-tidl-tools 11_00_06_00 ile her iki modeli derleme + rapor
├── tests/
│   └── test_ongoru.py            # Singer Kalman, DCT/IDCT ve kemik uzunluğu korunumu birim testleri
└── test-seti/
    ├── README.md
    ├── meta.json
    └── diziler/                  # 5-6 eğitim dışı gerçek anonimleştirilmiş sahne (~400-480 JPG)
```

---

## 9. Canlı Demo Videosu Senaryosu (30–90 Saniye, Kesintisiz, Kurgusuz)

Şartname md. 5’e göre video **tek çekim, kesintisiz, kurgusuz**, **30–90 saniye**, YouTube’da liste dışı veya herkese açık olmalı; kartı, düzeneği ve modelin **eğitimde görmediği gerçek bir ortamda** çalıştığını kanıtlamalıdır.

- **0–10 sn:** Kamerayla önce T3 Gemstone O1 kartını, bağlı USB/MIPI kamerayı ve internet kablosunun/Wi-Fi’ın kapalı olduğunu gösterin; ardından monitör/ekran görüntüsüne dönün.
- **10–35 sn (Normal yürüyüş ve yön değiştirme):** Gönüllü kişi kameranın önünde yürür, döner, durur. Ekranda mavi anlık iskelet, **+1,0 s yeşil hayalet iskelet** ve **1 saniye önceki yeşil tahminin soluk izi** (gerçek kişi tam üstüne geldiğinde görsel doğrulama) görünür. Köşede anlık **FPS (C7x)** ve **gecikme (ms)** yazar.
- **35–60 sn (Proaktif yaya–araç TTC uyarı testi):** Kontrollü otopark/kampüs yolunda gönüllü yaya, yavaşça yaklaşan (plakası kapalı) aracın şeridine doğru yönelir. Yaya henüz aracın önüne adım atmadan **~0,8–1,0 saniye önce** yeşil hayalet iskelet ile aracın öngörülen koridoru kesişir ve ekranda **“ERKEN UYARI: ÇARPIŞMA RİSKİ (TTC)”** bildirimi yanar; yaya kaldırımda durduğunda yeşil hayalet geri çekilir ve uyarı kapanır.
- **60–75 sn (Kapanış):** Ani yön değiştirme hareketiyle anatomik kemik bütünlüğünün (%0 kemik hatası) korunduğu gösterilir ve çekim kesilmeden biter.

---

## 10. Final Aşaması Yol Haritası (İlk 10’a Kalındığında: 27 Ara → 21 Oca)

Şartname md. 6 finalistlere 21 Ocak 2027’ye kadar geliştirme süresi tanır. İlk teslimi riske atmadan finalde puanı katlayacak 3 eklenti:
1. **Kamera Titreşimi / Hareketli Direk Desteği (Kart Üstü `ICM-20948` IMU Füzyonu):** Rüzgârlı direk veya araç üstü kamerada dahili jiroskop verisiyle kamera öz-hareketini (ego-motion) piksel hızından çıkarmak.
2. **Çift C7x Paralel Boru Hattı:** `c7x_1` ve `c7x_2` çekirdeklerini (2×2 TOPS) paralel çalıştırarak yüksek çözünürlükte 40+ FPS.
3. **Çoklu Kişi Sosyal Etkileşim + VPU H.264 Kayıt:** Yakın geçen iki kişinin birbirinden kaçınma yönünü hesaba katma ve donanım VPU ile sıfır CPU yüküyle olay kaydı.

---

## 11. Teslim Öncesi Zorunlu Kontrol Listesi (20 Aralık 2026, 23.59 TSİ)

- [ ] Tüm takım üyeleri [T3 Gemstone Forum](https://community.t3gemstone.org) üyesi (18 yaş altı üye varsa Veli Onay Formu hazır; tüm üyeler lise ise yetişkin danışman tanımlı).
- [ ] Fork’ta (**Actions** sekmesi) `takim-kontrolu.yml` etkin ve `python3 olcum/kontrol.py --takim azizvision` **0 hata, 0 uyarı**.
- [ ] Fiziksel T3 Gemstone O1 referans imajında (Minimal v2026.1 + `t3-gem-o1-edgeai 11.0`) `sudo python3 olcum/calistir.py --takim azizvision` **internetsiz** olarak `basarili` dönüyor ve geçerli `sonuc.json` üretiyor.
- [ ] `README.md`’de 4’lü ablasyon tablosu, C7x vs CPU düğüm/FPS karşılaştırması, veri/model lisansları ve düzenek fotoğrafı eksiksiz; kişisel veri / 18 yaş altı görüntü yok.
- [ ] 30–90 sn kesintisiz, kurgusuz YouTube demo videosu yüklendi ve [başvuru formu](https://t3gemstone.org/tr/competitions) üzerinden repo bağlantısıyla birlikte teslim edildi.

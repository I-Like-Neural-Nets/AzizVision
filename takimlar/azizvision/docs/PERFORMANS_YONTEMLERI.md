# AzizVision hız profilleri ve ölçüm

Bu not, canlı T3 Gemstone O1 hattında kare verimini artırmak için eklenen yöntemleri, yerel ölçümü ve kartta doğrulama adımlarını açıklar.

## Profiller

| Seçenek | Poz tespiti | Araç tespiti | Diğer hız ayarları |
| --- | ---: | ---: | --- |
| Varsayılan | Her kare | 2 karede bir | Optik akış/kararsızlık telafisi otomatik; yumuşak hayalet çizimi |
| `--hizli` | 2 karede bir | 3 karede bir | Optik akış kapalı, tek OpenCV iş parçacığı, hafif iskelet çizimi |
| `--maksimum-hiz` | 3 karede bir | 5 karede bir | `--hizli` ayarlarının tümü; verimi yükseltir, algılama güncellemelerini seyrekleştirir |

Aralıklar kaynak kare numarasına uygulanır. Genişliği 640 pikseli aşan kareler hızlı profilde model çalıştırılmadan önce 640 piksele küçültülür. UVC kamerada sürücü destekliyorsa yakalama tamponu 1 kareye ayarlanır; bu eski karelerin kuyrukta birikmesini azaltır.

## Zamansal doğruluk

Poz modeli 20 Hz örneklerle eğitildi. Seyrek algılamada gözlem zaman damgaları saklanır ve son bir saniyelik iskelet geçmişi 20 Hz'e doğrusal yeniden örneklenir. Böylece iki veya üç karede bir algılama, modelin hareket hızını aynı oranda yavaş algılamasına yol açmaz. Gerçek kamera FPS'i iz zamanları, araç takibi ve TTC hesabı için kullanılır; `--model-fps` tahmin modelinin eğitim örnekleme hızıdır ve varsayılanı 20'dir.

Algılama yapılmayan karelerde son izler ve Singer Kalman kestirimi kullanılır. Yaya kökünün kayıp karelerdeki hareketi hem güncel poz köküne hem de gelecek iskelete taşınır. Araç kutusu da Kalman filtresiyle ara karelere ilerletilir. Yeni bir nesnenin tespit edilmesi algılama yapılmayan kareye kadar gecikebilir; özellikle `--maksimum-hiz` modunda bu güncelleme gecikmesi daha yüksektir. FPS'i doğrulukla birlikte ölçün.

Hızlı profillerde dolgu/warp tabanlı hayalet görseli yerine gelecekteki 1 saniyelik iskelet çizgileri çizilir. Daha geniş görüntüde işlem ve çizim alanı küçülür. Kamera hareketi telafisi varsayılan olarak kapalıdır; hareketli kamerada gerekirse `--titreme-telafi otomatik` verilebilir, bunun hız etkisini yeniden ölçün.

## TIDL ve iki C7x kullanımı

TIDL oturumlarında poz modeli C7x-1'e, hızlı profillerde araç ve poz öngörü modelleri C7x-2'ye atanır. Poz ve araç algılaması aynı karede çalışacağı zaman ayrı iş parçacıklarına verilir; TIDL sağlayıcısı etkin değilse aynı karede CPU modelleri paralel başlatılmaz. TIDL oturumu C7x-2'de açılamazsa `ort_utils.py` varsayılan C7x'e yeniden dener; TIDL oturumu hiç açılamazsa mevcut CPU geri dönüşünü kullanır. TI belgelerinde `core_number`, çalıştırılacak C7x çekirdeğini seçen çıkarım seçeneğidir: [TIDL inference options](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/master/docs/model_inference.md).

`--maksimum-hiz` seçeneği C7x başına özel model derlemesi gerektirmez; mevcut TIDL artefaktlarını kullanır. Ancak iki çekirdekli atama ve eşzamanlı yükün gerçek verime etkisi yalnız O1 üzerinde ölçülebilir. Karttaki SDK 11.0 oturum açma testi, görev süresi, sıcaklık ve FPS çıktısını saklayın.

## Çalıştırma

Takım klasöründen canlı kamera:

```bash
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kaynak 0 --model-dir model --maksimum-hiz'
```

Daha az seyrek algılama isteyen dengeli hızlı profil:

```bash
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kaynak 0 --model-dir model --hizli'
```

Kartta aynı test verisi ve kare sayısıyla temel ve maksimum profili karşılaştır:

```bash
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/stres_testi.py --kare 2000 --poz-aralik 1 --arac-aralik 2 --boru --cikti /tmp/azizvision-temel.json'
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/stres_testi.py --kare 2000 --maksimum-hiz --boru --cikti /tmp/azizvision-maksimum.json'
```

`stres_testi.py` aşama sürelerini, sağlayıcı adlarını, p95 gecikmesini ve uçtan uca verimi raporlar. Canlı kamera, iz eşleştirme ve çizim yükü dahil değildir. Tam canlı akış FPS'i için `canli.py` telemetrisini veya kayıtlı gerçek videoyu ayrıca ölçün.

## Yerel ölçüm ve sınırlar

2026-12-18'de Windows geliştirme makinesinde ONNX modelleri `CPUExecutionProvider` ile 100 kare çalıştırıldı; stres aracı tek sentetik yaya geçmişi kullandı. Aynı `--boru` ayarında temel profil 7,82 FPS, `--hizli` 14,43 FPS, `--maksimum-hiz` 22,13 FPS verdi. Maksimum profil bu makinenin CPU stres ölçümünde temel profilin yaklaşık 2,8 katına çıktı.

Bu sayılar T3 Gemstone O1 sonucu değildir: makinede T3 kartı/TIDL bulunmadığından GPU/TIDL sağlayıcısı etkinleşmedi. Bu stres aracı kamera, gerçek iz eşleştirme ve hayalet çizimini de kapsamıyor; karttaki canlı FPS'i göstermez. O1 hız hedefi için üstteki iki komutla gerçek kartta karşılaştırma yapın.

Python derleme kontrolü ve 20 Hz geçmiş yeniden örnekleme kontrolü geçti. Test paketi çalıştırılmak istendi ancak geliştirme Python ortamında `pytest` kurulu değildi. Gerçek sahne doğruluğu ve TIDL çekirdek dağılımı O1 üzerinde henüz doğrulanmadı.

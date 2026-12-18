"""Uzun sureli uctan uca stres testi: YOLOX-pose + YOLOX-arac + hibrit ongoru, kesintisiz.

Olculenler: kare basina uctan uca sure (ort, p50, p95, p99, en kotu), asama sureleri,
SoC sicakligi (/sys/class/thermal), surec bellegi (RSS) basi/sonu, aktif saglayicilar.
Girdi olarak bir video/goruntu klasoru verilmezse test-seti karelerini dongu halinde kullanir.

Kartta (C7x icin root gerekir):
    sudo bash -c 'source /opt/t3-edgeai-env && python3 src/stres_testi.py --kare 2000 --cikti /tmp/stres.json'
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np

from concurrent.futures import ThreadPoolExecutor

from arac_motoru import AracMotoru
from kamera_hareketi import KameraHareketi
from ongoru import PozOngorucu
from poz_motoru import PozMotoru

KOK = Path(__file__).resolve().parents[1]


def sicaklik_oku() -> dict:
    s = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            ad = (z / "type").read_text().strip()
            s[ad] = round(int((z / "temp").read_text().strip()) / 1000.0, 1)
        except (OSError, ValueError):
            continue
    return s


def rss_mb() -> float:
    try:
        for satir in Path("/proc/self/status").read_text().splitlines():
            if satir.startswith("VmRSS:"):
                return round(int(satir.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    try:
        import resource  # yalniz Linux
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except ImportError:
        return -1.0


def kareleri_yukle(kaynak: Path | None) -> List[np.ndarray]:
    if kaynak is None:
        kaynak = KOK / "test-seti" / "diziler"
    if kaynak.is_file():
        cap, kareler = cv2.VideoCapture(str(kaynak)), []
        while len(kareler) < 300:
            ok, k = cap.read()
            if not ok:
                break
            kareler.append(k)
        return kareler
    yollar = sorted(kaynak.rglob("*.jpg"))[:300]
    # imdecode: ASCII disi yollarda da calisir
    return [cv2.imdecode(np.fromfile(str(y), dtype=np.uint8), cv2.IMREAD_COLOR) for y in yollar]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kare", type=int, default=2000)
    ap.add_argument("--kaynak", type=Path, default=None)
    ap.add_argument("--model-dir", type=Path, default=KOK / "model")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cikti", type=Path, default=Path("stres_sonuc.json"))
    ap.add_argument("--yaya", type=int, default=1, help="Ongoru asamasinda ayni anda izlenen yaya sayisi")
    ap.add_argument("--hizli", action="store_true", help="Poz=2, arac=3 karede bir; OpenCV tek iş parçacığı")
    ap.add_argument("--maksimum-hiz", action="store_true", help="Poz=3, arac=5 karede bir; hızlı çizim/tek iş parçacığı")
    ap.add_argument("--arac-aralik", type=int, default=None, help="Arac tespiti her N karede bir")
    ap.add_argument("--poz-aralik", type=int, default=None, help="Poz tespiti her N karede bir")
    ap.add_argument("--boru", action="store_true", help="Iki asamali boru hatti (tespit ayri is parcaciginda)")
    ap.add_argument("--titreme", action="store_true", help="Her karede kamera hareketi kestirimi (KameraHareketi)")
    ap.add_argument("--tekil-ongoru", action="store_true", help="Toplu yerine kisi basina ongor() (karsilastirma)")
    args = ap.parse_args()
    if args.maksimum_hiz:
        args.hizli = True
    varsayilan_poz_aralik = 3 if args.maksimum_hiz else (2 if args.hizli else 1)
    varsayilan_arac_aralik = 5 if args.maksimum_hiz else (3 if args.hizli else 1)
    args.poz_aralik = max(1, int(args.poz_aralik if args.poz_aralik is not None else varsayilan_poz_aralik))
    args.arac_aralik = max(1, int(args.arac_aralik if args.arac_aralik is not None else varsayilan_arac_aralik))
    if args.hizli:
        cv2.setNumThreads(1)

    m = args.model_dir
    poz = PozMotoru(m / "yolox_s_pose_640.onnx", m / "yolox_pose_tidl", cpu_only=args.cpu, tidl_core_number=1)
    arac = AracMotoru(m / "yolox_nano_veh_416.onnx", m / "yolox_veh_tidl", cpu_only=args.cpu,
                      tidl_core_number=2 if args.hizli else 1)
    ong = PozOngorucu(m / "simlpe_2d.onnx", m / "simlpe_2d_tidl", m / "kalibrasyon.json", cpu_only=args.cpu,
                      tidl_core_number=2 if args.hizli else 1)
    kamera = KameraHareketi() if args.titreme else None
    model_havuz = None
    if args.hizli and poz.aktif_saglayici == arac.aktif_saglayici == "TIDLExecutionProvider":
        model_havuz = ThreadPoolExecutor(max_workers=2, thread_name_prefix="c7x")
    kareler = kareleri_yukle(args.kaynak)
    if not kareler:
        raise SystemExit("girdi karesi bulunamadi")

    # Ongoru asamasi her karede calissin diye gercek boyutlu yuruyus gecmisleri (yaya basina farkli)
    t = np.arange(20, dtype=np.float32)[:, None, None]
    rng = np.random.default_rng(0)
    gecmisler = []
    for j in range(max(1, args.yaya)):
        taban = rng.normal(0, 1, (1, 17, 2)).astype(np.float32) * 20 + 200 + 60 * j
        gecmisler.append(taban + np.concatenate([t * (2.0 + 0.3 * j), t * 0.2], axis=-1))

    def ongoru_calistir():
        if args.tekil_ongoru:
            return [ong.ongor(g) for g in gecmisler]
        return ong.ongor_toplu(gecmisler)

    def sureli_cikarim(model, kare):
        t0 = time.perf_counter()
        model.tespit_et(kare)
        return time.perf_counter() - t0

    def tespit(k, i):
        poz_aktif = i % args.poz_aralik == 0
        arac_aktif = i % args.arac_aralik == 0
        if model_havuz is not None and poz_aktif and arac_aktif:
            f_poz = model_havuz.submit(sureli_cikarim, poz, k)
            f_arac = model_havuz.submit(sureli_cikarim, arac, k)
            return f_poz.result(), f_arac.result()
        t0 = time.perf_counter()
        if poz_aktif:
            poz.tespit_et(k)
        dp = time.perf_counter() - t0
        t1 = time.perf_counter()
        if arac_aktif:
            arac.tespit_et(k)
        return dp, time.perf_counter() - t1

    for i, k in enumerate(kareler[:10]):  # isinma
        tespit(k, i); ongoru_calistir()

    havuz = ThreadPoolExecutor(max_workers=1) if args.boru else None
    sure, s_poz, s_arac, s_ong, s_kam, sicak = [], [], [], [], [], []
    rss_bas, sic_bas, t_bas = rss_mb(), sicaklik_oku(), time.perf_counter()
    bekleyen = None
    for i in range(args.kare + (1 if havuz else 0)):
        k = kareler[i % len(kareler)]
        t0 = time.perf_counter()
        if havuz is not None:
            simdiki = (havuz.submit(tespit, k, i), k, t0) if i < args.kare else None
            onceki, bekleyen = bekleyen, simdiki
            if onceki is None:
                continue
            fut, k_o, t_giris = onceki
            dp, da = fut.result()
        else:
            dp, da = tespit(k, i)
            k_o, t_giris = k, t0
        t2 = time.perf_counter()
        if kamera is not None:
            kamera.guncelle(k_o, [(100, 100, 200, 300)])
        t3 = time.perf_counter()
        ongoru_calistir()
        t4 = time.perf_counter()
        s_poz.append(dp); s_arac.append(da); s_kam.append(t3 - t2); s_ong.append(t4 - t3)
        sure.append(t4 - t_giris)  # kare basina gecikme (boru hattinda bekleme dahil)
        if len(sure) % 200 == 1:
            sicak.append({"kare": len(sure) - 1, **sicaklik_oku()})
    toplam_sn = time.perf_counter() - t_bas
    if havuz is not None:
        havuz.shutdown(wait=True)
    if model_havuz is not None:
        model_havuz.shutdown(wait=True)

    ms = lambda v, q=None: round(1000.0 * (float(np.mean(v)) if q is None else float(np.percentile(v, q))), 2)
    sonuc = {
        "ayarlar": {"hizli": bool(args.hizli), "maksimum_hiz": bool(args.maksimum_hiz),
                    "iki_c7x": model_havuz is not None,
                    "yaya": args.yaya, "poz_aralik": args.poz_aralik,
                    "arac_aralik": args.arac_aralik, "boru": bool(args.boru),
                    "titreme": bool(args.titreme), "tekil_ongoru": bool(args.tekil_ongoru)},
        "kare": len(sure),
        "toplam_sn": round(toplam_sn, 1),
        "fps_uctan_uca": round(len(sure) / toplam_sn, 2),
        "gecikme_ms": {"ort": ms(sure), "p50": ms(sure, 50), "p95": ms(sure, 95), "p99": ms(sure, 99),
                       "en_kotu": round(1000.0 * max(sure), 2)},
        "asama_ort_ms": {"poz": ms(s_poz), "arac": ms(s_arac), "kamera_hareketi": ms(s_kam), "ongoru": ms(s_ong)},
        "ilk_200_ort_ms": ms(sure[:200]), "son_200_ort_ms": ms(sure[-200:]),
        "rss_mb": {"bas": rss_bas, "son": rss_mb()},
        "sicaklik_c": {"bas": sic_bas, "son": sicaklik_oku(), "seyir": sicak},
        "saglayicilar": {"poz": poz.aktif_saglayici, "arac": arac.aktif_saglayici, "ongoru": ong.aktif_saglayici},
    }
    args.cikti.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in sonuc.items() if k != "sicaklik_c"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

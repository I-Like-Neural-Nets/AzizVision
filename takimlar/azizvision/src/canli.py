"""AzizVision canli kamera / video / test-seti uygulamasi: yesil hayalet iskelet + TTC HUD + web panel.

Kullanim:
    python3 src/canli.py --kaynak 0 --model-dir model --web-port 8080
    python3 src/canli.py --kaynak sokak.mp4 --model-dir model --cikti demo_out.mp4 --headless
    python3 src/canli.py --test-seti test-seti --model-dir model --web-port 8080 --dongu
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from arac_motoru import AracMotoru
from guvenlik import GuvenlikMotoru
from kamera_hareketi import KameraHareketi
from ongoru import COCO_KEMIKLER, PozOngorucu
from poz_motoru import PozMotoru
from takipci import CokluTakipci
from web_panel import WebPanelSunucu


def iskelet_ciz(
    kare: np.ndarray,
    eklemler: np.ndarray,
    renk: Tuple[int, int, int],
    kalinlik: int = 2,
    yari_saydam: float = 1.0,
) -> np.ndarray:
    katman = kare.copy() if yari_saydam < 1.0 else kare
    pts = np.asarray(eklemler, dtype=np.float32)
    for a, b in COCO_KEMIKLER:
        pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
        pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
        cv2.line(katman, pa, pb, renk, kalinlik, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(katman, (int(round(x)), int(round(y))), kalinlik + 1, renk, -1, cv2.LINE_AA)
    if yari_saydam < 1.0:
        cv2.addWeighted(katman, yari_saydam, kare, 1.0 - yari_saydam, 0.0, kare)
    return kare



_GOVDE_UZUVLARI = (
    (5, 7, 0.17),   # sol ust kol
    (7, 9, 0.13),   # sol on kol
    (6, 8, 0.17),   # sag ust kol
    (8, 10, 0.13),  # sag on kol
    (11, 13, 0.22), # sol uyluk
    (13, 15, 0.16), # sol alt bacak
    (12, 14, 0.22), # sag uyluk
    (14, 16, 0.16), # sag alt bacak
)


def _anatomik_maske_roi(
    eklemler: np.ndarray,
    roi_x1: int,
    roi_y1: int,
    roi_w: int,
    roi_h: int,
) -> np.ndarray:
    """17 eklemden yumusak kenarli insansi vucut siluet maskesi (0..1 float32) uretir."""
    maske = np.zeros((roi_h, roi_w), dtype=np.uint8)
    pts = np.asarray(eklemler, dtype=np.float32).copy()
    pts[:, 0] -= roi_x1
    pts[:, 1] -= roi_y1

    omuz_ort = 0.5 * (pts[5] + pts[6])
    kalca_ort = 0.5 * (pts[11] + pts[12])
    olcek = float(max(np.linalg.norm(omuz_ort - kalca_ort), 10.0))

    # Bas ve boyun
    bas_merkez = pts[0] if np.linalg.norm(pts[0] - omuz_ort) < 1.2 * olcek else (omuz_ort + np.array([0.0, -0.36 * olcek], dtype=np.float32))
    bas_r = max(3, int(round(0.25 * olcek)))
    cv2.circle(maske, (int(round(bas_merkez[0])), int(round(bas_merkez[1]))), bas_r, 255, -1, cv2.LINE_AA)
    cv2.line(
        maske,
        (int(round(omuz_ort[0])), int(round(omuz_ort[1]))),
        (int(round(bas_merkez[0])), int(round(bas_merkez[1]))),
        255,
        max(2, int(round(0.18 * olcek))),
        cv2.LINE_AA,
    )

    # Govde poligonu (omuzlar + kalcalar)
    govde = np.round(np.stack([pts[5], pts[6], pts[12], pts[11]], axis=0)).astype(np.int32)
    cv2.fillConvexPoly(maske, govde, 255, cv2.LINE_AA)
    cv2.polylines(maske, [govde], True, 255, max(2, int(round(0.16 * olcek))), cv2.LINE_AA)

    # Kollar ve bacaklar (anatomik kalinlikta yuvarlak kapsuller)
    for a, b, oran in _GOVDE_UZUVLARI:
        pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
        pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
        kal = max(2, int(round(oran * olcek)))
        cv2.line(maske, pa, pb, 255, kal, cv2.LINE_AA)

    # Ayaklar
    ayak_r = max(2, int(round(0.10 * olcek)))
    for idx in (15, 16):
        cv2.circle(maske, (int(round(pts[idx, 0])), int(round(pts[idx, 1]))), ayak_r, 255, -1, cv2.LINE_AA)

    # Yumusak kenar (halusinasyon gecisi)
    yumusak = cv2.GaussianBlur(maske, (5, 5), 0).astype(np.float32) / 255.0
    return yumusak


def _hayalet_kisi_ciz(
    kare: np.ndarray,
    ham_kare: np.ndarray,
    mevcut_poz: np.ndarray,
    gelecek_poz: np.ndarray,
    alpha: float = 0.50,
    ton_bgr: Tuple[int, int, int] = (90, 245, 120),
) -> None:
    """Kisinin kendi goruntusunu gelecek pozuna yari seffaf hayalet/halusinasyon olarak yansitir."""
    h, w = kare.shape[:2]
    m_pts = np.asarray(mevcut_poz, dtype=np.float32)
    g_pts = np.asarray(gelecek_poz, dtype=np.float32)

    omuz_m = 0.5 * (m_pts[5] + m_pts[6])
    kalca_m = 0.5 * (m_pts[11] + m_pts[12])
    olcek = float(max(np.linalg.norm(omuz_m - kalca_m), 10.0))
    pad = int(round(0.55 * olcek)) + 8

    # Hedef (gelecek) ROI
    gx1 = max(0, int(np.floor(g_pts[:, 0].min())) - pad)
    gy1 = max(0, int(np.floor(g_pts[:, 1].min())) - pad)
    gx2 = min(w, int(np.ceil(g_pts[:, 0].max())) + pad)
    gy2 = min(h, int(np.ceil(g_pts[:, 1].max())) + pad)
    rw, rh = gx2 - gx1, gy2 - gy1
    if rw < 6 or rh < 6:
        return

    # Saf, titresimsiz oteleme (omuz noktasi titremesinden kaynakli kesme/egilme yok)
    kalca_g = 0.5 * (g_pts[11] + g_pts[12])
    dx = float(kalca_g[0] - kalca_m[0]) - gx1
    dy = float(kalca_g[1] - kalca_m[1]) - gy1
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)

    kisi_yamasi = cv2.warpAffine(
        ham_kare, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float32)

    # Gelecek pozu icin anatomik vucut maskesi
    maske = _anatomik_maske_roi(g_pts, gx1, gy1, rw, rh)
    if float(maske.max()) < 0.05:
        return

    # Hologram / halusinasyon gorunumu: kisinin gercek pikseli + hafif yesil parilti + dis hale
    ton = np.array(ton_bgr, dtype=np.float32).reshape(1, 1, 3)
    hayalet = 0.62 * kisi_yamasi + 0.38 * ton

    # Parlak yesil dis siluet cizgisi (rim glow)
    m_u8 = (maske * 255.0).astype(np.uint8)
    kenar = cv2.dilate(m_u8, np.ones((3, 3), np.uint8), iterations=1)
    kenar = cv2.subtract(kenar, m_u8).astype(np.float32) / 255.0

    hedef = kare[gy1:gy2, gx1:gx2].astype(np.float32)
    a_ic = (maske * alpha)[..., None]
    karisim = hedef * (1.0 - a_ic) + hayalet * a_ic
    a_kenar = (kenar * min(alpha * 1.35, 0.85))[..., None]
    karisim = karisim * (1.0 - a_kenar) + ton * a_kenar
    kare[gy1:gy2, gx1:gx2] = np.clip(karisim, 0.0, 255.0).astype(np.uint8)


def _kutu_eklemlerden(eklemler: np.ndarray) -> np.ndarray:
    xs = eklemler[:, 0]
    ys = eklemler[:, 1]
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def _test_seti_akisi(
    test_seti: Path,
    dongu: bool = False,
) -> Iterator[Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]], List[Tuple[np.ndarray, str]], str, bool]]:
    """test-seti/diziler/dizi_* karelerini ve etiketlerini sirali olarak uretir."""
    dizi_klasorleri = sorted((test_seti / "diziler").glob("dizi_*"))
    if not dizi_klasorleri:
        raise FileNotFoundError(f"{test_seti}/diziler altinda dizi_* klasoru bulunamadi")

    while True:
        for d_dir in dizi_klasorleri:
            veri = json.loads((d_dir / "etiketler.json").read_text(encoding="utf-8"))
            senaryo = str(veri.get("senaryo", d_dir.name))
            for idx, k in enumerate(veri.get("kareler", [])):
                img_path = d_dir / str(k["dosya"])
                kare = cv2.imread(str(img_path))
                if kare is None:
                    continue
                poz_list = []
                for y in k.get("yayalar", []):
                    ek = np.asarray(y["eklemler"], dtype=np.float32)
                    guven = np.ones((ek.shape[0],), dtype=np.float32)
                    poz_list.append((_kutu_eklemlerden(ek), ek, guven))
                arac_list = []
                for a in k.get("araclar", []):
                    arac_list.append((np.asarray(a["bbox"], dtype=np.float32), str(a.get("sinif", "car"))))
                yield kare, poz_list, arac_list, f"{d_dir.name} ({senaryo})", idx == 0
        if not dongu:
            break


def _hud_ve_panel_isle(
    kare: np.ndarray,
    kare_no: int,
    t_sn: float,
    poz_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    arac_list: List[Tuple[np.ndarray, str]],
    takipci: CokluTakipci,
    ongorucu: PozOngorucu,
    guvenlik: GuvenlikMotoru,
    fps: float,
    kaynak_etiketi: str,
    t0: float,
    kamera: Optional[KameraHareketi] = None,
    arac_aralik: int = 1,
    hizli_cizim: bool = False,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """arac_list None ise bu karede arac tespiti calistirilmamistir (``arac_aralik`` > 1)."""
    # Kamera titremesi telafisi: arka plan optik akisindan onceki->simdiki donusum; yalniz
    # titreme algilandiginda (uyarlamali esik) izler simdiki kare koordinatlarina tasinir.
    titreme_px = 0.0
    if kamera is not None:
        kutular = [p[0] for p in poz_list] + [a[0] for a in (arac_list or [])]
        M = kamera.guncelle(kare, kutular)
        titreme_px = kamera.titreme_rms_px
        if kamera.titreme_var:
            takipci.kamera_hareketi_uygula(M)
    y_izler, a_izler = takipci.guncelle(t_sn, kare_no, poz_list, arac_list)

    ham_kare = kare if hizli_cizim else kare.copy()
    yaya_ong = {}
    aktif_yaya = 0
    dt_kare = 1.0 / max(fps, 1.0)
    model_fps = max(float(ongorucu.fps), 1.0)
    ufuk_05s_idx = min(max(int(round(0.5 * model_fps)) - 1, 0), ongorucu.N - 1)
    ufuk_1s_idx = min(max(int(round(model_fps)) - 1, 1), ongorucu.N - 1)

    # 1. gecis: aktif izleri ve gecmislerini topla; tum yayalar tek toplu ongoru cagrisinda
    #    islenir (Kalman/medyan/kemik projeksiyonu kisi ekseninde vektorize).
    adaylar = []
    for yid, iz in y_izler.items():
        kayip = kare_no - iz.son_gorulme
        if kayip > 3:
            iz.yumusak_alfa = 0.0
            continue
        if kayip == 0:
            aktif_yaya += 1
        if len(iz.poz_tampon) >= 5:
            gecmis = iz.gecmis_dizi(fps=model_fps) if iz.hazir_mi else iz.gecmis_dizi_doldur(fps=model_fps)
            adaylar.append((yid, iz, kayip, gecmis))
    toplu_sonuc = ongorucu.ongor_toplu([a[3] for a in adaylar], fps=model_fps)

    for (yid, iz, kayip, _), (gel_poz, bel) in zip(adaylar, toplu_sonuc):
        mevcut_poz = iz.poz_tampon[-1]
        # 1-3 karelik kisa tespit kacirmasinda konumu Singer Kalman ile yumusak surdur (flicker yok)
        if kayip > 0:
            (cx, cy), _ = iz.kok_filtre.ongor(kayip * dt_kare)
            eski_kok = 0.5 * (mevcut_poz[11] + mevcut_poz[12])
            kayip_otelemesi = np.array([cx, cy], dtype=np.float32) - eski_kok
            mevcut_poz = mevcut_poz + kayip_otelemesi
            # Seyrek algılamada öngörü de son ölçümden değil güncel kareden başlamalı.
            gel_poz = gel_poz + kayip_otelemesi
        # Kisa gecmiste (5..19 kare) canli Singer Kalman hizini koru
        if not iz.hazir_mi:
            for j in range(ongorucu.N):
                ileri_dt = (j + 1) / model_fps + kayip * dt_kare
                (rx, ry), _ = iz.kok_filtre.ongor(ileri_dt)
                gel_kok = 0.5 * (gel_poz[j, 11] + gel_poz[j, 12])
                gel_poz[j] = gel_poz[j] + (np.array([rx, ry], dtype=np.float32) - gel_kok)

        # Zamansal EMA yumusatma: kareler arasi hayalet sicramasini/titremesini bastirir
        if iz.yumusak_gel_poz is None or iz.yumusak_gel_poz.shape != gel_poz.shape:
            iz.yumusak_gel_poz = gel_poz.copy()
        else:
            iz.yumusak_gel_poz = 0.28 * gel_poz + 0.72 * iz.yumusak_gel_poz
        gel_ciz = iz.yumusak_gel_poz
        yaya_ong[yid] = (gel_ciz, bel)

        # Yumusak belirme/sonme alfasi (ani belirip kaybolma yok)
        hedef_alfa = 1.0 if kayip == 0 else max(0.25, 1.0 - 0.25 * kayip)
        iz.yumusak_alfa = 0.25 * hedef_alfa + 0.75 * iz.yumusak_alfa if iz.yumusak_alfa > 0.0 else 0.25 * hedef_alfa
        a_carpan = float(np.clip(iz.yumusak_alfa, 0.0, 1.0))

        # Kisinin kendi goruntusunden yari seffaf hayalet/halusinasyon (+0.5s iz + +1.0s ana hayalet)
        ayak_mevcut = 0.5 * (mevcut_poz[15] + mevcut_poz[16])
        ayak_1s = 0.5 * (gel_ciz[ufuk_1s_idx, 15] + gel_ciz[ufuk_1s_idx, 16])
        if float(np.linalg.norm(ayak_1s - ayak_mevcut)) >= 6.0:
            p_m = (int(round(ayak_mevcut[0])), int(round(ayak_mevcut[1])))
            p_g = (int(round(ayak_1s[0])), int(round(ayak_1s[1])))
            cv2.line(kare, p_m, p_g, (70, 240, 110), 2, cv2.LINE_AA)
            cv2.circle(kare, p_g, 4, (70, 240, 110), -1, cv2.LINE_AA)

        if hizli_cizim:
            if float(np.linalg.norm(ayak_1s - ayak_mevcut)) >= 6.0:
                iskelet_ciz(kare, gel_ciz[ufuk_1s_idx], (90, 245, 120), kalinlik=1)
        else:
            _hayalet_kisi_ciz(kare, ham_kare, mevcut_poz, gel_ciz[ufuk_05s_idx], alpha=0.20 * a_carpan)
            _hayalet_kisi_ciz(kare, ham_kare, mevcut_poz, gel_ciz[ufuk_1s_idx], alpha=0.52 * a_carpan)

    arac_fn = {}
    aktif_arac = 0
    for aid, aiz in a_izler.items():
        a_kayip = kare_no - aiz.son_gorulme
        if a_kayip > arac_aralik - 1:
            continue
        aktif_arac += 1
        # Arac tespiti atlanan karede kutu Singer Kalman ile simdiki zamana ilerletilir
        a_off = a_kayip * dt_kare
        if a_kayip > 0:
            mevcut_kutu, _ = aiz.gelecek_kutu(a_off)
        else:
            mevcut_kutu = aiz.son_bbox
        x1, y1, x2, y2 = [int(round(v)) for v in mevcut_kutu]
        cv2.rectangle(kare, (x1, y1), (x2, y2), (255, 160, 40), 2)
        arac_fn[aid] = (lambda dt, _a=aiz, _o=a_off: _a.gelecek_kutu(dt + _o))
        (gx1, gy1, gx2, gy2), _ = arac_fn[aid](1.0)
        cv2.arrowedLine(
            kare,
            (int(0.5 * (x1 + x2)), y2),
            (int(0.5 * (gx1 + gx2)), int(gy2)),
            (0, 180, 255),
            2,
        )

    uyarilar = guvenlik.degerlendir(yaya_ong, arac_fn)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    anlik_fps = 1000.0 / max(dt_ms, 0.1)
    durum_etiket = "GUVENLI"
    hud_renk = (60, 235, 80)
    hud_metin = f"AzizVision | {anlik_fps:.1f} FPS | {ongorucu.aktif_saglayici} | GUVENLI"
    ttc_en_yakin: Optional[float] = None

    if uyarilar:
        u = uyarilar[0]
        durum_etiket = u.seviye
        ttc_en_yakin = float(u.ttc_s)
        hud_renk = (40, 40, 240) if u.seviye == "TEHLIKE" else (0, 180, 255)
        hud_metin = f"UYARI [{u.seviye}] TTC: {u.ttc_s:.2f}s (Yaya #{u.yaya_id} - Arac #{u.arac_id})"

    cv2.rectangle(kare, (0, 0), (kare.shape[1], 36), (18, 20, 26), -1)
    cv2.putText(kare, hud_metin, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_renk, 2, cv2.LINE_AA)

    durum = {
        "durum": durum_etiket,
        "fps": round(anlik_fps, 2),
        "gecikme_ms": round(dt_ms, 2),
        "saglayici": ongorucu.aktif_saglayici,
        "kare_no": kare_no,
        "yaya_sayisi": aktif_yaya,
        "arac_sayisi": aktif_arac,
        "ttc_s": round(ttc_en_yakin, 3) if ttc_en_yakin is not None else None,
        "uyarilar": [
            {
                "seviye": u.seviye,
                "ttc_s": round(float(u.ttc_s), 3),
                "yaya_id": int(u.yaya_id),
                "arac_id": int(u.arac_id),
            }
            for u in uyarilar[:5]
        ],
        "kaynak": kaynak_etiketi,
        "kamera_titreme_px": round(titreme_px, 2),
        "titreme_telafisi": bool(kamera is not None and kamera.titreme_var),
    }
    return kare, durum


def main() -> None:
    ap = argparse.ArgumentParser(description="AzizVision canli sokak TTC uyari sistemi")
    ap.add_argument("--kaynak", default="0", help="Kamera indeksi (0) veya video yolu")
    ap.add_argument("--test-seti", type=Path, default=None, help="Opsiyonel test-seti/ dizini (kamerasiz demo)")
    ap.add_argument("--dongu", action="store_true", help="--test-seti modunda surekli basa sar")
    ap.add_argument("--model-dir", type=Path, default=Path("model"))
    ap.add_argument("--cikti", type=Path, default=None, help="Opsiyonel kayit video yolu")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--model-fps", type=float, default=20.0,
                    help="Öngörü modelinin eğitim örnekleme hızı (varsayılan 20); kamera FPS'inden bağımsızdır")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--web-port", type=int, default=0, help="Canli MJPEG web panel portu (orn. 8080; 0=kapali)")
    ap.add_argument("--web-host", default="0.0.0.0", help="Web panel dinleme adresi (varsayilan: 0.0.0.0)")
    ap.add_argument("--yukleme-dir", type=Path, default=None, help="Opsiyonel web panelinden video yukleme dizini")
    ap.add_argument("--titreme-telafi", choices=["otomatik", "kapali"], default=None,
                    help="Kamera titremesi telafisi (otomatik: yalniz titreme algilaninca devreye girer)")
    ap.add_argument("--hizli", action="store_true",
                    help="Poz/araç algılamasını seyrekleştirir, optik akış ve pahalı hayalet dolgusunu kapatır")
    ap.add_argument("--maksimum-hiz", action="store_true",
                    help="En yüksek verim: hızlı profil ve poz=3/araç=5 karede bir (daha seyrek güncelleme)")
    ap.add_argument("--arac-aralik", type=int, default=None,
                    help="Arac tespiti her N karede bir (aradaki karelerde Singer Kalman ilerletir)")
    ap.add_argument("--poz-aralik", type=int, default=None,
                    help="Poz tespiti her N karede bir (aradaki karelerde izler tahminle ilerler)")
    ap.add_argument("--seri", action="store_true",
                    help="Iki asamali boru hattini kapat (tespit ile ongoru/cizim ayni is parcaciginda)")
    ap.add_argument("--max-kare", type=int, default=0, help="Test icin: bu kadar kareden sonra dur (0=sinirsiz)")
    args = ap.parse_args()
    if args.maksimum_hiz:
        args.hizli = True
    varsayilan_poz_aralik = 3 if args.maksimum_hiz else (2 if args.hizli else 1)
    varsayilan_arac_aralik = 5 if args.maksimum_hiz else (3 if args.hizli else 2)
    args.arac_aralik = max(1, int(args.arac_aralik if args.arac_aralik is not None else varsayilan_arac_aralik))
    args.poz_aralik = max(1, int(args.poz_aralik if args.poz_aralik is not None else varsayilan_poz_aralik))
    if args.titreme_telafi is None:
        args.titreme_telafi = "kapali" if args.hizli else "otomatik"
    if args.hizli:
        cv2.setNumThreads(1)

    def _yeni_kamera() -> Optional[KameraHareketi]:
        return KameraHareketi() if args.titreme_telafi == "otomatik" else None

    headless = args.headless or args.web_port > 0

    ongorucu = PozOngorucu(
        onnx_yolu=args.model_dir / "simlpe_2d.onnx",
        tidl_dizin=args.model_dir / "simlpe_2d_tidl",
        kalibrasyon_yolu=args.model_dir / "kalibrasyon.json",
        cpu_only=args.cpu,
        fps=args.model_fps,
        tidl_core_number=2 if args.hizli else 1,
    )
    takipci = CokluTakipci(pencere=20, iou_esigi=0.18)
    guvenlik = GuvenlikMotoru(fps=args.fps)

    panel: Optional[WebPanelSunucu] = None
    if args.web_port > 0:
        panel = WebPanelSunucu(host=args.web_host, port=args.web_port, yukleme_dizini=args.yukleme_dir)
        panel.baslat()
        print(
            f"[AzizVision] Web paneli acik: http://{args.web_host}:{panel.gercek_port}/ "
            f"(akış: /stream.mjpg, telemetri: /api/durum)",
            flush=True,
        )

    yazici: Optional[cv2.VideoWriter] = None
    kare_no = 0
    hedef_sure = 1.0 / max(args.fps, 1.0)

    try:
        if args.test_seti is not None:
            for kare, poz_list, arac_list, kaynak_etiketi, yeni_dizi in _test_seti_akisi(
                args.test_seti, dongu=args.dongu
            ):
                if yeni_dizi:
                    takipci = CokluTakipci(pencere=20, iou_esigi=0.18)
                    kare_no = 0
                t0 = time.perf_counter()
                kare, durum = _hud_ve_panel_isle(
                    kare,
                    kare_no,
                    kare_no / args.fps,
                    poz_list,
                    arac_list,
                    takipci,
                    ongorucu,
                    guvenlik,
                    args.fps,
                    kaynak_etiketi,
                    t0,
                    hizli_cizim=args.hizli,
                )
                if panel is not None:
                    panel.guncelle(kare, durum)
                if args.cikti is not None:
                    if yazici is None:
                        h, w = kare.shape[:2]
                        yazici = cv2.VideoWriter(str(args.cikti), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                    yazici.write(kare)
                if not headless:
                    cv2.imshow("AzizVision — Proaktif TTC", kare)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                if panel is not None:
                    kalan = hedef_sure - (time.perf_counter() - t0)
                    if kalan > 0:
                        time.sleep(kalan)
                kare_no += 1
        else:
            poz_motor = PozMotoru(
                onnx_yolu=args.model_dir / "yolox_s_pose_640.onnx",
                tidl_dizin=args.model_dir / "yolox_pose_tidl",
                cpu_only=args.cpu,
                tidl_core_number=1,
            )
            arac_motor = AracMotoru(
                onnx_yolu=args.model_dir / "yolox_nano_veh_416.onnx",
                tidl_dizin=args.model_dir / "yolox_veh_tidl",
                cpu_only=args.cpu,
                tidl_core_number=2 if args.hizli else 1,
            )
            # cikarim_kilidi: C7x tespit modelleri; ongoru_kilidi: takip/ongoru/cizim. Web istemci yolu
            # ikisini de (sirayla) alir; video yolu boru hattinda tespit ile ongoruyu ayri tutar.
            cikarim_kilidi = threading.RLock()
            ongoru_kilidi = threading.RLock()
            iki_c7x = (
                args.hizli
                and poz_motor.aktif_saglayici == "TIDLExecutionProvider"
                and arac_motor.aktif_saglayici == "TIDLExecutionProvider"
            )
            model_havuzu = ThreadPoolExecutor(max_workers=2, thread_name_prefix="c7x") if iki_c7x else None

            def _modelleri_calistir(bgr: np.ndarray, k_no: int):
                poz_aktif = k_no % args.poz_aralik == 0
                arac_aktif = k_no % args.arac_aralik == 0
                if model_havuzu is not None and poz_aktif and arac_aktif:
                    f_poz = model_havuzu.submit(poz_motor.tespit_et, bgr)
                    f_arac = model_havuzu.submit(arac_motor.tespit_et, bgr)
                    return f_poz.result(), f_arac.result()
                with cikarim_kilidi:
                    pz = poz_motor.tespit_et(bgr) if poz_aktif else []
                    ar = arac_motor.tespit_et(bgr) if arac_aktif else None
                return pz, ar

            if panel is not None:
                istemciler: Dict[str, Dict[str, object]] = {}

                def _istemci_kare_isle(istemci_id: str, bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
                    simdi = time.perf_counter()
                    if bgr.shape[1] > 640:
                        olcek = 640.0 / float(bgr.shape[1])
                        bgr = cv2.resize(
                            bgr,
                            (640, max(2, int(round(bgr.shape[0] * olcek)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    with cikarim_kilidi:
                        # 60 sn bos kalan istemcileri temizle
                        for k_id in [k for k, v in istemciler.items() if (simdi - float(v["son_t"])) > 60.0]:
                            istemciler.pop(k_id, None)
                        st = istemciler.get(istemci_id)
                        if st is None:
                            st = {
                                "takipci": CokluTakipci(pencere=20, iou_esigi=0.18),
                                "kare_no": 0,
                                "bas_t": simdi,
                                "son_t": simdi,
                                "fps": 10.0,
                                "kamera": _yeni_kamera(),
                            }
                            istemciler[istemci_id] = st
                        dt = max(simdi - float(st["son_t"]), 1e-3)
                        st["son_t"] = simdi
                        anlik_fps = float(np.clip(1.0 / dt, 4.0, 30.0))
                        st["fps"] = 0.3 * anlik_fps + 0.7 * float(st["fps"])
                        k_no = int(st["kare_no"])
                        t0_c = time.perf_counter()
                        with ongoru_kilidi:
                            pozlar_c, araclar_c = _modelleri_calistir(bgr, k_no)
                            out_kare, out_durum = _hud_ve_panel_isle(
                                bgr,
                                k_no,
                                simdi - float(st["bas_t"]),
                                [(p.bbox, p.eklemler, p.eklem_guven) for p in pozlar_c],
                                None if araclar_c is None else [(a.bbox, a.sinif_adi) for a in araclar_c],
                                st["takipci"],
                                ongorucu,
                                guvenlik,
                                float(st["fps"]),
                                "canli-kamera",
                                t0_c,
                                kamera=st["kamera"],
                                arac_aralik=args.arac_aralik,
                                hizli_cizim=args.hizli,
                            )
                        st["kare_no"] = k_no + 1
                        return out_kare, out_durum

                panel.kare_isleyici_ayarla(_istemci_kare_isle)
            kaynak: object = int(args.kaynak) if args.kaynak.isdigit() else args.kaynak
            aktif_kaynak_adi = Path(args.kaynak).name if not isinstance(kaynak, int) else f"kamera:{kaynak}"
            cap = cv2.VideoCapture(kaynak)
            if not cap.isOpened():
                raise RuntimeError(f"Video kaynagi acilamadi: {args.kaynak}")
            if args.hizli and isinstance(kaynak, int):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or args.fps)
            if vid_fps < 5.0 or vid_fps > 120.0:
                vid_fps = float(args.fps)
            kamera = _yeni_kamera()

            def _tespit(k_bgr: np.ndarray, k_no: int):
                """C7x asamasi: araliklarla poz ve arac tespiti."""
                return _modelleri_calistir(k_bgr, k_no)

            # Iki asamali boru hatti: C7x sonraki karenin tespitini yaparken CPU bu karenin
            # takip + ongoru + cizimini yapar (verim ~max(asama) olur, toplam yerine).
            havuz = None if args.seri else ThreadPoolExecutor(max_workers=1, thread_name_prefix="tespit")
            bekleyen = None  # (kare, kare_no, etkin_fps, gelecek_tespit)
            son_cikis_t = time.perf_counter()

            def _sifirla() -> None:
                nonlocal takipci, kare_no, bekleyen, kamera
                takipci = CokluTakipci(pencere=20, iou_esigi=0.18)
                kamera = _yeni_kamera()
                kare_no = 0
                bekleyen = None

            try:
                while True:
                    if panel is not None:
                        yeni_vid = panel.bekleyen_video_al()
                        if yeni_vid is not None:
                            yeni_cap = cv2.VideoCapture(str(yeni_vid))
                            if yeni_cap.isOpened():
                                cap.release()
                                cap = yeni_cap
                                kaynak = str(yeni_vid)
                                aktif_kaynak_adi = yeni_vid.name
                                vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or args.fps)
                                if vid_fps < 5.0 or vid_fps > 120.0:
                                    vid_fps = float(args.fps)
                                _sifirla()
                    adim = 2 if (args.cpu and panel is not None and not isinstance(kaynak, int) and vid_fps >= 24.0) else 1
                    ok, kare = cap.read()
                    if args.max_kare and kare_no >= args.max_kare:
                        ok = False
                    if ok and adim > 1:
                        cap.grab()
                    if not ok:
                        if args.dongu and not isinstance(kaynak, int):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            _sifirla()
                            continue
                        break
                    max_genislik = 640 if args.hizli else (720 if panel is not None else None)
                    if max_genislik is not None and kare.shape[1] > max_genislik:
                        olcek = float(max_genislik) / float(kare.shape[1])
                        kare = cv2.resize(
                            kare,
                            (max_genislik, max(2, int(round(kare.shape[0] * olcek)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    etkin_fps = vid_fps / float(adim)
                    is_ = havuz.submit(_tespit, kare, kare_no) if havuz is not None else _tespit(kare, kare_no)
                    simdiki = (kare, kare_no, etkin_fps, is_)
                    kare_no += 1
                    if havuz is not None:
                        onceki, bekleyen = bekleyen, simdiki
                        if onceki is None:
                            continue  # boru hatti doluyor
                    else:
                        onceki = simdiki
                    o_kare, o_no, o_fps, o_is = onceki
                    pozlar, araclar = o_is.result() if havuz is not None else o_is
                    with ongoru_kilidi:
                        o_kare, durum = _hud_ve_panel_isle(
                            o_kare,
                            o_no,
                            o_no / max(o_fps, 1.0),
                            [(p.bbox, p.eklemler, p.eklem_guven) for p in pozlar],
                            None if araclar is None else [(a.bbox, a.sinif_adi) for a in araclar],
                            takipci,
                            ongorucu,
                            guvenlik,
                            o_fps,
                            aktif_kaynak_adi,
                            son_cikis_t,  # HUD FPS = cikis verimi (boru hattinda gecikme degil)
                            kamera=kamera,
                            arac_aralik=args.arac_aralik,
                            hizli_cizim=args.hizli,
                        )
                    son_cikis_t = time.perf_counter()
                    if panel is not None:
                        panel.guncelle(o_kare, durum)
                    if args.cikti is not None:
                        if yazici is None:
                            h, w = o_kare.shape[:2]
                            yazici = cv2.VideoWriter(str(args.cikti), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                        yazici.write(o_kare)
                    if not headless:
                        cv2.imshow("AzizVision — Proaktif TTC", o_kare)
                        if cv2.waitKey(1) & 0xFF == 27:
                            break
            finally:
                if havuz is not None:
                    havuz.shutdown(wait=True)
                if model_havuzu is not None:
                    model_havuzu.shutdown(wait=True)
                cap.release()
    except KeyboardInterrupt:
        pass
    finally:
        if panel is not None:
            panel.durdur()
        if yazici is not None:
            yazici.release()
        if not headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

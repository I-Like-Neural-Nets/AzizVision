"""Coklu yaya ve arac takipci (IoU eslestirme + T=20 kayan pencere tamponu)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ongoru import SingerKalman2D


def _afin(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(..., 2) noktalara 2x3 afin donusum (kamera hareketi telafisi)."""
    p = np.asarray(p, dtype=np.float32)
    return (p @ M[:, :2].T.astype(np.float32) + M[:, 2].astype(np.float32)).astype(np.float32)


def _kutu_afin(M: np.ndarray, k: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    kose = _afin(M, np.array([[k[0], k[1]], [k[2], k[1]], [k[0], k[3]], [k[2], k[3]]], dtype=np.float32))
    return (float(kose[:, 0].min()), float(kose[:, 1].min()), float(kose[:, 0].max()), float(kose[:, 1].max()))


def kutu_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    kes = iw * ih
    if kes <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return kes / max(aa + ab - kes, 1e-6)


@dataclass
class YayaIzi:
    iz_id: int
    son_bbox: Tuple[float, float, float, float]
    son_gorulme: int
    pencere_uzunlugu: int = 20
    poz_tampon: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=20))
    guven_tampon: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=20))
    zaman_tampon: Deque[float] = field(default_factory=lambda: deque(maxlen=20))
    kok_filtre: SingerKalman2D = field(default_factory=lambda: SingerKalman2D(alpha=2.2, sigma_a=12.0, r=20.0))
    yumusak_gel_poz: Optional[np.ndarray] = None
    yumusak_alfa: float = 0.0

    def __post_init__(self) -> None:
        self.poz_tampon = deque(maxlen=self.pencere_uzunlugu)
        self.guven_tampon = deque(maxlen=self.pencere_uzunlugu)
        self.zaman_tampon = deque(maxlen=self.pencere_uzunlugu)

    def ekle(self, t: float, kare: int, bbox: Tuple[float, float, float, float], poz: np.ndarray, guven: np.ndarray) -> None:
        self.son_bbox = bbox
        self.son_gorulme = kare
        p = np.asarray(poz, dtype=np.float32).copy()
        g = np.asarray(guven, dtype=np.float32).copy()
        # Eksik/dusuk guvenli eklemleri bir onceki kareden doldur ve hafif EMA ile titremeyi azalt
        if len(self.poz_tampon) > 0:
            onceki = self.poz_tampon[-1]
            maske = g < 0.30
            p[maske] = onceki[maske]
            p[~maske] = 0.65 * p[~maske] + 0.35 * onceki[~maske]
        self.poz_tampon.append(p)
        self.guven_tampon.append(g)
        self.zaman_tampon.append(float(t))
        kok = 0.5 * (p[11] + p[12])
        self.kok_filtre.guncelle(t, float(kok[0]), float(kok[1]))

    def donustur(self, M: np.ndarray) -> None:
        """Kamera hareketi telafisi: tum gecmisi simdiki kare koordinatlarina tasir."""
        self.poz_tampon = deque((_afin(M, p) for p in self.poz_tampon), maxlen=self.pencere_uzunlugu)
        if self.yumusak_gel_poz is not None:
            self.yumusak_gel_poz = _afin(M, self.yumusak_gel_poz)
        self.son_bbox = _kutu_afin(M, self.son_bbox)
        self.kok_filtre.donustur(M)

    @property
    def hazir_mi(self) -> bool:
        return len(self.poz_tampon) == self.pencere_uzunlugu

    def gecmis_dizi(self, fps: Optional[float] = None) -> np.ndarray:
        """Poz geçmişini modelin örnekleme frekansına gerekirse doğrusal örnekler."""
        pozlar = np.stack(list(self.poz_tampon), axis=0)
        if fps is None or len(pozlar) < 2:
            return pozlar
        zamanlar = np.asarray(self.zaman_tampon, dtype=np.float64)
        hedef = zamanlar[-1] - np.arange(self.pencere_uzunlugu - 1, -1, -1) / max(float(fps), 1e-6)
        yeniden = np.empty((len(hedef), 17, 2), dtype=np.float32)
        for eklem in range(17):
            for eksen in range(2):
                yeniden[:, eklem, eksen] = np.interp(
                    hedef, zamanlar, pozlar[:, eklem, eksen],
                    left=pozlar[0, eklem, eksen], right=pozlar[-1, eklem, eksen],
                )
        return yeniden

    def gecmis_dizi_doldur(self, fps: Optional[float] = None) -> np.ndarray:
        """Tampon T'den kisa ise ilk gozlemle soldan doldurarak (T, 17, 2) dondurur."""
        if fps is not None and len(self.poz_tampon) > 0:
            mevcut = list(self.poz_tampon)
            zamanlar = np.asarray(self.zaman_tampon, dtype=np.float64)
            hedef = zamanlar[-1] - np.arange(self.pencere_uzunlugu - 1, -1, -1) / max(float(fps), 1e-6)
            sonuc = np.empty((len(hedef), 17, 2), dtype=np.float32)
            seri = np.stack(mevcut, axis=0)
            for eklem in range(17):
                for eksen in range(2):
                    sonuc[:, eklem, eksen] = np.interp(
                        hedef, zamanlar, seri[:, eklem, eksen],
                        left=seri[0, eklem, eksen], right=seri[-1, eklem, eksen],
                    )
            return sonuc
        mevcut = list(self.poz_tampon)
        eksik = self.pencere_uzunlugu - len(mevcut)
        if eksik > 0:
            mevcut = [mevcut[0]] * eksik + mevcut
        return np.stack(mevcut, axis=0)


@dataclass
class AracIzi:
    iz_id: int
    son_bbox: Tuple[float, float, float, float]
    sinif_adi: str
    son_gorulme: int
    filtre: SingerKalman2D = field(default_factory=lambda: SingerKalman2D(alpha=1.5, sigma_a=6.0))

    def ekle(self, t: float, kare: int, bbox: Tuple[float, float, float, float]) -> None:
        self.son_bbox = bbox
        self.son_gorulme = kare
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = float(bbox[3])
        self.filtre.guncelle(t, cx, cy)

    def donustur(self, M: np.ndarray) -> None:
        self.son_bbox = _kutu_afin(M, self.son_bbox)
        self.filtre.donustur(M)

    def gelecek_kutu(self, dt: float) -> Tuple[Tuple[float, float, float, float], Tuple[float, float]]:
        (px, py), (sx, sy) = self.filtre.ongor(dt)
        w = self.son_bbox[2] - self.son_bbox[0]
        h = self.son_bbox[3] - self.son_bbox[1]
        return (px - 0.5 * w, py - h, px + 0.5 * w, py), (sx, sy)


class CokluTakipci:
    """Yaya ve arac izlerini ayni kare zaman damgasiyla gunceller."""

    def __init__(self, pencere: int = 20, iou_esigi: float = 0.25, max_kayip_kare: int = 15) -> None:
        self.pencere = pencere
        self.iou_esigi = iou_esigi
        self.max_kayip_kare = max_kayip_kare
        self.yayalar: Dict[int, YayaIzi] = {}
        self.araclar: Dict[int, AracIzi] = {}
        self._sonraki_yaya_id = 1
        self._sonraki_arac_id = 1

    def kamera_hareketi_uygula(self, M: np.ndarray) -> None:
        """Onceki->simdiki kare 2x3 afin donusumle tum izleri simdiki kare koordinatlarina tasir.

        Boylece kamera titremesi/sallanmasi yaya ve arac hizlarina sahte hareket olarak girmez.
        """
        for iz in self.yayalar.values():
            iz.donustur(M)
        for aiz in self.araclar.values():
            aiz.donustur(M)

    def _eslestir(
        self,
        mevcut_kutular: Dict[int, Tuple[float, float, float, float]],
        yeni_kutular: Sequence[Tuple[float, float, float, float]],
    ) -> Tuple[List[Tuple[int, int]], List[int]]:
        eslesenler: List[Tuple[int, int]] = []
        kullanilan_iz = set()
        kullanilan_tespit = set()
        adaylar = []
        for iz_id, k1 in mevcut_kutular.items():
            c1x, c1y = 0.5 * (k1[0] + k1[2]), 0.5 * (k1[1] + k1[3])
            boy1 = max(k1[2] - k1[0], k1[3] - k1[1], 20.0)
            for idx, k2 in enumerate(yeni_kutular):
                iou = kutu_iou(k1, k2)
                if iou >= self.iou_esigi:
                    adaylar.append((1.0 + iou, iz_id, idx))
                else:
                    c2x, c2y = 0.5 * (k2[0] + k2[2]), 0.5 * (k2[1] + k2[3])
                    mesafe = float(np.hypot(c2x - c1x, c2y - c1y))
                    if mesafe <= 0.55 * boy1:
                        adaylar.append((0.5 * (1.0 - mesafe / (0.55 * boy1)), iz_id, idx))
        adaylar.sort(reverse=True)
        for _, iz_id, idx in adaylar:
            if iz_id in kullanilan_iz or idx in kullanilan_tespit:
                continue
            kullanilan_iz.add(iz_id)
            kullanilan_tespit.add(idx)
            eslesenler.append((iz_id, idx))
        yeni_kalan = [i for i in range(len(yeni_kutular)) if i not in kullanilan_tespit]
        return eslesenler, yeni_kalan

    def guncelle(
        self,
        t: float,
        kare: int,
        yaya_tespitleri: Sequence[Tuple[Tuple[float, float, float, float], np.ndarray, np.ndarray]],
        arac_tespitleri: Optional[Sequence[Tuple[Tuple[float, float, float, float], str]]],
    ) -> Tuple[Dict[int, YayaIzi], Dict[int, AracIzi]]:
        # Yayalar
        es_y, yeni_y = self._eslestir(
            {k: v.son_bbox for k, v in self.yayalar.items()},
            [x[0] for x in yaya_tespitleri],
        )
        for iz_id, idx in es_y:
            bbox, poz, guven = yaya_tespitleri[idx]
            self.yayalar[iz_id].ekle(t, kare, bbox, poz, guven)
        for idx in yeni_y:
            bbox, poz, guven = yaya_tespitleri[idx]
            iz = YayaIzi(self._sonraki_yaya_id, bbox, kare, pencere_uzunlugu=self.pencere)
            iz.ekle(t, kare, bbox, poz, guven)
            self.yayalar[self._sonraki_yaya_id] = iz
            self._sonraki_yaya_id += 1
        self.yayalar = {
            k: v for k, v in self.yayalar.items() if (kare - v.son_gorulme) <= self.max_kayip_kare
        }

        # Araclar (None: bu karede arac tespiti calistirilmadi; izler dokunulmadan korunur,
        # ayni kutuyu tekrar vermek Kalman'a sahte "durdu" olcumu olurdu)
        if arac_tespitleri is None:
            return self.yayalar, self.araclar
        es_a, yeni_a = self._eslestir(
            {k: v.son_bbox for k, v in self.araclar.items()},
            [x[0] for x in arac_tespitleri],
        )
        for iz_id, idx in es_a:
            bbox, _ = arac_tespitleri[idx]
            self.araclar[iz_id].ekle(t, kare, bbox)
        for idx in yeni_a:
            bbox, sinif_adi = arac_tespitleri[idx]
            iz = AracIzi(self._sonraki_arac_id, bbox, sinif_adi, kare)
            iz.ekle(t, kare, bbox)
            self.araclar[self._sonraki_arac_id] = iz
            self._sonraki_arac_id += 1
        self.araclar = {
            k: v for k, v in self.araclar.items() if (kare - v.son_gorulme) <= self.max_kayip_kare
        }
        return self.yayalar, self.araclar

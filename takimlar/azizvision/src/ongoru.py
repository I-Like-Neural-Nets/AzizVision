"""AzizVision Hareket Ongorusu: Singer Kalman + 2B DCT-MLP (ONNX/TIDL) + Kemik Korumasi.

- SingerKalman1D / SingerKalman2D: sonumlu ivmeli (Ornstein-Uhlenbeck) Kalman filtresi
  (da/dt = -alpha * a + w, alpha in [1.5, 2.5] s^-1).
- kemik_uzunlugu_projeksiyonu: agac sirali anatomik kemik uzunlugu korumasi (%0.0 hata).
- PozOngorucu: simlpe_2d.onnx (TIDLExecutionProvider / CPUExecutionProvider) + Singer Kalman
  + kemik projeksiyonu + conformal q90 belirsizlik birlesimi.
- Kalman1D / KisiOngoru: geriye donuk uyumlu temel arayuz.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from ort_utils import oturum_ac

log = logging.getLogger("azizvision.ongoru")

# Agac sirali kemik zincirleri: ebeveyn -> cocuk (kalcadan uclara)
KEMIK_AGACI: Tuple[Tuple[int, int], ...] = (
    (11, 5),   # sol kalca -> sol omuz
    (12, 6),   # sag kalca -> sag omuz
    (5, 7),    # sol omuz -> sol dirsek
    (7, 9),    # sol dirsek -> sol bilek
    (6, 8),    # sag omuz -> sag dirsek
    (8, 10),   # sag dirsek -> sag bilek
    (11, 13),  # sol kalca -> sol diz
    (13, 15),  # sol diz -> sol ayak bilegi
    (12, 14),  # sag kalca -> sag diz
    (14, 16),  # sag diz -> sag ayak bilegi
)

COCO_KEMIKLER: Tuple[Tuple[int, int], ...] = (
    (11, 12),
    (5, 6),
    *KEMIK_AGACI,
)


def _dct_matrisi(M: int = 60, K: int = 24) -> np.ndarray:
    n = np.arange(M, dtype=np.float64)[None, :]
    k = np.arange(K, dtype=np.float64)[:, None]
    C = np.cos(np.pi * (2.0 * n + 1.0) * k / (2.0 * M))
    C[0, :] *= math.sqrt(1.0 / M)
    if K > 1:
        C[1:, :] *= math.sqrt(2.0 / M)
    return C.astype(np.float32)

_KEMIK_A = np.array([a for a, _ in COCO_KEMIKLER])
_KEMIK_B = np.array([b for _, b in COCO_KEMIKLER])


class SingerKalman1D:
    """Tek eksen icin Singer (sonumlu ivme / Ornstein-Uhlenbeck) Kalman filtresi.

    Durum: [konum, hiz, ivme]^T, da/dt = -alpha * a + w.
    Sabit ivmeli filtrenin aksine 1-2 sn ufukta ivmeyi ustel olarak sonumler ve
    yayalarin/araclarin gercekci olmayan parabolik savrulmasini engeller.
    """

    def __init__(
        self,
        konum: float,
        alpha: float = 2.0,
        sigma_a: float = 2.5,
        r: float = 4.0,
        hiz_belirsizligi: float = 100.0,
    ) -> None:
        self.alpha = max(float(alpha), 1e-3)
        self.sigma_a = float(sigma_a)
        self.r = float(r)
        self.x = np.array([float(konum), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([self.r, float(hiz_belirsizligi), float(sigma_a ** 2)])

    def _F(self, dt: float) -> np.ndarray:
        a = self.alpha
        e = math.exp(-a * dt)
        f02 = (a * dt - 1.0 + e) / (a * a)
        f12 = (1.0 - e) / a
        return np.array(
            [
                [1.0, dt, f02],
                [0.0, 1.0, f12],
                [0.0, 0.0, e],
            ],
            dtype=np.float64,
        )

    def _Q(self, dt: float) -> np.ndarray:
        a = self.alpha
        q = 2.0 * a * (self.sigma_a ** 2)
        dt2, dt3, dt4, dt5 = dt ** 2, dt ** 3, dt ** 4, dt ** 5
        # Kucuk dt icin kararli Singer surec gurultusu yaklasimi
        return q * np.array(
            [
                [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
                [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
                [dt3 / 6.0, dt2 / 2.0, dt],
            ],
            dtype=np.float64,
        )

    def tahmin_et(self, dt: float) -> None:
        if dt <= 0.0:
            return
        F = self._F(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self._Q(dt)

    def guncelle(self, olcum: float) -> None:
        S = self.P[0, 0] + self.r
        K = self.P[:, 0] / S
        y = float(olcum) - self.x[0]
        self.x = self.x + K * y
        I_KH = np.eye(3) - np.outer(K, np.array([1.0, 0.0, 0.0]))
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * self.r

    def ileri(self, dt: float) -> Tuple[float, float]:
        """Filtre durumunu degistirmeden dt sn sonraki (konum, 1-sigma) dondurur."""
        if dt <= 0.0:
            return float(self.x[0]), math.sqrt(max(float(self.P[0, 0]), 0.0))
        F = self._F(dt)
        x_f = F @ self.x
        P_f = F @ self.P @ F.T + self._Q(dt)
        return float(x_f[0]), math.sqrt(max(float(P_f[0, 0]), 0.0))

    @property
    def konum(self) -> float:
        return float(self.x[0])

    @property
    def hiz(self) -> float:
        return float(self.x[1])


@dataclass
class SingerKalman2D:
    """2B yaya koku veya arac taban-orta noktasi icin Singer Kalman takip/ongorucusu."""

    alpha: float = 2.0
    sigma_a: float = 2.5
    r: float = 4.0
    _fx: Optional[SingerKalman1D] = field(default=None, init=False, repr=False)
    _fy: Optional[SingerKalman1D] = field(default=None, init=False, repr=False)
    _t: Optional[float] = field(default=None, init=False, repr=False)

    def guncelle(self, t: float, x: float, y: float) -> None:
        if self._fx is None:
            self._fx = SingerKalman1D(x, alpha=self.alpha, sigma_a=self.sigma_a, r=self.r)
            self._fy = SingerKalman1D(y, alpha=self.alpha, sigma_a=self.sigma_a, r=self.r)
        else:
            dt = float(t) - float(self._t)
            if dt <= 0.0:
                return
            self._fx.tahmin_et(dt)
            self._fy.tahmin_et(dt)
            self._fx.guncelle(x)
            self._fy.guncelle(y)
        self._t = float(t)

    @property
    def konum(self) -> Tuple[float, float]:
        if self._fx is None or self._fy is None:
            return (0.0, 0.0)
        return (self._fx.konum, self._fy.konum)

    @property
    def hiz(self) -> Tuple[float, float]:
        if self._fx is None or self._fy is None:
            return (0.0, 0.0)
        return (self._fx.hiz, self._fy.hiz)

    def donustur(self, M: np.ndarray) -> None:
        """Kamera hareketi telafisi: durumu (konum, hiz, ivme) 2x3 afin M ile yeni kare koordinatlarina tasir.

        Konum afin, hiz ve ivme dogrusal kisimla donusur; kovaryans kucuk donmelerde korunur.
        """
        if self._fx is None or self._fy is None:
            return
        A = np.asarray(M, dtype=np.float64)[:, :2]
        t = np.asarray(M, dtype=np.float64)[:, 2]
        S = np.stack([self._fx.x, self._fy.x])  # (2 eksen, 3 durum)
        yeni = A @ S
        yeni[:, 0] += t
        self._fx.x, self._fy.x = yeni[0].copy(), yeni[1].copy()

    def ongor(self, dt: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """dt sn sonraki ((x, y), (sigma_x, sigma_y)) tahminini dondurur."""
        if self._fx is None or self._fy is None:
            return (0.0, 0.0), (0.0, 0.0)
        (x, sx), (y, sy) = self._fx.ileri(dt), self._fy.ileri(dt)
        return (x, y), (sx, sy)


_SINGER_ILERI_ONBELLEK: Dict[Tuple[float, float, int], np.ndarray] = {}


def _singer_F(a: float, dt: float) -> np.ndarray:
    e = math.exp(-a * dt)
    return np.array(
        [[1.0, dt, (a * dt - 1.0 + e) / (a * a)], [0.0, 1.0, (1.0 - e) / a], [0.0, 0.0, e]],
        dtype=np.float64,
    )


def _singer_Q(a: float, sigma_a: float, dt: float) -> np.ndarray:
    q = 2.0 * a * (sigma_a ** 2)
    dt2, dt3, dt4, dt5 = dt ** 2, dt ** 3, dt ** 4, dt ** 5
    return q * np.array(
        [[dt5 / 20.0, dt4 / 8.0, dt3 / 6.0], [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0], [dt3 / 6.0, dt2 / 2.0, dt]],
        dtype=np.float64,
    )


def singer_kok_ongor(
    olcumler: np.ndarray,
    dt: float,
    N: int,
    alpha: float = 2.0,
    sigma_a: float = 2.5,
    r: float = 4.0,
    hiz_belirsizligi: float = 100.0,
) -> np.ndarray:
    """(T, 2) esit aralikli olcumden (N, 2) gelecek konum dondurur.

    SingerKalman2D ile birebir ayni matematik; iki eksen ayni P'yi paylastigi icin
    tek (3, 2) durumda birlikte filtrelenir ve ufuk matrisleri onbellege alinir.
    """
    a = max(float(alpha), 1e-3)
    z = np.asarray(olcumler, dtype=np.float64)
    F = _singer_F(a, dt)
    Q = _singer_Q(a, float(sigma_a), dt)
    X = np.zeros((3, 2), dtype=np.float64)
    X[0] = z[0]
    P = np.diag([float(r), float(hiz_belirsizligi), float(sigma_a) ** 2])
    I3 = np.eye(3)
    e0 = np.array([1.0, 0.0, 0.0])
    for i in range(1, z.shape[0]):
        X = F @ X
        P = F @ P @ F.T + Q
        K = P[:, 0] / (P[0, 0] + r)
        X = X + np.outer(K, z[i] - X[0])
        I_KH = I3 - np.outer(K, e0)
        P = I_KH @ P @ I_KH.T + np.outer(K, K) * r
    anahtar = (a, round(float(dt), 9), int(N))
    Fs = _SINGER_ILERI_ONBELLEK.get(anahtar)
    if Fs is None:
        Fs = np.stack([_singer_F(a, (j + 1) * dt) for j in range(N)], axis=0)
        _SINGER_ILERI_ONBELLEK[anahtar] = Fs
    return (Fs @ X)[:, 0, :].astype(np.float32)


def olcum_gurultusu_tahmini(olcumler: np.ndarray, carpan: float = 2.0, taban: float = 0.25) -> float:
    """Esit aralikli (T, 2) olcumlerin ikinci farkindan saglam (MAD) olcum gurultusu varyansi.

    Beyaz gurultu icin Var(d2) = 6 * sigma^2. Gercek ivme de d2'ye katkida bulundugu icin
    tahmin muhafazakardir; ``carpan`` ve ``taban`` dogrulama setlerinde secilmistir.
    """
    z = np.asarray(olcumler, dtype=np.float64)
    if z.shape[0] < 4:
        return float(taban) * float(carpan)
    d2 = np.diff(z, n=2, axis=0)
    s = 1.4826 * np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0)
    return float(carpan) * max(float(np.mean(s ** 2)) / 6.0, float(taban))


# Geriye donuk uyumluluk takma adlari
Kalman1D = SingerKalman1D
KisiOngoru = SingerKalman2D


def medyan_kemik_uzunluklari(gecmis_poz: np.ndarray, eps: float = 1e-6) -> Dict[Tuple[int, int], float]:
    """(T, 17, 2) gecmis poz dizisinden her kemik icin medyan uzunlugu hesaplar."""
    p = np.asarray(gecmis_poz, dtype=np.float32)
    d = np.linalg.norm(p[:, _KEMIK_B, :] - p[:, _KEMIK_A, :], axis=-1)  # (T, kemik)
    med = np.median(d, axis=0)
    return {kemik: float(max(m, eps)) for kemik, m in zip(COCO_KEMIKLER, med)}


def kemik_uzunlugu_hatasi_yuzde(
    poz_dizi: np.ndarray, referans_uzunluklar: Dict[Tuple[int, int], float], eps: float = 1e-6
) -> float:
    """Ongorulen poz dizisindeki ortalama goreli kemik uzunlugu hatasini (%) dondurur."""
    p = np.asarray(poz_dizi, dtype=np.float32)
    hatalar = []
    for (a, b), ref in referans_uzunluklar.items():
        if ref <= eps:
            continue
        d = np.linalg.norm(p[:, b, :] - p[:, a, :], axis=-1)
        hatalar.append(float(np.mean(np.abs(d - ref) / ref)) * 100.0)
    return float(np.mean(hatalar)) if hatalar else 0.0


def _kemikleri_kilitle(out: np.ndarray, kemikler: Sequence[Tuple[int, int, float]], eps: float) -> None:
    """KEMIK_AGACI sirasiyla her cocuk eklemi ebeveyninden tam referans uzunluga yansitir (yerinde)."""
    for ebeveyn, cocuk, ref in kemikler:
        vektor = out[:, cocuk, :] - out[:, ebeveyn, :]
        uzun = np.sqrt((vektor * vektor).sum(axis=-1))
        kucuk = uzun <= eps
        olcek = (ref / np.maximum(uzun, eps))[:, None]
        yeni = out[:, ebeveyn, :] + vektor * olcek
        if kucuk.any():
            yeni[kucuk] = out[kucuk, ebeveyn, :] + np.array([0.0, ref], dtype=out.dtype)
        out[:, cocuk, :] = yeni


def kemik_uzunlugu_projeksiyonu(
    poz_dizi: np.ndarray,
    referans_uzunluklar: Dict[Tuple[int, int], float],
    max_eklem_hiz: Optional[float] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Agac sirali kinematik kemik uzunlugu projeksiyonu + hiz sinirlama.

    Kalca genisligini (11-12) kok etrafinda simetrik korur, ardindan KEMIK_AGACI
    boyunca her cocuk eklemi ebeveyninden tam referans kemik uzunluguna yansitir.
    Sonuc: agac kemiklerinde %0.0 kemik uzunlugu hatasi.
    """
    out = np.asarray(poz_dizi, dtype=np.float32).copy()
    if out.ndim != 3 or out.shape[1:] != (17, 2):
        raise ValueError(f"Beklenen sekil (F, 17, 2), gelen: {out.shape}")

    F = out.shape[0]
    kalca_ref = referans_uzunluklar.get((11, 12), 0.0)
    if kalca_ref > eps:
        orta = 0.5 * (out[:, 11, :] + out[:, 12, :])
        yon = out[:, 12, :] - out[:, 11, :]
        uzun = np.sqrt((yon * yon).sum(axis=-1))
        birim = yon / np.maximum(uzun, eps)[:, None]
        birim[uzun <= eps] = (1.0, 0.0)
        out[:, 11, :] = orta - 0.5 * kalca_ref * birim
        out[:, 12, :] = orta + 0.5 * kalca_ref * birim

    kemikler = [
        (e, c, float(referans_uzunluklar.get((e, c), 0.0)))
        for e, c in KEMIK_AGACI
        if referans_uzunluklar.get((e, c), 0.0) > eps
    ]
    _kemikleri_kilitle(out, kemikler, eps)

    if max_eklem_hiz is not None and max_eklem_hiz > 0 and F > 1:
        mh = float(max_eklem_hiz)
        ham = np.diff(out, axis=0)
        if not (np.sqrt((ham * ham).sum(axis=-1)) > mh).any():
            # Hicbir eklem siniri asmiyor: sirali sinirlama hicbir seyi degistirmez.
            return out
        for t in range(1, F):
            delta = out[t] - out[t - 1]
            norm = np.sqrt((delta * delta).sum(axis=-1))
            katsayi = np.minimum(1.0, mh / np.maximum(norm, eps))
            out[t] = out[t - 1] + delta * katsayi[:, None]
        # Hiz sinirlamasi sonrasinda kemik uzunlugunu tekrar sifir hataya kilitle
        _kemikleri_kilitle(out, kemikler, eps)

    return out


def singer_kok_ongor_toplu(
    olcumler: np.ndarray,
    dt: float,
    N: int,
    alpha: float,
    sigma_a: np.ndarray,
    r: np.ndarray,
    hiz_belirsizligi: float = 100.0,
) -> np.ndarray:
    """``singer_kok_ongor``un B kisilik toplu (vektorize) surumu: (B, T, 2) -> (B, N, 2).

    Her kisinin kendi sigma_a ve R degeri vardir; F tum kisilerde ortaktir, Q sigma_a^2 ile
    dogrusal olceklenir. Dongu T adim surer ve kisi sayisindan bagimsizdir.
    """
    a = max(float(alpha), 1e-3)
    z = np.asarray(olcumler, dtype=np.float64)
    B = z.shape[0]
    sig = np.asarray(sigma_a, dtype=np.float64).reshape(B)
    rr = np.asarray(r, dtype=np.float64).reshape(B)
    F = _singer_F(a, dt)
    Q = _singer_Q(a, 1.0, dt)[None] * (sig ** 2)[:, None, None]
    X = np.zeros((B, 3, 2), dtype=np.float64)
    X[:, 0] = z[:, 0]
    P = np.zeros((B, 3, 3), dtype=np.float64)
    P[:, 0, 0] = rr
    P[:, 1, 1] = float(hiz_belirsizligi)
    P[:, 2, 2] = sig ** 2
    I3 = np.eye(3)[None]
    FT = F.T
    for i in range(1, z.shape[1]):
        X = F @ X
        P = F @ P @ FT + Q
        K = P[:, :, 0] / (P[:, 0, 0] + rr)[:, None]  # (B, 3)
        X = X + K[:, :, None] * (z[:, i] - X[:, 0])[:, None, :]
        I_KH = I3.repeat(B, 0)
        I_KH[:, :, 0] -= K
        P = I_KH @ P @ I_KH.transpose(0, 2, 1) + K[:, :, None] * K[:, None, :] * rr[:, None, None]
    anahtar = (a, round(float(dt), 9), int(N))
    Fs = _SINGER_ILERI_ONBELLEK.get(anahtar)
    if Fs is None:
        Fs = np.stack([_singer_F(a, (j + 1) * dt) for j in range(N)], axis=0)
        _SINGER_ILERI_ONBELLEK[anahtar] = Fs
    return np.einsum("nk,bkm->bnm", Fs[:, 0, :], X).astype(np.float32)  # yalniz konum satiri


def _kemikleri_kilitle_toplu(out: np.ndarray, ref: np.ndarray, eps: float) -> None:
    """(B, F, 17, 2) uzerinde KEMIK_AGACI sirali kilitleme; ref (B, len(KEMIK_AGACI)), yerinde."""
    for i, (ebeveyn, cocuk) in enumerate(KEMIK_AGACI):
        r_b = ref[:, i]
        gecerli = r_b > eps
        if not gecerli.any():
            continue
        vektor = out[:, :, cocuk, :] - out[:, :, ebeveyn, :]
        uzun = np.sqrt((vektor * vektor).sum(axis=-1))  # (B, F)
        olcek = r_b[:, None] / np.maximum(uzun, eps)
        yeni = out[:, :, ebeveyn, :] + vektor * olcek[..., None]
        kucuk = uzun <= eps
        if kucuk.any():
            dik = np.zeros_like(yeni)
            dik[..., 1] = r_b[:, None]
            yeni = np.where(kucuk[..., None], out[:, :, ebeveyn, :] + dik, yeni)
        out[:, :, cocuk, :] = np.where(gecerli[:, None, None], yeni, out[:, :, cocuk, :])


def kemik_uzunlugu_projeksiyonu_toplu(
    poz: np.ndarray,
    gecmis_norm: np.ndarray,
    max_eklem_hiz: Optional[float] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """``kemik_uzunlugu_projeksiyonu``nun B kisilik toplu surumu.

    poz: (B, F, 17, 2) ongorulen lokal poz; gecmis_norm: (B, T, 17, 2) referans uzunluklarin
    alindigi normalize gecmis (``medyan_kemik_uzunluklari`` ile ayni tanim).
    """
    out = np.asarray(poz, dtype=np.float32).copy()
    g = np.asarray(gecmis_norm, dtype=np.float32)
    d = np.linalg.norm(g[:, :, _KEMIK_B, :] - g[:, :, _KEMIK_A, :], axis=-1)  # (B, T, kemik)
    med = np.maximum(np.median(d, axis=1), eps).astype(np.float32)  # (B, kemik)
    kalca_ref = med[:, 0]
    agac_ref = med[:, 2:]  # COCO_KEMIKLER = (kalca, omuz, *KEMIK_AGACI)

    kalca_var = kalca_ref > eps
    if kalca_var.any():
        orta = 0.5 * (out[:, :, 11, :] + out[:, :, 12, :])
        yon = out[:, :, 12, :] - out[:, :, 11, :]
        uzun = np.sqrt((yon * yon).sum(axis=-1))
        birim = yon / np.maximum(uzun, eps)[..., None]
        birim[uzun <= eps] = (1.0, 0.0)
        yari = (0.5 * kalca_ref)[:, None, None]
        m = kalca_var[:, None, None]
        out[:, :, 11, :] = np.where(m, orta - yari * birim, out[:, :, 11, :])
        out[:, :, 12, :] = np.where(m, orta + yari * birim, out[:, :, 12, :])

    _kemikleri_kilitle_toplu(out, agac_ref, eps)

    Fk = out.shape[1]
    if max_eklem_hiz is not None and max_eklem_hiz > 0 and Fk > 1:
        mh = float(max_eklem_hiz)
        ham = np.diff(out, axis=1)
        asan = (np.sqrt((ham * ham).sum(axis=-1)) > mh).any(axis=(1, 2))
        if asan.any():
            idx = np.nonzero(asan)[0]
            alt = out[idx]
            for t in range(1, Fk):
                delta = alt[:, t] - alt[:, t - 1]
                norm = np.sqrt((delta * delta).sum(axis=-1))
                katsayi = np.minimum(1.0, mh / np.maximum(norm, eps))
                alt[:, t] = alt[:, t - 1] + delta * katsayi[..., None]
            _kemikleri_kilitle_toplu(alt, agac_ref[idx], eps)
            out[idx] = alt
    return out


class PozOngorucu:
    """AzizVision Hibrit 2B Poz Ongorucusu (2B DCT-MLP + Singer Kalman + Kemik Korumasi)."""

    def __init__(
        self,
        onnx_yolu: Optional[str | Path] = None,
        tidl_dizin: Optional[str | Path] = None,
        kalibrasyon_yolu: Optional[str | Path] = None,
        cpu_only: bool = False,
        T: int = 20,
        N: int = 40,
        K: int = 24,
        fps: float = 20.0,
        tidl_core_number: int = 1,
    ) -> None:
        self.T = T
        self.N = N
        self.K = K
        self.fps = fps
        self.tidl_core_number = max(1, int(tidl_core_number))
        self.C = _dct_matrisi(M=T + N, K=K)          # (K, M)
        self.C_gelecek = self.C[:, T:]               # (K, N)
        self.aktif_saglayici = "none"
        self.sess = None
        self.girdi_adi = "dct_girdi"

        self.kalibrasyon: Dict[str, object] = {
            "q90_govde_olcek": {"0.5": 0.25, "1.0": 0.45, "2.0": 0.75},
            "singer_alpha_s_inv": 2.0,
        }
        if kalibrasyon_yolu and Path(kalibrasyon_yolu).is_file():
            self.kalibrasyon = json.loads(Path(kalibrasyon_yolu).read_text(encoding="utf-8"))

        if onnx_yolu and Path(onnx_yolu).is_file():
            self._oturum_ac(Path(onnx_yolu), Path(tidl_dizin) if tidl_dizin else None, cpu_only)

    def _oturum_ac(self, onnx_yolu: Path, tidl_dizin: Optional[Path], cpu_only: bool) -> None:
        import onnxruntime as ort

        mevcut = set(ort.get_available_providers())
        providers: List[str] = []
        provider_options: List[Dict[str, str]] = []
        tidl_index = None
        if (
            not cpu_only
            and "TIDLExecutionProvider" in mevcut
            and tidl_dizin
            and tidl_dizin.is_dir()
            and (tidl_dizin / "allowedNode.txt").is_file()
        ):
            providers.append("TIDLExecutionProvider")
            tidl_index = 0
            secenek = {
                "tidl_tools_path": "",
                "artifacts_folder": str(tidl_dizin),
            }
            if self.tidl_core_number > 1:
                secenek["core_number"] = str(self.tidl_core_number)
            provider_options.append(
                secenek
            )
        providers.append("CPUExecutionProvider")
        provider_options.append({})
        self.sess = oturum_ac(ort, str(onnx_yolu), providers, provider_options, tidl_index, log)
        self.aktif_saglayici = self.sess.get_providers()[0]
        self.girdi_adi = self.sess.get_inputs()[0].name
        log.info("PozOngorucu aktif saglayici: %s (%s)", self.aktif_saglayici, onnx_yolu.name)

    def _ml_lokal_ongor(self, p_gecmis: np.ndarray) -> np.ndarray:
        """(T, 17, 2) normalize gecmis pozdan (N, 17, 2) gelecek lokal poz uretir."""
        son = np.repeat(p_gecmis[-1:], self.N, axis=0)
        if self.sess is None:
            return son
        girdi_pad = np.concatenate([p_gecmis, son], axis=0).reshape(self.T + self.N, 34)
        x_dct = (self.C @ girdi_pad).T[None, :, None, :].astype(np.float32)  # (1, 34, 1, K)
        y_hat = self.sess.run(None, {self.girdi_adi: x_dct})[0]
        pred_dct = (x_dct + y_hat)[0, :, 0, :]  # (34, K)
        return (pred_dct @ self.C_gelecek).T.reshape(self.N, 17, 2).astype(np.float32)

    def ongor(
        self,
        gecmis_ham_poz: np.ndarray,
        mod: str = "hibrit",
        fps: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """(T, 17, 2) ham 2B poz gecmisinden (N, 17, 2) gelecek 2B poz ve q90 belirsizlik dondurur.

        Modlar (4'lu ablasyon):
            - "zero_vel": son kareyi sabit tutar.
            - "kalman": yalniz Singer Kalman kok otelemesi (lokal poz sabit).
            - "ml_only": yalniz 2B DCT-MLP lokal poz (kok sabit, kemik projeksiyonu yok).
            - "hibrit": Singer Kalman kok + 2B DCT-MLP lokal poz + kemik projeksiyonu.
        """
        k = np.asarray(gecmis_ham_poz, dtype=np.float32)
        if k.shape != (self.T, 17, 2):
            raise ValueError(f"Beklenen sekil ({self.T}, 17, 2), gelen: {k.shape}")

        dt_kare = 1.0 / float(fps or self.fps)
        kok = 0.5 * (k[:, 11, :] + k[:, 12, :])
        omuz = 0.5 * (k[:, 5, :] + k[:, 6, :])
        olcek = float(max(np.median(np.linalg.norm(omuz - kok, axis=-1)), 1e-6))
        p_norm = (k - kok[:, None, :]) / olcek

        if mod == "zero_vel":
            gelecek = np.repeat(k[-1:], self.N, axis=0)
            return gelecek, self._belirsizlik_piksel(olcek)

        # Singer Kalman kok tahmini
        alpha = float(self.kalibrasyon.get("singer_alpha_s_inv", 2.0))
        if bool(self.kalibrasyon.get("singer_r_uyarlanir", True)):
            r_kok = olcum_gurultusu_tahmini(
                kok,
                carpan=float(self.kalibrasyon.get("singer_r_carpan", 2.0)),
                taban=float(self.kalibrasyon.get("singer_r_taban_px2", 0.25)),
            )
        else:
            r_kok = max((olcek * 0.04) ** 2, 1.0)
        kok_gel = singer_kok_ongor(
            kok, dt_kare, self.N, alpha=alpha,
            sigma_a=max(olcek * float(self.kalibrasyon.get("singer_sigma_olcek", 0.4)), 2.0), r=r_kok,
        )

        if mod == "kalman":
            lokal_gel = np.repeat(p_norm[-1:], self.N, axis=0)
            gelecek = kok_gel[:, None, :] + lokal_gel * olcek
            return gelecek.astype(np.float32), self._belirsizlik_piksel(olcek)

        lokal_ml = self._ml_lokal_ongor(p_norm)
        if mod == "ml_only":
            kok_sabit = np.repeat(kok[-1:], self.N, axis=0)
            gelecek = kok_sabit[:, None, :] + lokal_ml * olcek
            return gelecek.astype(np.float32), self._belirsizlik_piksel(olcek)

        # Varsayilan: "hibrit" (Singer Kalman kok + 2B DCT-MLP + Kemik Projeksiyonu)
        ref_kemikler = medyan_kemik_uzunluklari(p_norm)
        lokal_proj = kemik_uzunlugu_projeksiyonu(lokal_ml, ref_kemikler, max_eklem_hiz=0.65)
        gelecek = kok_gel[:, None, :] + lokal_proj * olcek
        return gelecek.astype(np.float32), self._belirsizlik_piksel(olcek)

    def ongor_toplu(
        self,
        gecmisler: Sequence[np.ndarray],
        fps: Optional[float] = None,
    ) -> List[Tuple[np.ndarray, Dict[str, float]]]:
        """Birden cok yaya icin "hibrit" ongoru; ``ongor(.., mod="hibrit")`` ile ayni sonuc.

        Kalman, medyanlar ve kemik projeksiyonu kisi ekseninde vektorize edilir; yalniz DCT-MLP
        (TIDL derlemesi sabit batch=1) kisi basina cagrilir. Kalabalikta CPU suresi kisi
        sayisiyla neredeyse sabit kalir.
        """
        if len(gecmisler) == 0:
            return []
        if len(gecmisler) == 1:  # tek kiside vektorizasyonun sabit maliyeti kazanci asar
            return [self.ongor(gecmisler[0], mod="hibrit", fps=fps)]
        k = np.stack([np.asarray(g, dtype=np.float32) for g in gecmisler])
        if k.shape[1:] != (self.T, 17, 2):
            raise ValueError(f"Beklenen sekil (B, {self.T}, 17, 2), gelen: {k.shape}")
        dt_kare = 1.0 / float(fps or self.fps)
        kok = 0.5 * (k[:, :, 11, :] + k[:, :, 12, :])  # (B, T, 2)
        omuz = 0.5 * (k[:, :, 5, :] + k[:, :, 6, :])
        olcek = np.maximum(np.median(np.linalg.norm(omuz - kok, axis=-1), axis=1), 1e-6)  # (B,)
        p_norm = (k - kok[:, :, None, :]) / olcek[:, None, None, None]

        alpha = float(self.kalibrasyon.get("singer_alpha_s_inv", 2.0))
        if bool(self.kalibrasyon.get("singer_r_uyarlanir", True)):
            carpan = float(self.kalibrasyon.get("singer_r_carpan", 2.0))
            taban = float(self.kalibrasyon.get("singer_r_taban_px2", 0.25))
            z = kok.astype(np.float64)
            if z.shape[1] < 4:
                r_kok = np.full(len(k), taban * carpan)
            else:
                d2 = np.diff(z, n=2, axis=1)
                s = 1.4826 * np.median(np.abs(d2 - np.median(d2, axis=1, keepdims=True)), axis=1)  # (B, 2)
                r_kok = carpan * np.maximum(np.mean(s ** 2, axis=1) / 6.0, taban)
        else:
            r_kok = np.maximum((olcek * 0.04) ** 2, 1.0)
        sigma = np.maximum(olcek * float(self.kalibrasyon.get("singer_sigma_olcek", 0.4)), 2.0)
        kok_gel = singer_kok_ongor_toplu(kok, dt_kare, self.N, alpha, sigma, r_kok)  # (B, N, 2)

        lokal_ml = np.stack([self._ml_lokal_ongor(p) for p in p_norm])  # (B, N, 17, 2)
        lokal_proj = kemik_uzunlugu_projeksiyonu_toplu(lokal_ml, p_norm, max_eklem_hiz=0.65)
        gelecek = kok_gel[:, :, None, :] + lokal_proj * olcek[:, None, None, None].astype(np.float32)
        return [(gelecek[b].astype(np.float32), self._belirsizlik_piksel(float(olcek[b]))) for b in range(len(k))]

    def _belirsizlik_piksel(self, olcek: float) -> Dict[str, float]:
        q90 = self.kalibrasyon.get("q90_govde_olcek", {"0.5": 0.25, "1.0": 0.45, "2.0": 0.75})
        return {str(h): float(v) * olcek for h, v in q90.items()}

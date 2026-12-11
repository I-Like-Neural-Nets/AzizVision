"""AzizVision veri isleme: normalizasyon, kesilmis DCT pencereleme, veri artirma ve CMU CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from cmu_okuyucu import (
    COCO_EKLEM_ADLARI,
    bvh_coco17_donustur,
    bvh_oku,
    fps_yeniden_ornekle,
    sanal_kamera_projeksiyon,
)


# Yatay cevirme (horizontal flip) sirasinda takas edilecek sol <-> sag COCO eklem ciftleri
COCO_SOL_SAG_CIFTLER: Tuple[Tuple[int, int], ...] = (
    (1, 2),    # left_eye <-> right_eye
    (3, 4),    # left_ear <-> right_ear
    (5, 6),    # left_shoulder <-> right_shoulder
    (7, 8),    # left_elbow <-> right_elbow
    (9, 10),   # left_wrist <-> right_wrist
    (11, 12),  # left_hip <-> right_hip
    (13, 14),  # left_knee <-> right_knee
    (15, 16),  # left_ankle <-> right_ankle
)

# Anatomik kemik baglantilari (ebeveyn -> cocuk)
COCO_KEMIKLER: Tuple[Tuple[int, int], ...] = (
    (11, 12),
    (5, 6),
    (11, 5),
    (12, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


def kok_ve_olcek_hesapla(
    eklemler: np.ndarray, eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray, float]:
    """2B COCO-17 poz dizisini kalca kokune ve medyan govde boyuna gore normalize eder.

    Args:
        eklemler: (F, 17, 2) ham 2B piksel koordinatlari.
        eps: Sifira bolmeyi onlemek icin alt sinir.

    Returns:
        p_norm: (F, 17, 2) float32 kok-bagil ve govde-olcekli lokal pozlar.
        kok: (F, 2) float32 kalca orta noktasi r_t.
        olcek: float medyan govde boyu s_t (||omuz_orta - kalca_orta||).
    """
    k = np.asarray(eklemler, dtype=np.float32)
    if k.ndim != 3 or k.shape[1:] != (17, 2):
        raise ValueError(f"Beklenen sekil (F, 17, 2), gelen: {k.shape}")

    kok = 0.5 * (k[:, 11, :] + k[:, 12, :])
    omuz = 0.5 * (k[:, 5, :] + k[:, 6, :])
    govde_uzunluklari = np.linalg.norm(omuz - kok, axis=-1)
    olcek = float(max(np.median(govde_uzunluklari), eps))

    p_norm = (k - kok[:, None, :]) / olcek
    return p_norm.astype(np.float32), kok.astype(np.float32), olcek


def dct_matrisi(M: int = 60, K: int = 24) -> np.ndarray:
    """Ortonormal Tip-II kesilmis DCT donusum matrisi: (K, M) float32."""
    if not (1 <= K <= M):
        raise ValueError(f"1 <= K <= M olmali, gelen K={K}, M={M}")
    n = np.arange(M, dtype=np.float64)[None, :]
    k = np.arange(K, dtype=np.float64)[:, None]
    C = np.cos(np.pi * (2.0 * n + 1.0) * k / (2.0 * M))
    C[0, :] *= np.sqrt(1.0 / M)
    if K > 1:
        C[1:, :] *= np.sqrt(2.0 / M)
    return C.astype(np.float32)


def dct_pencere_olustur(
    p_dizi: np.ndarray, T: int = 20, N: int = 40, K: int = 24
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Normalize poz penceresinden TIDL 4B NCHW (34, 1, K) DCT tensörleri uretir.

    Girdi (T, 17, 2) ise yalnizca x_dct dondurulur (cikarim modu).
    Girdi (T + N, 17, 2) ise (x_dct, y_artik_dct) dondurulur (egitim modu).

    Args:
        p_dizi: (T, 17, 2) veya (T + N, 17, 2) normalize poz dizisi.
        T: Gozlem penceresi uzunlugu (varsayilan 20 kare = 1.0 s @ 20 FPS).
        N: Gelecek tahmin ufku (varsayilan 40 kare = 2.0 s @ 20 FPS).
        K: Tutulan dusuk frekansli DCT katsayi sayisi (varsayilan 24).

    Returns:
        x_dct: (34, 1, K) float32 son kareyle doldurulmus girdi DCT tensoru.
        y_artik_dct: (34, 1, K) float32 artik hedef DCT tensoru (yalniz T+N girilirse).
    """
    p = np.asarray(p_dizi, dtype=np.float32)
    M = T + N
    if p.ndim != 3 or p.shape[1:] != (17, 2) or p.shape[0] not in (T, M):
        raise ValueError(f"Beklenen sekil ({T}, 17, 2) veya ({M}, 17, 2), gelen: {p.shape}")

    C = dct_matrisi(M=M, K=K)  # (K, M)

    # Son gozlem karesini N kez tekrarlayarak (M, 34) doldurulmus dizi olustur
    gecmis = p[:T]
    son_kare = np.repeat(gecmis[-1:], N, axis=0)
    girdi_pad = np.concatenate([gecmis, son_kare], axis=0).reshape(M, 34)

    x_dct = (C @ girdi_pad).T[:, None, :].astype(np.float32)  # (34, 1, K)

    if p.shape[0] == T:
        return x_dct, None

    tam_duz = p.reshape(M, 34)
    artik = tam_duz - girdi_pad
    y_artik_dct = (C @ artik).T[:, None, :].astype(np.float32)  # (34, 1, K)
    return x_dct, y_artik_dct


def idct_geri_don(dct_katsayilar: np.ndarray, M: int = 60) -> np.ndarray:
    """(34, 1, K) veya (B, 34, 1, K) DCT katsayilarindan (M, 17, 2) poz dizisine doner."""
    arr = np.asarray(dct_katsayilar, dtype=np.float32)
    tekil = arr.ndim == 3
    if tekil:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[1] != 34 or arr.shape[2] != 1:
        raise ValueError(f"Beklenen sekil (34, 1, K) veya (B, 34, 1, K), gelen: {arr.shape}")

    B, _, _, K = arr.shape
    C = dct_matrisi(M=M, K=K)  # (K, M)
    # arr[:, :, 0, :] -> (B, 34, K); (B, 34, K) @ (K, M) -> (B, 34, M) -> (B, M, 17, 2)
    zaman = np.einsum("bck,km->bmc", arr[:, :, 0, :], C)
    poz = zaman.reshape(B, M, 17, 2).astype(np.float32)
    return poz[0] if tekil else poz


def veri_artir(
    p_dizi: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    flip_olasilik: float = 0.5,
    hiz_araligi: Tuple[float, float] = (0.75, 1.30),
    gurultu_std: float = 0.015,
    kayip_orani: float = 0.05,
) -> np.ndarray:
    """Normalize poz dizisine egitim veri artirmasi uygular.

    Uygulanan islemler:
      1. Yatay cevirme (x -> -x ve sol <-> sag COCO eklem ciftlerinin takasi)
      2. Zamansal hiz olcekleme (hiz_araligi icinde dogrusal yeniden ornekleme)
      3. Sentetik Gaussian poz gurultusu
      4. Rastgele eklem kaybi (dusuk guvenli/kapali eklem dayanikliligi)
    """
    if rng is None:
        rng = np.random.default_rng()

    p = np.asarray(p_dizi, dtype=np.float32).copy()
    if p.ndim != 3 or p.shape[1:] != (17, 2):
        raise ValueError(f"Beklenen sekil (F, 17, 2), gelen: {p.shape}")

    F = p.shape[0]

    # 1. Yatay cevirme + sol/sag eklem takasi
    if flip_olasilik > 0.0 and rng.random() < flip_olasilik:
        p[..., 0] = -p[..., 0]
        for sol_i, sag_i in COCO_SOL_SAG_CIFTLER:
            gecici = p[:, sol_i, :].copy()
            p[:, sol_i, :] = p[:, sag_i, :]
            p[:, sag_i, :] = gecici

    # 2. Zamansal hiz olcekleme (cikti uzunlugu F korunur)
    hiz_min, hiz_max = hiz_araligi
    if F >= 2 and hiz_max > hiz_min > 0.0:
        hiz = float(rng.uniform(hiz_min, hiz_max))
        if abs(hiz - 1.0) > 1e-3:
            eski_t = np.arange(F, dtype=np.float64)
            yeni_t = np.clip(eski_t * hiz, 0.0, F - 1.0)
            duz = p.reshape(F, 34)
            yeni_duz = np.empty_like(duz)
            for c in range(34):
                yeni_duz[:, c] = np.interp(yeni_t, eski_t, duz[:, c])
            p = yeni_duz.reshape(F, 17, 2)

    # 3. Sentetik Gaussian poz gurultusu
    if gurultu_std > 0.0:
        p += rng.normal(0.0, gurultu_std, size=p.shape).astype(np.float32)

    # 4. Rastgele eklem kaybi (bir onceki kareyi tasi)
    if kayip_orani > 0.0:
        maske = rng.random((F, 17)) < kayip_orani
        for t in range(F):
            kayip_idx = np.where(maske[t])[0]
            if kayip_idx.size == 0:
                continue
            if t == 0:
                p[t, kayip_idx, :] = 0.0
            else:
                p[t, kayip_idx, :] = p[t - 1, kayip_idx, :]

    return p.astype(np.float32)


def bvh_pencereleri_cikar(
    bvh_yolu: Path,
    T: int = 20,
    N: int = 40,
    K: int = 24,
    adim: int = 20,
    hedef_fps: float = 20.0,
    azimutlar: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Tek bir BVH dosyasindan coklu sanal sokak kamerasi DCT pencereleri uretir."""
    eklem_adlari, poz_3d, kaynak_fps = bvh_oku(bvh_yolu)
    coco_3d = bvh_coco17_donustur(eklem_adlari, poz_3d)
    coco_3d = fps_yeniden_ornekle(coco_3d, kaynak_fps=kaynak_fps, hedef_fps=hedef_fps)

    M = T + N
    if coco_3d.shape[0] < M:
        return [], []

    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    for az in azimutlar:
        poz_2d = sanal_kamera_projeksiyon(coco_3d, azimut_derece=az, egim_derece=15.0)
        p_norm, _, _ = kok_ve_olcek_hesapla(poz_2d)
        for bas in range(0, p_norm.shape[0] - M + 1, adim):
            pencere = p_norm[bas : bas + M]
            x_dct, y_dct = dct_pencere_olustur(pencere, T=T, N=N, K=K)
            assert y_dct is not None
            x_list.append(x_dct)
            y_list.append(y_dct)

    return x_list, y_list


class _ParcaliYazici:
    """RAM kullanimini <150 MB altinda tutmak icin pencereleri parcali .npz yazar."""

    def __init__(self, cikti_dir: Path, onek: str, parca_boyutu: int = 10000):
        self.cikti_dir = cikti_dir
        self.onek = onek
        self.parca_boyutu = parca_boyutu
        self._x: List[np.ndarray] = []
        self._y: List[np.ndarray] = []
        self.parca_no = 0
        self.toplam = 0

    def ekle(self, xs: List[np.ndarray], ys: List[np.ndarray]) -> None:
        self._x.extend(xs)
        self._y.extend(ys)
        while len(self._x) >= self.parca_boyutu:
            self._bosalt(self.parca_boyutu)

    def _bosalt(self, adet: int) -> None:
        if adet <= 0:
            return
        self.cikti_dir.mkdir(parents=True, exist_ok=True)
        yol = self.cikti_dir / f"{self.onek}_parca_{self.parca_no:03d}.npz"
        np.savez_compressed(
            yol,
            X=np.stack(self._x[:adet], axis=0),
            Y=np.stack(self._y[:adet], axis=0),
        )
        del self._x[:adet]
        del self._y[:adet]
        self.parca_no += 1
        self.toplam += adet

    def bitir(self) -> int:
        if self._x:
            self._bosalt(len(self._x))
        return self.toplam


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CMU MoCap (.bvh) verilerini dusuk RAM ile parcali DCT-MLP egitim/dogrulama setine cevirir."
    )
    parser.add_argument("--cmu-dir", type=Path, required=True, help="cmu-mocap repo dizini")
    parser.add_argument("--cikti-dir", type=Path, required=True, help="Parcali .npz cikti dizini")
    parser.add_argument("--max-dosya", type=int, default=0, help="Test icin dosya limiti (0 = tumu)")
    parser.add_argument("--adim", type=int, default=20, help="Kayar pencere adimi (varsayilan 20 kare = 1 sn)")
    parser.add_argument("--parca-boyutu", type=int, default=10000, help="Her .npz parcasindaki max pencere (RAM siniri)")
    parser.add_argument("--val-orani", type=float, default=0.15, help="Subject bazli dogrulama orani")
    parser.add_argument("--tohum", type=int, default=42, help="Rastgele bolme tohumu")
    args = parser.parse_args()

    veri_koku = args.cmu_dir / "data" if (args.cmu_dir / "data").is_dir() else args.cmu_dir
    bvh_dosyalar = sorted(veri_koku.rglob("*.bvh"))
    if args.max_dosya > 0:
        bvh_dosyalar = bvh_dosyalar[: args.max_dosya]
    if not bvh_dosyalar:
        raise FileNotFoundError(f"BVH dosyasi bulunamadi: {veri_koku}")

    # Veri sizintisini onlemek icin subject (klasor) bazli bolme
    subject_map: Dict[str, List[Path]] = {}
    for yol in bvh_dosyalar:
        subject_map.setdefault(yol.parent.name, []).append(yol)

    subjectler = sorted(subject_map.keys())
    rng = np.random.default_rng(args.tohum)
    rng.shuffle(subjectler)
    n_val = max(1, int(round(len(subjectler) * args.val_orani))) if len(subjectler) > 1 else 0
    val_subjectler = set(subjectler[:n_val])

    train_yaz = _ParcaliYazici(args.cikti_dir, "train", parca_boyutu=args.parca_boyutu)
    val_yaz = _ParcaliYazici(args.cikti_dir, "val", parca_boyutu=args.parca_boyutu)
    toplam_dosya = len(bvh_dosyalar)
    islenen = 0
    hata_sayisi = 0

    for subj, dosyalar in subject_map.items():
        yazici = val_yaz if subj in val_subjectler else train_yaz
        for yol in dosyalar:
            islenen += 1
            try:
                xs, ys = bvh_pencereleri_cikar(yol, adim=args.adim)
                yazici.ekle(xs, ys)
            except Exception as exc:
                hata_sayisi += 1
                print(f"[UYARI] Atlandi ({yol.name}): {exc}", flush=True)
            if islenen % 50 == 0 or islenen == toplam_dosya:
                print(
                    f"[{islenen}/{toplam_dosya}] train={train_yaz.toplam + len(train_yaz._x)} "
                    f"val={val_yaz.toplam + len(val_yaz._x)} atlanan={hata_sayisi}",
                    flush=True,
                )

    n_train = train_yaz.bitir()
    n_val_out = val_yaz.bitir()
    print(
        f"Tamamlandi | train={n_train} pencere ({train_yaz.parca_no} parca), "
        f"val={n_val_out} pencere ({val_yaz.parca_no} parca), atlanan={hata_sayisi}, cikti={args.cikti_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()

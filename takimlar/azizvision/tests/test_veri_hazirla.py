"""AzizVision veri hazirlama ve CMU MoCap okuyucu birim testleri."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from cmu_okuyucu import bvh_coco17_donustur, bvh_oku, fps_yeniden_ornekle, sanal_kamera_projeksiyon
from veri_hazirla import (
    COCO_KEMIKLER,
    COCO_SOL_SAG_CIFTLER,
    dct_pencere_olustur,
    idct_geri_don,
    kok_ve_olcek_hesapla,
    veri_artir,
)


def _sentetik_iskelet(F: int = 60, olcek: float = 100.0, kayma: Tuple[float, float] = (320.0, 240.0)) -> np.ndarray:
    """Basit yuruyen 17-eklem COCO 2B iskelet dizisi uretir."""
    t = np.linspace(0.0, 3.0, F, dtype=np.float32)
    base = np.array(
        [
            [0.0, -1.35],   # 0 nose
            [-0.08, -1.42], # 1 left_eye
            [0.08, -1.42],  # 2 right_eye
            [-0.15, -1.38], # 3 left_ear
            [0.15, -1.38],  # 4 right_ear
            [-0.35, -1.00], # 5 left_shoulder
            [0.35, -1.00],  # 6 right_shoulder
            [-0.45, -0.50], # 7 left_elbow
            [0.45, -0.50],  # 8 right_elbow
            [-0.50, 0.00],  # 9 left_wrist
            [0.50, 0.00],   # 10 right_wrist
            [-0.25, 0.00],  # 11 left_hip
            [0.25, 0.00],   # 12 right_hip
            [-0.25, 0.70],  # 13 left_knee
            [0.25, 0.70],   # 14 right_knee
            [-0.25, 1.40],  # 15 left_ankle
            [0.25, 1.40],   # 16 right_ankle
        ],
        dtype=np.float32,
    )
    dizi = np.repeat(base[None, :, :], F, axis=0)
    # Yurume salinimi ekle
    dizi[:, 15, 0] += 0.25 * np.sin(2.0 * np.pi * t)
    dizi[:, 16, 0] -= 0.25 * np.sin(2.0 * np.pi * t)
    dizi[:, 9, 0] -= 0.20 * np.sin(2.0 * np.pi * t)
    dizi[:, 10, 0] += 0.20 * np.sin(2.0 * np.pi * t)

    # Kuresel hareket + olcek + kayma
    dizi = dizi * olcek
    dizi[..., 0] += kayma[0] + 40.0 * t[:, None]
    dizi[..., 1] += kayma[1]
    return dizi


def test_kok_ve_olcek_hesapla_normalizasyon_ve_olcek_bagimsizligi():
    k1 = _sentetik_iskelet(F=60, olcek=80.0, kayma=(100.0, 200.0))
    k2 = _sentetik_iskelet(F=60, olcek=240.0, kayma=(500.0, 350.0))

    p1, kok1, s1 = kok_ve_olcek_hesapla(k1)
    p2, _, s2 = kok_ve_olcek_hesapla(k2)

    assert p1.shape == (60, 17, 2)
    assert p1.dtype == np.float32
    assert kok1.shape == (60, 2)
    assert np.isclose(s1, 80.0, rtol=1e-4)
    assert np.isclose(s2, 240.0, rtol=1e-4)

    # Kalca merkezi her karede (0, 0) olmali
    kalca_orta = 0.5 * (p1[:, 11, :] + p1[:, 12, :])
    assert np.allclose(kalca_orta, 0.0, atol=1e-5)

    # Farkli kamera uzakligi ve konumu ayni normalize pozu vermeli
    assert np.allclose(p1, p2, atol=1e-4)


def test_kok_ve_olcek_sifir_govde_guvenligi():
    sifir = np.zeros((10, 17, 2), dtype=np.float32)
    p_norm, _, olcek = kok_ve_olcek_hesapla(sifir, eps=1e-5)
    assert olcek == pytest.approx(1e-5)
    assert np.all(np.isfinite(p_norm))


def test_dct_pencere_ve_idct_tam_geri_donus():
    p_norm, _, _ = kok_ve_olcek_hesapla(_sentetik_iskelet(F=60))

    # TIDL sekil kontrolu (K=24)
    x_dct, y_artik_dct = dct_pencere_olustur(p_norm, T=20, N=40, K=24)
    assert x_dct.shape == (34, 1, 24)
    assert y_artik_dct is not None and y_artik_dct.shape == (34, 1, 24)
    assert x_dct.dtype == np.float32

    # K=M=60 iken x_dct + y_artik_dct tam geri donus vermeli
    x_tam, y_tam = dct_pencere_olustur(p_norm, T=20, N=40, K=60)
    assert y_tam is not None
    geri = idct_geri_don(x_tam + y_tam, M=60)
    assert geri.shape == (60, 17, 2)
    assert np.allclose(geri, p_norm, atol=1e-4)

    # Cikarim modu (yalniz T=20 kare)
    x_inf, y_inf = dct_pencere_olustur(p_norm[:20], T=20, N=40, K=24)
    assert x_inf.shape == (34, 1, 24)
    assert y_inf is None


def test_veri_artir_flip_sol_sag_takasi_ve_kemik_korunumu():
    p_norm, _, _ = kok_ve_olcek_hesapla(_sentetik_iskelet(F=60))
    rng = np.random.default_rng(123)

    # Sadece yatay cevirme (hiz/gurultu/kayip kapali)
    flipped = veri_artir(
        p_norm,
        rng=rng,
        flip_olasilik=1.0,
        hiz_araligi=(1.0, 1.0),
        gurultu_std=0.0,
        kayip_orani=0.0,
    )
    assert flipped.shape == p_norm.shape
    for sol_i, sag_i in COCO_SOL_SAG_CIFTLER:
        assert np.allclose(flipped[:, sol_i, 0], -p_norm[:, sag_i, 0], atol=1e-5)
        assert np.allclose(flipped[:, sol_i, 1], p_norm[:, sag_i, 1], atol=1e-5)

    # Kemik uzunluklari flip sonrasinda degismemeli
    u_sol_eski = np.linalg.norm(p_norm[:, 11] - p_norm[:, 13], axis=-1)
    u_sag_yeni = np.linalg.norm(flipped[:, 12] - flipped[:, 14], axis=-1)
    assert np.allclose(u_sol_eski, u_sag_yeni, atol=1e-4)


def test_veri_artir_tum_islemler_sonlu():
    p_norm, _, _ = kok_ve_olcek_hesapla(_sentetik_iskelet(F=60))
    out = veri_artir(p_norm, rng=np.random.default_rng(7))
    assert out.shape == (60, 17, 2)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


def test_cmu_bvh_gercek_ornek_varsa():
    ornek = Path("/tmp/cmu_sample/07_01.bvh")
    if not ornek.is_file():
        pytest.skip("Yerel CMU ornek BVH yok")
    adlar, poz_3d, fps = bvh_oku(ornek)
    coco_3d = bvh_coco17_donustur(adlar, poz_3d)
    coco_20 = fps_yeniden_ornekle(coco_3d, kaynak_fps=fps, hedef_fps=20.0)
    poz_2d = sanal_kamera_projeksiyon(coco_20, azimut_derece=45.0)
    p_norm, _, olcek = kok_ve_olcek_hesapla(poz_2d)

    assert coco_3d.shape[1:] == (17, 3)
    assert poz_2d.shape[1:] == (17, 2)
    assert olcek > 1.0
    assert np.all(np.isfinite(p_norm))

"""AzizVision uc-uca birim ve entegrasyon testleri."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

AZV_KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AZV_KOK / "src"))
sys.path.insert(0, str(AZV_KOK / "training"))

pytest.importorskip("torch", reason="egitim testleri torch gerektirir; kartta kurulu degil")

from anonimlestir import anonimlestir_kare
from guvenlik import GuvenlikMotoru, nokta_poligon_icinde
from model_simlpe import SiMLPe2D, parametre_sayisi
from ongoru import (
    PozOngorucu,
    SingerKalman1D,
    SingerKalman2D,
    kemik_uzunlugu_hatasi_yuzde,
    kemik_uzunlugu_projeksiyonu,
    medyan_kemik_uzunluklari,
)
from takipci import CokluTakipci


def _ornek_poz_dizi(F: int = 60) -> np.ndarray:
    dizi = np.zeros((F, 17, 2), dtype=np.float32)
    for t in range(F):
        cx = 200.0 + t * 2.0
        cy = 180.0
        dizi[t, 11] = [cx - 8, cy]
        dizi[t, 12] = [cx + 8, cy]
        dizi[t, 5] = [cx - 10, cy - 40]
        dizi[t, 6] = [cx + 10, cy - 40]
        dizi[t, 7] = [cx - 14, cy - 20]
        dizi[t, 9] = [cx - 16, cy]
        dizi[t, 8] = [cx + 14, cy - 20]
        dizi[t, 10] = [cx + 16, cy]
        dizi[t, 13] = [cx - 8, cy + 25]
        dizi[t, 15] = [cx - 8, cy + 50]
        dizi[t, 14] = [cx + 8, cy + 25]
        dizi[t, 16] = [cx + 8, cy + 50]
        dizi[t, 0] = [cx, cy - 55]
    return dizi


def test_simlpe_sekil_ve_parametre():
    import torch

    m = SiMLPe2D()
    n_p = parametre_sayisi(m)
    assert 80_000 <= n_p <= 200_000
    x = torch.zeros(1, 34, 1, 24)
    y = m(x)
    assert y.shape == (1, 34, 1, 24)


def test_singer_kalman_sonumleme():
    kf = SingerKalman1D(0.0, alpha=2.0)
    for i in range(1, 21):
        kf.tahmin_et(0.05)
        kf.guncelle(i * 2.0)
    pred_1s, sigma_1s = kf.ileri(1.0)
    # Sabit hiz = 40 px/s -> 1s sonra yaklasik 80 px civari
    assert 65.0 < pred_1s < 95.0
    assert sigma_1s > 0.0


def test_kemik_projeksiyonu_sifir_hata():
    gecmis = _ornek_poz_dizi(20)
    ref = medyan_kemik_uzunluklari(gecmis)
    rng = np.random.default_rng(0)
    bozuk = gecmis + rng.normal(0.0, 5.0, size=gecmis.shape).astype(np.float32)
    duzeltilmis = kemik_uzunlugu_projeksiyonu(bozuk, ref)
    agac_ref = {k: v for k, v in ref.items() if k != (5, 6)}
    hata = kemik_uzunlugu_hatasi_yuzde(duzeltilmis, agac_ref)
    assert hata < 1e-3


def test_takipci_ve_guvenlik_ttc():
    takipci = CokluTakipci(pencere=20)
    pozlar = _ornek_poz_dizi(20)
    guven = np.ones(17, dtype=np.float32)
    for k in range(20):
        takipci.guncelle(
            k / 20.0,
            k,
            [((180.0, 120.0, 240.0, 235.0), pozlar[k], guven)],
            [((450.0 - k * 4.0, 200.0, 530.0 - k * 4.0, 260.0), "car")],
        )
    assert takipci.yayalar[1].hazir_mi

    poly = [(0.0, 200.0), (640.0, 200.0), (640.0, 340.0), (0.0, 340.0)]
    assert nokta_poligon_icinde((250.0, 250.0), poly)


def test_takipci_gecmisi_20hz_yeniden_ornekler():
    takipci = CokluTakipci(pencere=20)
    pozlar = _ornek_poz_dizi(60)
    guven = np.ones(17, dtype=np.float32)
    # 30 FPS kaynakta her ikinci kareyi algıla (15 Hz detektör); model girdisi 20 Hz kalmalı.
    for k in range(0, 60, 2):
        cx = float(0.5 * (pozlar[k, 11, 0] + pozlar[k, 12, 0]))
        takipci.guncelle(
            k / 30.0,
            k,
            [((cx - 30.0, 100.0, cx + 30.0, 240.0), pozlar[k], guven)],
            None,
        )
    iz = takipci.yayalar[1]
    gecmis = iz.gecmis_dizi(fps=20.0)
    assert gecmis.shape == (20, 17, 2)
    # _ornek_poz_dizi saniyede 60 piksel ilerler; 20 Hz örnekler arası fark 3 px olmalı.
    assert np.allclose(np.diff(gecmis[:, 11, 0]), 3.0, atol=1e-4)
    assert not nokta_poligon_icinde((250.0, 100.0), poly)

    gm = GuvenlikMotoru(serit_poligonlari=[poly], fps=20.0)
    gel_poz = np.repeat(pozlar[-1:], 40, axis=0)
    uyarilar = gm.degerlendir(
        {1: (gel_poz, {"0.5": 10.0, "1.0": 15.0, "2.0": 20.0})},
        {1: takipci.araclar[1].gelecek_kutu},
    )
    assert len(uyarilar) == 1
    assert 0.0 < uyarilar[0].ttc_s <= 2.0


def test_anonimlestir_kare():
    img = np.full((720, 1280, 3), 120, dtype=np.uint8)
    img[100:150, 200:300] = 250
    out, n = anonimlestir_kare(img, ekstra_kutular=[(100, 50, 160, 80)])
    assert out.shape == (360, 640, 3)
    assert n >= 1


def test_onnx_ve_degerlendir_sonuc_semasi(tmp_path):
    onnx_yolu = AZV_KOK / "model" / "simlpe_2d.onnx"
    if not onnx_yolu.is_file():
        pytest.skip("simlpe_2d.onnx henuz egitilmedi")
    import onnx

    m = onnx.load(str(onnx_yolu))
    ops = {n.op_type for n in m.graph.node}
    assert ops <= {"Conv", "BatchNormalization", "Relu", "Add"}

    ong = PozOngorucu(onnx_yolu=onnx_yolu, cpu_only=True)
    gel, bel = ong.ongor(_ornek_poz_dizi(20), mod="hibrit")
    assert gel.shape == (40, 17, 2)
    assert np.all(np.isfinite(gel))
    assert "1.0" in bel

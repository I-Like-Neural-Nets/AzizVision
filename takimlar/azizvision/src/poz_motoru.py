"""Asama 1A: YOLOX-s-human-pose-ti-lite (ONNX / TIDL 11.0) yaya poz motoru.

Girdi: 640x640 uint8 letterbox goruntu.
Cikti: her kisi icin bbox (x1,y1,x2,y2), guven skoru ve 17x(kx, ky, kp_conf).
kp_conf < 0.30 olan eklemler maskelenir.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ort_utils import oturum_ac

log = logging.getLogger("azizvision.poz_motoru")


@dataclass
class PozTespiti:
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 (orijinal piksel)
    skor: float
    eklemler: np.ndarray                     # (17, 2) float32
    eklem_guven: np.ndarray                  # (17,) float32 (kp_conf < esik -> 0.0)


def letterbox_uint8(
    goruntu: np.ndarray, hedef: int = 640
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Goruntuyu en-boy oranini koruyarak (hedef, hedef, 3) uint8 yapar."""
    h, w = goruntu.shape[:2]
    olcek = min(hedef / max(h, 1), hedef / max(w, 1))
    nw, nh = int(round(w * olcek)), int(round(h * olcek))
    yeniden = cv2.resize(goruntu, (nw, nh), interpolation=cv2.INTER_LINEAR)
    tuval = np.full((hedef, hedef, 3), 114, dtype=np.uint8)
    pad_x = (hedef - nw) // 2
    pad_y = (hedef - nh) // 2
    tuval[pad_y : pad_y + nh, pad_x : pad_x + nw] = yeniden
    return tuval, olcek, (pad_x, pad_y)


class PozMotoru:
    """YOLOX-Pose ONNX/TIDL cikarim sarmalayicisi."""

    def __init__(
        self,
        onnx_yolu: Optional[str | Path] = None,
        tidl_dizin: Optional[str | Path] = None,
        girdi_boyut: int = 640,
        skor_esigi: float = 0.35,
        kp_guven_esigi: float = 0.30,
        nms_esigi: float = 0.45,
        cpu_only: bool = False,
        tidl_core_number: int = 1,
    ) -> None:
        self.girdi_boyut = girdi_boyut
        self.skor_esigi = skor_esigi
        self.kp_guven_esigi = kp_guven_esigi
        self.nms_esigi = nms_esigi
        self.tidl_core_number = max(1, int(tidl_core_number))
        self.sess = None
        self.aktif_saglayici = "none"
        self.girdi_adi = ""
        self.girdi_dtype = np.uint8

        if onnx_yolu and Path(onnx_yolu).is_file():
            self._oturum_ac(Path(onnx_yolu), Path(tidl_dizin) if tidl_dizin else None, cpu_only)

    def _oturum_ac(self, onnx_yolu: Path, tidl_dizin: Optional[Path], cpu_only: bool) -> None:
        import onnxruntime as ort

        mevcut = set(ort.get_available_providers())
        providers: List[str] = []
        provider_options: List[dict] = []
        tidl_index = None
        if not cpu_only and "TIDLExecutionProvider" in mevcut and tidl_dizin and tidl_dizin.is_dir():
            providers.append("TIDLExecutionProvider")
            tidl_index = 0
            secenek = {"tidl_tools_path": "", "artifacts_folder": str(tidl_dizin)}
            if self.tidl_core_number > 1:
                secenek["core_number"] = str(self.tidl_core_number)
            provider_options.append(secenek)
        providers.append("CPUExecutionProvider")
        provider_options.append({})
        self.sess = oturum_ac(ort, str(onnx_yolu), providers, provider_options, tidl_index, log)
        self.aktif_saglayici = self.sess.get_providers()[0]
        inp = self.sess.get_inputs()[0]
        self.girdi_adi = inp.name
        self.girdi_dtype = np.uint8 if "uint8" in inp.type else np.float32
        log.info("PozMotoru aktif saglayici: %s (%s)", self.aktif_saglayici, onnx_yolu.name)

    def tespit_et(self, bgr_goruntu: np.ndarray) -> List[PozTespiti]:
        if self.sess is None:
            return []
        tuval, olcek, (px, py) = letterbox_uint8(bgr_goruntu, self.girdi_boyut)
        # TI YOLOX BGR bekler (reverse_channels: true): RGB'ye cevirme.
        x = np.transpose(tuval, (2, 0, 1))[None, ...]
        if self.girdi_dtype == np.float32:
            x = x.astype(np.float32)
        else:
            x = x.astype(np.uint8)

        ciktilar = self.sess.run(None, {self.girdi_adi: x})
        ham = np.asarray(ciktilar[0], dtype=np.float32)
        if ham.ndim == 3:
            ham = ham[0]
        # Beklenen satir bicimi: [x1, y1, x2, y2, score, (opsiyonel class), 17*(kx, ky, conf)]
        if ham.ndim != 2 or ham.shape[1] < 56:
            return []

        kp_bas = ham.shape[1] - 51
        sonuclar: List[PozTespiti] = []
        for satir in ham:
            skor = float(satir[4])
            if skor < self.skor_esigi:
                continue
            x1 = float((satir[0] - px) / olcek)
            y1 = float((satir[1] - py) / olcek)
            x2 = float((satir[2] - px) / olcek)
            y2 = float((satir[3] - py) / olcek)
            kp = satir[kp_bas:].reshape(17, 3).copy()
            kp[:, 0] = (kp[:, 0] - px) / olcek
            kp[:, 1] = (kp[:, 1] - py) / olcek
            ham_guven = kp[:, 2]
            if ham_guven.min() < 0.0 or ham_guven.max() > 1.0:
                ham_guven = 1.0 / (1.0 + np.exp(-ham_guven))  # ham logit -> olasilik
            guven = np.where(ham_guven >= self.kp_guven_esigi, ham_guven, 0.0).astype(np.float32)
            sonuclar.append(
                PozTespiti(
                    bbox=(x1, y1, x2, y2),
                    skor=skor,
                    eklemler=kp[:, :2].astype(np.float32),
                    eklem_guven=guven,
                )
            )
        return _nms_uygula(sonuclar, self.nms_esigi)


def _nms_uygula(tespitler: List[PozTespiti], iou_esigi: float) -> List[PozTespiti]:
    """Ayni kisi icin tekrarlanan ortusuk kutulari acgozlu IoU NMS ile ayiklar."""
    if len(tespitler) <= 1 or iou_esigi <= 0.0:
        return tespitler
    sirali = sorted(tespitler, key=lambda t: t.skor, reverse=True)
    secilen: List[PozTespiti] = []
    for aday in sirali:
        ax1, ay1, ax2, ay2 = aday.bbox
        aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        cakisti = False
        for s in secilen:
            bx1, by1, bx2, by2 = s.bbox
            iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            ih = max(0.0, min(ay2, by2) - max(ay1, by1))
            kes = iw * ih
            if kes <= 0.0:
                continue
            ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            if kes / max(aa + ba - kes, 1e-6) >= iou_esigi:
                cakisti = True
                break
        if not cakisti:
            secilen.append(aday)
    return secilen

"""CMU MoCap (.bvh) okuyucu, ileri kinematik ve 2B sanal sokak kamerasi projeksiyonu."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


# COCO 17 eklem sirasi (YOLOX-s-human-pose-ti-lite ile birebir uyumlu)
COCO_EKLEM_ADLARI: Tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# una-dinosauria/cmu-mocap BVH eklem adlari -> COCO 17 eslemesi
CMU_TO_COCO: Dict[int, str] = {
    0: "Head",
    5: "LeftArm",
    6: "RightArm",
    7: "LeftForeArm",
    8: "RightForeArm",
    9: "LeftHand",
    10: "RightHand",
    11: "LeftUpLeg",
    12: "RightUpLeg",
    13: "LeftLeg",
    14: "RightLeg",
    15: "LeftFoot",
    16: "RightFoot",
}


def _rot_matrisi(eksen: str, aci_rad: np.ndarray) -> np.ndarray:
    """Vektorize 3x3 donus matrisi: (F,) -> (F, 3, 3)."""
    c = np.cos(aci_rad)
    s = np.sin(aci_rad)
    n = aci_rad.shape[0]
    R = np.zeros((n, 3, 3), dtype=np.float64)
    if eksen == "X":
        R[:, 0, 0] = 1.0
        R[:, 1, 1] = c
        R[:, 1, 2] = -s
        R[:, 2, 1] = s
        R[:, 2, 2] = c
    elif eksen == "Y":
        R[:, 0, 0] = c
        R[:, 0, 2] = s
        R[:, 1, 1] = 1.0
        R[:, 2, 0] = -s
        R[:, 2, 2] = c
    elif eksen == "Z":
        R[:, 0, 0] = c
        R[:, 0, 1] = -s
        R[:, 1, 0] = s
        R[:, 1, 1] = c
        R[:, 2, 2] = 1.0
    else:
        raise ValueError(f"Gecersiz donus ekseni: {eksen}")
    return R


def bvh_oku(yol: str | Path) -> Tuple[List[str], np.ndarray, float]:
    """Bir CMU MoCap .bvh dosyasini okur ve 3B eklem konumlarini dondurur.

    Returns:
        eklem_adlari: J uzunlugunda eklem adi listesi
        poz_3d: (F, J, 3) float32 dunya koordinatlari (Y yukari)
        fps: Kaynak kare hizi (Hz)
    """
    satirlar = Path(yol).read_text(encoding="utf-8", errors="replace").splitlines()

    eklem_adlari: List[str] = []
    ebeveynler: List[int] = []
    ofsetler: List[np.ndarray] = []
    kanallar: List[List[str]] = []

    yigin: List[int] = []
    end_site = False
    motion_idx = -1

    for i, ham in enumerate(satirlar):
        s = ham.strip()
        if not s:
            continue
        if s == "MOTION":
            motion_idx = i
            break
        parcalar = s.split()
        anahtar = parcalar[0]

        if anahtar in ("ROOT", "JOINT"):
            idx = len(eklem_adlari)
            eklem_adlari.append(parcalar[1])
            ebeveynler.append(yigin[-1] if yigin else -1)
            ofsetler.append(np.zeros(3, dtype=np.float64))
            kanallar.append([])
            yigin.append(idx)
            end_site = False
        elif anahtar == "End":
            end_site = True
            yigin.append(-1)
        elif anahtar == "OFFSET" and not end_site and yigin:
            ofsetler[yigin[-1]] = np.array(
                [float(parcalar[1]), float(parcalar[2]), float(parcalar[3])],
                dtype=np.float64,
            )
        elif anahtar == "CHANNELS" and not end_site and yigin:
            n_ch = int(parcalar[1])
            kanallar[yigin[-1]] = parcalar[2 : 2 + n_ch]
        elif anahtar == "}":
            if yigin:
                yigin.pop()
            end_site = False

    if motion_idx < 0:
        raise ValueError(f"MOTION bolumu bulunamadi: {yol}")

    frame_time = 1.0 / 120.0
    veri_baslangic = motion_idx + 1
    for i in range(motion_idx + 1, min(motion_idx + 10, len(satirlar))):
        s = satirlar[i].strip()
        if s.startswith("Frame Time:"):
            frame_time = float(s.split(":", 1)[1].strip())
            veri_baslangic = i + 1
            break

    kare_satirlari = [s.strip() for s in satirlar[veri_baslangic:] if s.strip()]
    if not kare_satirlari:
        raise ValueError(f"Kare verisi bos: {yol}")

    n_kare = len(kare_satirlari)
    ham = np.fromstring(" ".join(kare_satirlari), sep=" ", dtype=np.float32)
    veri = ham.reshape(n_kare, -1)

    F = veri.shape[0]
    J = len(eklem_adlari)
    poz_3d = np.zeros((F, J, 3), dtype=np.float64)
    rot_dunya = np.zeros((F, J, 3, 3), dtype=np.float64)

    ch_imlec = 0
    for j in range(J):
        ch_list = kanallar[j]
        n_ch = len(ch_list)
        yerel_pos = np.broadcast_to(ofsetler[j], (F, 3)).copy()
        R_yerel = np.broadcast_to(np.eye(3, dtype=np.float64), (F, 3, 3)).copy()

        for k, ch_adi in enumerate(ch_list):
            vals = veri[:, ch_imlec + k]
            if ch_adi == "Xposition":
                yerel_pos[:, 0] += vals
            elif ch_adi == "Yposition":
                yerel_pos[:, 1] += vals
            elif ch_adi == "Zposition":
                yerel_pos[:, 2] += vals
            elif ch_adi in ("Xrotation", "Yrotation", "Zrotation"):
                R_step = _rot_matrisi(ch_adi[0], np.deg2rad(vals))
                R_yerel = R_yerel @ R_step
        ch_imlec += n_ch

        p = ebeveynler[j]
        if p == -1:
            poz_3d[:, j, :] = yerel_pos
            rot_dunya[:, j, :, :] = R_yerel
        else:
            donmus_ofset = np.einsum("fij,fj->fi", rot_dunya[:, p], yerel_pos)
            poz_3d[:, j, :] = poz_3d[:, p, :] + donmus_ofset
            rot_dunya[:, j, :, :] = rot_dunya[:, p] @ R_yerel

    fps = 1.0 / frame_time if frame_time > 0 else 120.0
    return eklem_adlari, poz_3d.astype(np.float32), fps


def bvh_coco17_donustur(eklem_adlari: Sequence[str], poz_3d: np.ndarray) -> np.ndarray:
    """CMU BVH 3B eklemlerini (F, 17, 3) COCO 17 eklemine esler."""
    ad_to_idx = {ad: i for i, ad in enumerate(eklem_adlari)}
    F = poz_3d.shape[0]
    coco = np.zeros((F, 17, 3), dtype=np.float32)

    for coco_i, bvh_ad in CMU_TO_COCO.items():
        if bvh_ad not in ad_to_idx:
            raise KeyError(f"Beklenen BVH eklemi bulunamadi: {bvh_ad}")
        coco[:, coco_i, :] = poz_3d[:, ad_to_idx[bvh_ad], :]

    # Goz (1, 2) ve kulak (3, 4) eklemlerini omuz ekseniyle tutarli kucuk ofsetlerle doldur
    bas = coco[:, 0, :]
    omuz_vektor = coco[:, 5, :] - coco[:, 6, :]  # sag -> sol ekseni
    omuz_gen = np.linalg.norm(omuz_vektor, axis=-1, keepdims=True) + 1e-6
    sol_birim = omuz_vektor / omuz_gen
    kafa_olcek = 0.15 * omuz_gen

    coco[:, 1, :] = bas + 0.5 * kafa_olcek * sol_birim  # left_eye
    coco[:, 2, :] = bas - 0.5 * kafa_olcek * sol_birim  # right_eye
    coco[:, 3, :] = bas + 1.0 * kafa_olcek * sol_birim  # left_ear
    coco[:, 4, :] = bas - 1.0 * kafa_olcek * sol_birim  # right_ear
    return coco


def fps_yeniden_ornekle(
    poz: np.ndarray, kaynak_fps: float, hedef_fps: float = 20.0
) -> np.ndarray:
    """Poz dizisini dogrusal enterpolasyonla hedef_fps hizina yeniden ornekler."""
    F = poz.shape[0]
    if F < 2 or abs(kaynak_fps - hedef_fps) < 1e-3:
        return poz.astype(np.float32, copy=True)

    sure = (F - 1) / kaynak_fps
    yeni_F = max(2, int(round(sure * hedef_fps)) + 1)
    eski_t = np.linspace(0.0, sure, F)
    yeni_t = np.linspace(0.0, sure, yeni_F)

    duz = poz.reshape(F, -1)
    cikti = np.empty((yeni_F, duz.shape[1]), dtype=np.float32)
    for col in range(duz.shape[1]):
        cikti[:, col] = np.interp(yeni_t, eski_t, duz[:, col])
    return cikti.reshape((yeni_F,) + poz.shape[1:])


def sanal_kamera_projeksiyon(
    poz_3d: np.ndarray,
    azimut_derece: float = 0.0,
    egim_derece: float = 15.0,
    odak: float = 1000.0,
    goruntu_boyutu: Tuple[int, int] = (640, 480),
) -> np.ndarray:
    """3B (Y-yukari) COCO-17 dizisini sabit sokak kamerasi 2B piksel koordinatlarina (Y-asagi) cevirir."""
    merkez = poz_3d[:, [11, 12], :].mean(axis=(0, 1), keepdims=True)
    p = poz_3d - merkez

    # Y-ekseni etrafinda azimut, X-ekseni etrafinda yukari egim (direk kamerasi bakisi)
    az = math.radians(azimut_derece)
    eg = math.radians(egim_derece)
    Ry = np.array(
        [[math.cos(az), 0.0, math.sin(az)], [0.0, 1.0, 0.0], [-math.sin(az), 0.0, math.cos(az)]],
        dtype=np.float32,
    )
    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(eg), -math.sin(eg)], [0.0, math.sin(eg), math.cos(eg)]],
        dtype=np.float32,
    )
    R = Rx @ Ry
    p_cam = np.einsum("ij,fkj->fki", R, p)

    # Kisi kameradan guvenli mesafede olacak sekilde Z kaydir (CMU birimi ~inch/cm)
    govde = np.linalg.norm(
        0.5 * (p[:, 5] + p[:, 6]) - 0.5 * (p[:, 11] + p[:, 12]), axis=-1
    )
    med_govde = float(np.median(govde)) + 1e-6
    z_mesafe = 10.0 * med_govde
    z = np.maximum(p_cam[..., 2] + z_mesafe, 0.5 * med_govde)

    W, H = goruntu_boyutu
    u = odak * (p_cam[..., 0] / z) + W * 0.5
    v = -odak * (p_cam[..., 1] / z) + H * 0.5
    return np.stack([u, v], axis=-1).astype(np.float32)

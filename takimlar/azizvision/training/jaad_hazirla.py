"""JAAD XML etiketlerinden yalniz sayisal yaya yorungesi ve karsiya gecis (crossing) ozeti cikarir.

NOT (Sartname md. 8): JAAD ham video kareleri kisisel veri/yuz icerebilecegi icin
repo icerisine veya test-seti/ altina kesinlikle kopyalanmaz; bu betik yalnizca
egitim/kalibrasyon icin anonim sayisal yorunge CSV'leri uretir.
"""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Set, Tuple


CSV_BASLIK = (
    "video_id",
    "kisi_id",
    "kare",
    "t",
    "x_ayak",
    "y_ayak",
    "w",
    "h",
    "cross",
    "action",
    "look",
)


def xml_izleri_oku(
    xml_yolu: Path,
    fps: float = 30.0,
    min_kare: int = 30,
    tam_kapali_atla: bool = True,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """Tek bir JAAD video_XXXX.xml dosyasindan temiz yaya izlerini okur."""
    agac = ET.parse(xml_yolu)
    kok = agac.getroot()

    video_id = xml_yolu.stem
    W = 1920.0
    H = 1080.0
    boyut = kok.find(".//original_size")
    if boyut is not None:
        w_el = boyut.find("width")
        h_el = boyut.find("height")
        if w_el is not None and w_el.text:
            W = float(w_el.text)
        if h_el is not None and h_el.text:
            H = float(h_el.text)

    satirlar: List[Dict[str, object]] = []
    iz_sayisi = 0
    gecis_iz_sayisi = 0

    for track in kok.findall("track"):
        if track.attrib.get("label") != "pedestrian":
            continue

        iz_kayitlari: List[Dict[str, object]] = []
        gecis_var = False

        for box in track.findall("box"):
            if box.attrib.get("outside") == "1":
                continue

            ozellikler = {
                a.attrib.get("name", ""): (a.text or "").strip()
                for a in box.findall("attribute")
            }
            if tam_kapali_atla and ozellikler.get("occlusion") == "full":
                continue

            kisi_id = ozellikler.get("id") or ozellikler.get("old_id") or "bilinmeyen"
            kare = int(box.attrib["frame"])
            xtl = float(box.attrib["xtl"])
            ytl = float(box.attrib["ytl"])
            xbr = float(box.attrib["xbr"])
            ybr = float(box.attrib["ybr"])

            cross_val = 1 if ozellikler.get("cross") == "crossing" else 0
            if cross_val == 1:
                gecis_var = True

            iz_kayitlari.append(
                {
                    "video_id": video_id,
                    "kisi_id": f"{video_id}_{kisi_id}",
                    "kare": kare,
                    "t": round(kare / fps, 4),
                    "x_ayak": round(0.5 * (xtl + xbr) / W, 5),
                    "y_ayak": round(ybr / H, 5),
                    "w": round((xbr - xtl) / W, 5),
                    "h": round((ybr - ytl) / H, 5),
                    "cross": cross_val,
                    "action": ozellikler.get("action", ""),
                    "look": ozellikler.get("look", ""),
                }
            )

        if len(iz_kayitlari) < min_kare:
            continue

        iz_kayitlari.sort(key=lambda r: int(r["kare"]))
        satirlar.extend(iz_kayitlari)
        iz_sayisi += 1
        if gecis_var:
            gecis_iz_sayisi += 1

    return satirlar, {"iz": iz_sayisi, "gecis_iz": gecis_iz_sayisi}


def bolum_listesi_oku(jaad_dir: Path) -> Dict[str, Set[str]]:
    """JAAD resmi default split_ids (train/val/test) video listelerini okur."""
    bolumler: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    split_dir = jaad_dir / "split_ids" / "default"
    for ad in bolumler:
        yol = split_dir / f"{ad}.txt"
        if yol.is_file():
            bolumler[ad] = {
                s.strip() for s in yol.read_text(encoding="utf-8").splitlines() if s.strip()
            }
    return bolumler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="JAAD XML etiketlerinden anonim sayisal yaya yorungesi CSV'leri uretir."
    )
    parser.add_argument("--jaad-dir", type=Path, required=True, help="Klonlanmis JAAD repo dizini")
    parser.add_argument("--cikti-dir", type=Path, required=True, help="CSV ve ozet cikti dizini")
    parser.add_argument("--min-kare", type=int, default=30, help="En az kare sayisi (varsayilan 30 = 1 sn)")
    args = parser.parse_args()

    ann_dir = args.jaad_dir / "annotations"
    xml_dosyalar = sorted(ann_dir.glob("video_*.xml"))
    if not xml_dosyalar:
        raise FileNotFoundError(f"JAAD XML dosyalari bulunamadi: {ann_dir}")

    bolumler = bolum_listesi_oku(args.jaad_dir)
    args.cikti_dir.mkdir(parents=True, exist_ok=True)

    dosya_acik = {}
    yazicilar = {}
    ozet: Dict[str, Dict[str, int]] = {}
    for ad in ("train", "val", "test"):
        f = (args.cikti_dir / f"jaad_{ad}.csv").open("w", newline="", encoding="utf-8")
        w = csv.DictWriter(f, fieldnames=CSV_BASLIK)
        w.writeheader()
        dosya_acik[ad] = f
        yazicilar[ad] = w
        ozet[ad] = {"video": 0, "iz": 0, "gecis_iz": 0, "satir": 0}

    try:
        for xml_yolu in xml_dosyalar:
            vid = xml_yolu.stem
            hedef = "train"
            for ad in ("train", "val", "test"):
                if vid in bolumler[ad]:
                    hedef = ad
                    break
            satirlar, ist = xml_izleri_oku(xml_yolu, min_kare=args.min_kare)
            yazicilar[hedef].writerows(satirlar)
            ozet[hedef]["video"] += 1
            ozet[hedef]["iz"] += ist["iz"]
            ozet[hedef]["gecis_iz"] += ist["gecis_iz"]
            ozet[hedef]["satir"] += len(satirlar)
    finally:
        for f in dosya_acik.values():
            f.close()

    (args.cikti_dir / "jaad_ozet.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(ozet, ensure_ascii=False))


if __name__ == "__main__":
    main()

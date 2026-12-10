"""Yörünge öngörü değerlendirmesi: ADE/FDE hesaplar ve sonuc.json yazar.

Geçici girdi biçimi (test seti biçimi netleşince güncellenecek):
test-seti/izler.csv  ->  kisi_id,t,x,y   (t saniye; satırlar zaman sırasına göre)

Her iz için ilk `--gecmis` saniyede filtre beslenir, ardından her ufuk için
gerçek konumla karşılaştırılır. Temel çizgi: "son konumda kal".
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict

from ongoru import KisiOngoru

UFUKLAR = (1.0, 2.0, 3.0)


def izleri_oku(yol):
    izler = defaultdict(list)
    with open(yol, newline="") as f:
        for s in csv.DictReader(f):
            izler[s["kisi_id"]].append((float(s["t"]), float(s["x"]), float(s["y"])))
    return {k: sorted(v) for k, v in izler.items()}


def en_yakin(iz, t, tol=0.05):
    ad = min(iz, key=lambda p: abs(p[0] - t))
    return ad if abs(ad[0] - t) <= tol else None


def degerlendir(izler, gecmis=2.0, q=1.0, r=4.0):
    hata = {h: [] for h in UFUKLAR}
    taban = {h: [] for h in UFUKLAR}
    gecikme = []
    for iz in izler.values():
        t0 = iz[0][0]
        ongoru = KisiOngoru(q=q, r=r)
        for t, x, y in iz:
            if t - t0 > gecmis:
                break
            ongoru.guncelle(t, x, y)
        son = [p for p in iz if p[0] - t0 <= gecmis][-1]
        for h in UFUKLAR:
            gercek = en_yakin(iz, son[0] + h)
            if gercek is None:
                continue
            bas = time.perf_counter()
            (px, py), _ = ongoru.ongor(h)
            gecikme.append((time.perf_counter() - bas) * 1000)
            hata[h].append(math.hypot(px - gercek[1], py - gercek[2]))
            taban[h].append(math.hypot(son[1] - gercek[1], son[2] - gercek[2]))
    return hata, taban, gecikme


def ort(v):
    return sum(v) / len(v) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--gecmis", type=float, default=2.0)
    a = ap.parse_args()

    izler = izleri_oku(f"{a.test_seti}/izler.csv")
    hata, taban, gecikme = degerlendir(izler, a.gecmis)
    ek = {}
    for h in UFUKLAR:
        ek[f"ade_{h:g}s"] = ort(hata[h])
        ek[f"taban_ade_{h:g}s"] = ort(taban[h])
    fde = ort(hata[UFUKLAR[-1]])
    sonuc = {
        "metrik_adi": f"FDE@{UFUKLAR[-1]:g}s",
        "metrik_degeri": fde,
        "gecikme_ort_ms": ort(gecikme),
        "ornek_sayisi": len(izler),
        "ek_metrikler": ek,
    }
    with open(a.sonuc, "w") as f:
        json.dump(sonuc, f, indent=2)
    print(json.dumps(sonuc, indent=2))


if __name__ == "__main__":
    main()

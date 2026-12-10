"""Geliştirme için sentetik yörünge üretir (test-seti/izler.csv). Gerçek veri değildir."""
import csv
import math
import random
import sys

random.seed(0)
cikti = sys.argv[1] if len(sys.argv) > 1 else "test-seti/izler.csv"
FPS, SURE = 10, 8.0
with open(cikti, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kisi_id", "t", "x", "y"])
    for k in range(50):
        x, y = random.uniform(0, 100), random.uniform(0, 100)
        hiz, yon = random.uniform(0.5, 2.0), random.uniform(0, 2 * math.pi)
        dyon = random.uniform(-0.1, 0.1)  # yavaş dönüş
        for i in range(int(SURE * FPS) + 1):
            w.writerow([k, round(i / FPS, 3), round(x + random.gauss(0, 0.1), 3),
                        round(y + random.gauss(0, 0.1), 3)])
            x += hiz * math.cos(yon) / FPS
            y += hiz * math.sin(yon) / FPS
            yon += dyon / FPS

"""Kalman tabanlı konum öngörüsü (yalnızca standart kütüphane, CPU'da çalışır).

Her eksen (x, y) için bağımsız bir sabit ivmeli Kalman filtresi kullanılır.
Durum: [konum, hız, ivme]. Ölçüm: yalnızca konum (poz/tespit modelinden gelir).
Öngörü: x(t+dt) = x + v*dt + 0.5*a*dt^2
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))]


def _transpose(a):
    return [list(r) for r in zip(*a)]


def _add(a, b):
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


class Kalman1D:
    """Tek eksen için sabit ivmeli (CA) Kalman filtresi."""

    def __init__(self, konum, q=1.0, r=4.0, hiz_belirsizligi=100.0):
        self.x = [[konum], [0.0], [0.0]]
        self.P = [[r, 0, 0], [0, hiz_belirsizligi, 0], [0, 0, hiz_belirsizligi]]
        self.q = q  # süreç gürültüsü (ivme değişimi)
        self.r = r  # ölçüm gürültüsü varyansı

    @staticmethod
    def _F(dt):
        return [[1, dt, 0.5 * dt * dt], [0, 1, dt], [0, 0, 1]]

    def _Q(self, dt):
        # Ayrık beyaz gürültü jerk modeli
        q = self.q
        dt2, dt3, dt4, dt5 = dt ** 2, dt ** 3, dt ** 4, dt ** 5
        return [
            [q * dt5 / 20, q * dt4 / 8, q * dt3 / 6],
            [q * dt4 / 8, q * dt3 / 3, q * dt2 / 2],
            [q * dt3 / 6, q * dt2 / 2, q * dt],
        ]

    def tahmin_et(self, dt):
        F = self._F(dt)
        self.x = _matmul(F, self.x)
        self.P = _add(_matmul(_matmul(F, self.P), _transpose(F)), self._Q(dt))

    def guncelle(self, olcum):
        S = self.P[0][0] + self.r
        K = [self.P[i][0] / S for i in range(3)]
        y = olcum - self.x[0][0]
        self.x = [[self.x[i][0] + K[i] * y] for i in range(3)]
        # P = (I - K H) P
        self.P = [[self.P[i][j] - K[i] * self.P[0][j] for j in range(3)] for i in range(3)]

    def ileri(self, dt):
        """Filtreyi değiştirmeden dt saniye sonrasının (konum, belirsizlik) değerini verir."""
        p, v, a = self.x[0][0], self.x[1][0], self.x[2][0]
        F = self._F(dt)
        P = _add(_matmul(_matmul(F, self.P), _transpose(F)), self._Q(dt))
        return p + v * dt + 0.5 * a * dt * dt, math.sqrt(max(P[0][0], 0.0))

    @property
    def hiz(self):
        return self.x[1][0]


@dataclass
class KisiOngoru:
    """Bir kişi (takip kimliği) için 2B konum, hız ve gelecek konum tahmini.

    Konum birimi serbesttir (piksel ya da zemin düzleminde metre).
    """

    q: float = 1.0
    r: float = 4.0
    _fx: Kalman1D | None = field(default=None, init=False, repr=False)
    _fy: Kalman1D | None = field(default=None, init=False, repr=False)
    _t: float | None = field(default=None, init=False, repr=False)

    def guncelle(self, t: float, x: float, y: float):
        if self._fx is None:
            self._fx, self._fy = Kalman1D(x, self.q, self.r), Kalman1D(y, self.q, self.r)
        else:
            dt = t - self._t
            if dt <= 0:
                return
            for f in (self._fx, self._fy):
                f.tahmin_et(dt)
            self._fx.guncelle(x)
            self._fy.guncelle(y)
        self._t = t

    @property
    def hiz(self):
        return (self._fx.hiz, self._fy.hiz)

    def ongor(self, dt: float):
        """dt saniye sonraki (x, y) ve 1-sigma belirsizliği (sx, sy) döner."""
        (x, sx), (y, sy) = self._fx.ileri(dt), self._fy.ileri(dt)
        return (x, y), (sx, sy)

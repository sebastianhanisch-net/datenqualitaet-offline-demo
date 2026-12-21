"""Die Handrechnung (Gang 1 x 4, elf Übergänge) gegen eine unabhängige Bruchrechnung (fractions.Fraction, ohne den Datenkern)."""

import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import dqo_hand as H
import dqo_verfahren as V
import rw_logdaten as L

G = Fr(9, 10)


def loese(a, b):
    """Gauß-Elimination in Brüchen."""
    n = len(b)
    m = [list(z) + [w] for z, w in zip(a, b)]
    for i in range(n):
        p = next(j for j in range(i, n) if m[j][i] != 0)
        m[i], m[p] = m[p], m[i]
        m[i] = [x / m[i][i] for x in m[i]]
        for j in range(n):
            if j != i:
                f = m[j][i]
                m[j] = [x - f * y for x, y in zip(m[j], m[i])]
    return [m[i][n] for i in range(n)]


def test_log_ist_eine_moegliche_fahrt():
    f = H.FOLGE
    assert len(f) == 11 and f[0][0] == 0 and f[-1][2] == 3
    assert all(f[i][2] == f[i + 1][0] for i in range(len(f) - 1))
    assert all(a == (1 if s2 > s else 3) for s, a, s2 in f)


def test_zaehlung_und_wahre_werte():
    h = H.rechnung()
    n = h["n"]
    assert (n[0, 1], n[1, 3], n[1, 1], n[2, 1], n.sum()) == (5, 4, 1, 1, 11)
    v2, v1 = Fr(9), Fr(-1) + G * 9
    v0 = Fr(-1) + G * v1
    assert (v1, v0) == (Fr(71, 10), Fr(539, 100))
    assert h["vstar"] == pytest.approx([float(v0), float(v1), float(v2)], abs=1e-12)
    # Würfeln: Nord, Süd und West am Rand bleiben stehen; aus Feld 2 führt Ost ins Ziel (mittlere Belohnung -1 + 10/4)
    a = [[1 - G * Fr(3, 4), -G * Fr(1, 4), Fr(0)], [-G * Fr(1, 4), 1 - G * Fr(1, 2), -G * Fr(1, 4)], [Fr(0), -G * Fr(1, 4), 1 - G * Fr(1, 2)]]
    vz = loese(a, [Fr(-1), Fr(-1), Fr(-1) + Fr(10, 4)])
    assert vz[0] == Fr(-19180, 3457)
    assert h["vzufall"] == pytest.approx(float(vz[0]), abs=1e-9)
    assert h["spanne"] == pytest.approx(float(v0 - vz[0]), abs=1e-9)
    assert h["vmin"] == pytest.approx(-10.0, abs=1e-12)


def test_klonen_pendelt_und_gap_als_bruch():
    h = H.rechnung()
    assert h["klonen"] == [1, 3, 1]                            # Feld 1: West gewinnt 4 gegen 1
    assert h["wert_klonen"] == pytest.approx(-10.0, abs=1e-9)
    gap = (Fr(539, 100) + 10) / (Fr(539, 100) + Fr(19180, 3457))
    assert h["gap_klonen"] == pytest.approx(float(gap), abs=1e-12)
    assert round(h["gap_klonen"], 3) == 1.407


def test_pessimismus_und_batch_q_von_hand():
    h = H.rechnung()
    w5 = 1.0 / math.sqrt(5.0)
    q21 = Fr(9) - 1
    q11 = Fr(-1) - 1 + G * q21
    assert (q21, q11) == (Fr(8), Fr(26, 5))
    q01 = float(Fr(-1) + G * q11) - w5
    q13 = float(Fr(-3, 2)) + 0.9 * q01
    assert q01 == pytest.approx(92 / 25 - w5, abs=1e-12) and q13 == pytest.approx(453 / 250 - 9 / (10 * math.sqrt(5)), abs=1e-12)
    q = h["q_pess"]
    assert (q[(2, 1)], q[(1, 1)], q[(0, 1)], q[(1, 3)]) == pytest.approx((8.0, 5.2, q01, q13), abs=1e-12)
    assert h["pess"] == [1, 1, 1] and h["gap_pess"] == pytest.approx(0.0, abs=1e-12)
    assert (h["q_bq"][(1, 1)], h["q_bq"][(1, 3)]) == pytest.approx((7.1, 3.851), abs=1e-12)
    assert h["gap_bq"] == pytest.approx(0.0, abs=1e-12)


def test_alle_belohnungen_mal_zehn_braucht_c_mal_zehn():
    """Der Abzug steht in Belohnungseinheiten: mit allen Belohnungen mal 10 gibt c = 10 dieselbe Politik und Q mal 10, c = 1 nicht dieselben Q-Werte."""
    i1, i10 = H.instanz(1.0), H.instanz(10.0)
    m1, m10 = L.zaehlmodell(i1, H.logdaten(i1)), L.zaehlmodell(i10, H.logdaten(i10))
    prio = L.prioritaet(i1, H.PRIORITAETS_SEED)
    p1, _, q1 = L.plane(i1, m1, prio, 1, 1.0, "falle")
    p10, _, q10 = L.plane(i10, m10, prio, 1, 10.0, "falle")
    assert p1[:3].tolist() == p10[:3].tolist()
    assert q10[1, 1] == pytest.approx(52.0, abs=1e-9) and np.allclose(q10[:3], 10 * q1[:3], atol=1e-9)
    assert V.pessimismus(i10, m10, prio, 1.0)[:3].tolist() == [1, 1, 1]

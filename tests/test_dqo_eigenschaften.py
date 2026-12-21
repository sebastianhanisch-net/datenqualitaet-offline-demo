"""Eigenschaften, die aus den Definitionen folgen (nicht aus den Messungen), auf einzelnen Labyrinthen."""

import numpy as np
import pytest

import dqo_auswahl as A
import dqo_daten as Dn
import dqo_verfahren as V
import dqo_welt as W
import rw_logdaten as L
from rw_welt import Belohnung


def test_gap_des_wuerfelns_ist_eins_und_optimale_politik_null(lab100):
    assert lab100.gap(lab100.zufall) == pytest.approx(1.0, abs=1e-9)
    assert lab100.gap(lab100.pistar) == pytest.approx(0.0, abs=1e-9)
    assert Dn.fahrer_gap(lab100, "zufall", 701) == pytest.approx(1.0, abs=1e-9)
    assert Dn.fahrer_gap(lab100, "exp0", 701) == pytest.approx(0.0, abs=1e-9)


def test_gap_nie_negativ_und_nur_optimale_politik_hat_null(lab100):
    """gap >= 0; eine Politik mit gap 0 wählt entlang ihrer Wege nur optimale Aktionen."""
    seed = Dn.daten_seed(100)
    for lage in ("zufall", "schlecht0.25"):
        D = Dn.erzeuge(lab100, lage, 2000, seed)
        prio = L.prioritaet(lab100, seed)
        M = L.zaehlmodell(lab100, D)
        for pi in (V.klonen(lab100, D, prio), V.pessimismus(lab100, M, prio), V.batch_q_null(lab100, M, prio)):
            g = lab100.gap(pi)
            assert g >= -1e-9
            assert g <= V.schleifen_gap(lab100) + 1e-9
            if np.all(lab100.opt[np.arange(lab100.S), pi][lab100.nz]):
                assert g == pytest.approx(0.0, abs=1e-9)


def test_experte_ohne_rauschen_wird_auf_besuchten_feldern_nachgemacht(lab100):
    seed = Dn.daten_seed(100)
    D = Dn.erzeuge(lab100, "exp0", 2000, seed)
    M = L.zaehlmodell(lab100, D)
    besucht = M["n"].sum(axis=1) > 0
    pi = V.klonen(lab100, D, L.prioritaet(lab100, seed))
    assert np.all(lab100.opt[np.arange(lab100.S), pi][besucht & lab100.nz])


def test_abzug_null_mit_falle_ist_die_beschraenkung_und_batch_q_ohne_unbelegte(lab100, datensatz_mix):
    D, seed = datensatz_mix
    prio = L.prioritaet(lab100, seed)
    M = L.zaehlmodell(lab100, D)
    a = V.pessimismus(lab100, M, prio, 0.0)
    b = V.beschraenkung(lab100, M, prio, 1)
    assert np.array_equal(a, b)
    # Batch-Q mit Schleife und Beschränkung 1 bewerten nie belegte Paare gleich schlecht (-100): dieselbe Wertfunktion
    _, v1, _ = L.plane(lab100, M, prio, 1, 0.0, "falle")
    _, v2, _ = L.plane(lab100, M, prio, 1, 0.0, "schleife")
    assert np.allclose(v1, v2, atol=1e-6)


def test_planung_im_zaehlmodell_ist_batch_q(lab100, datensatz_mix):
    """Batch-Q direkt auf den rohen Übergängen (Mittel von r + gamma * max Q(s') je Paar, Startwert 0) konvergiert zu den Q-Werten der Planung im Zählmodell."""
    D, seed = datensatz_mix
    prio = L.prioritaet(lab100, seed)
    M = L.zaehlmodell(lab100, D)
    _, _, Q = L.plane(lab100, M, prio, 1, 0.0, "opt0")
    s, a, r, s2 = L.flach(D)
    paar = s * 4 + a
    n = np.bincount(paar, minlength=lab100.S * 4)
    ende = lab100.welt.endzustand
    Q2 = np.zeros((lab100.S, 4))
    for _ in range(4000):
        V_ = np.where(ende, 0.0, Q2.max(axis=1))
        ziel = r + lab100.gamma * V_[s2]
        neu = (np.bincount(paar, weights=ziel, minlength=lab100.S * 4) / np.maximum(n, 1)).reshape(lab100.S, 4)
        fertig = np.abs(neu - Q2).max() < 1e-10
        Q2 = neu
        if fertig:
            break
    belegt = (M["n"] > 0) & lab100.nz[:, None]
    assert np.abs(Q - Q2)[belegt].max() < 1e-6


def test_klonen_haengt_nicht_an_der_reihenfolge_der_episoden(lab100, datensatz_mix):
    D, seed = datensatz_mix
    prio = L.prioritaet(lab100, seed)
    E = D["s"].shape[0]
    um = L.teilmenge(D, np.arange(E)[::-1])
    assert np.array_equal(V.klonen(lab100, D, prio), V.klonen(lab100, um, prio))


def test_belohnung_mal_k_entspricht_abzug_durch_k(datensatz_mix):
    """gap(c, Belohnung mal k) = gap(c / k)."""
    D, seed = datensatz_mix
    i1 = W.instanz(100)
    ik = L.Inst(8, 100, 0.1, Belohnung().skaliert(10.0))
    D10 = Dn.erzeuge(ik, "mix0.5", 2000, seed)
    assert np.array_equal(D["s"], D10["s"]) and np.array_equal(D["a"], D10["a"])
    p1 = V.pessimismus(i1, L.zaehlmodell(i1, D), L.prioritaet(i1, seed), 0.3)
    p10 = V.pessimismus(ik, L.zaehlmodell(ik, D10), L.prioritaet(ik, seed), 3.0)
    assert i1.gap(p1) == pytest.approx(ik.gap(p10), abs=1e-6)


def test_belohnung_b_aendert_batch_q_und_beschraenkung_nicht():
    a, b = W.instanz(101), W.instanz_b(101)
    seed = Dn.daten_seed(101)
    Da, Db = Dn.erzeuge(a, "mix0.5", 2000, seed), Dn.erzeuge(b, "mix0.5", 2000, seed)
    assert np.array_equal(Da["s"], Db["s"]) and np.array_equal(Da["a"], Db["a"])
    pa = V.beschraenkung(a, L.zaehlmodell(a, Da), L.prioritaet(a, seed))
    pb = V.beschraenkung(b, L.zaehlmodell(b, Db), L.prioritaet(b, seed))
    assert a.gap(pa) == pytest.approx(b.gap(pb), abs=1e-6)


def test_bestes_der_siebzehn_und_rueckstand_nicht_negativ(lab100, datensatz_mix):
    D, seed = datensatz_mix
    g = A.alle_gaps(lab100, D, L.prioritaet(lab100, seed), seed)
    assert len(g) == 17 and np.all(g >= -1e-9) and np.all(g - g.min() >= 0)


def test_haelften_teilen_jede_episode_genau_einmal_und_tausch_aendert_nichts(lab100, datensatz_mix):
    D, seed = datensatz_mix
    (a, b), (c, d) = A.haelften(D)
    assert a["s"].shape[0] + b["s"].shape[0] == D["s"].shape[0]
    assert np.array_equal(a["s"], D["s"][0::2]) and np.array_equal(b["s"], D["s"][1::2])
    assert np.array_equal(c["s"], b["s"]) and np.array_equal(d["s"], a["s"])
    assert a["N"] + b["N"] == D["N"]


def test_zufaellige_feste_politik_erreicht_das_ziel_meist_nicht(lab100):
    ps = [V.p_ziel(lab100, V.zufaellige_politik(lab100, j)) for j in range(20)]
    assert all(-1e-9 <= p <= 1 + 1e-9 for p in ps) and sum(p < 0.5 for p in ps) > 10 and np.mean(ps) < 0.5
    assert V.p_ziel(lab100, lab100.pistar) == pytest.approx(1.0, abs=1e-6)


def test_schleifengrenze_ist_der_gap_einer_politik_die_nie_ankommt(lab100):
    nord = np.full(lab100.S, 0)                               # immer Nord: kommt je nach Labyrinth nie an, sonst kleiner
    assert lab100.gap(nord) <= V.schleifen_gap(lab100) + 1e-9
    assert V.schleifen_gap(lab100) == pytest.approx((lab100.vstar + 100.0) / lab100.spanne, abs=1e-9)

"""Verfahrenswahl: die Liste, die Gleichstandsregel und die Kreuzprüfung gegen eine zweite, eigene Rechnung (eigenes Zählen, eigene Wertiteration)."""

import numpy as np
import pytest

import dqo_auswahl as A
import dqo_daten as Dn
import dqo_hand as H
import dqo_verfahren as V
import dqo_welt as W
import rw_logdaten as L


def test_die_siebzehn_verfahren_und_ihre_festen_nummern():
    assert A.VERFAHREN == (("pess", 0.03), ("pess", 0.1), ("pess", 0.3), ("pess", 1.0), ("pess", 3.0), ("pess", 10.0), ("pess", 30.0),
                           ("restr", 1), ("restr", 2), ("restr", 3), ("restr", 5), ("restr", 10), ("restr", 20), ("klonen",), ("klonen_b50",), ("bqs",), ("bq0",))
    assert (A.ANZAHL, A.NR_FEST, A.NR_KLONEN, A.NR_GESEHEN, A.STROM_AUSWAHL, A.N_SCHLUESSEL, A.TOL_WAHL) == (17, 4, 13, 15, 53, 50, 1e-9)


def test_datensatznummer_und_schluessel():
    assert A.datensatznummer(100, "zufall", 500) == 0
    assert A.datensatznummer(100, "exp0", 2000) == 3 * 1 + 1
    assert A.datensatznummer(101, "mix0.1", 10000) == 36 + 3 * 5 + 2
    assert A.datensatznummer(100, "fehl0.3", 10000) == 3 * 11 + 2
    assert A.datensatznummer(102, "schlecht0.4", 2000) == 18 + 3 * 2 + 1
    assert Dn.LAGEN_GITTER == ("zufall", "exp0", "exp0.2", "exp0.5", "exp0.8", "mix0.1", "mix0.25", "mix0.5", "mix0.75", "mix0.9", "fehl0.15", "fehl0.3")
    import rw_rng as rng
    assert np.array_equal(A.schluessel(7, 3), rng.uniform(1003 * 100000 + 7, 53, 0, np.arange(17)))
    assert len(set(A.schluessel(7, 3).tolist())) == 17
    viele = A.schluessel_viele([7, 2159, 539], range(50))
    assert viele.shape == (50, 3, 17)
    for i, d in enumerate((7, 2159, 539)):
        for z in (0, 3, 49):
            assert np.array_equal(viele[z, i], A.schluessel(d, z))


def test_gleichstandsregel_haengt_an_der_nummer_nicht_an_der_reihenfolge():
    nummern = list(range(17))
    werte = np.zeros(17)
    werte[[3, 9, 15]] = 5.0
    werte[11] = 5.0 - 5e-10                                   # innerhalb der Toleranz
    werte[2] = 5.0 - 5e-8                                     # außerhalb
    top = A.spitze(nummern, werte)
    assert top == frozenset({3, 9, 11, 15})
    perm = np.random.default_rng(0).permutation(17)
    assert A.spitze([nummern[i] for i in perm], werte[perm]) == top
    key = A.schluessel(5, 0)
    wahl = A.waehle(top, key)
    assert wahl in top and wahl == A.waehle(set(sorted(top, reverse=True)), key) and key[wahl] == max(key[i] for i in top)
    assert A.waehle_erste(top) == 3 and A.waehle_letzte(top) == 15
    assert A.aus_maske(A.maske(top)) == top


def _eigene_bewertung(inst, lern, pruef, pi):
    """Wert am Start von pi im Zählmodell der Prüfhälfte: eigenes Zählen aus den rohen Übergängen, Wertiteration (unbelegt: stehen bleiben, -1)."""
    S, g = inst.S, inst.gamma
    zahl, summe, ziel = {}, {}, {}
    for e in range(pruef["s"].shape[0]):
        for t in range(pruef["s"].shape[1]):
            if pruef["v"][e, t]:
                k = (int(pruef["s"][e, t]), int(pruef["a"][e, t]))
                zahl[k] = zahl.get(k, 0) + 1
                summe[k] = summe.get(k, 0.0) + float(pruef["r"][e, t])
                ziel.setdefault(k, {}).setdefault(int(pruef["s2"][e, t]), 0)
                ziel[k][int(pruef["s2"][e, t])] += 1
    ende = inst.welt.endzustand
    W_ = np.zeros(S)
    for _ in range(3000):
        neu = np.zeros(S)
        for s in range(S):
            if ende[s]:
                continue
            k = (s, int(pi[s]))
            if k in zahl:
                neu[s] = summe[k] / zahl[k] + g * sum(c / zahl[k] * W_[s2] for s2, c in ziel[k].items())
            else:
                neu[s] = inst.bel.schritt + g * W_[s]
        if np.abs(neu - W_).max() < 1e-11:
            W_ = neu
            break
        W_ = neu
    return float(W_[inst.welt.start])


def test_kreuzpruefung_gegen_eigene_rechnung(lab100):
    seed = Dn.daten_seed(100)
    D = Dn.erzeuge(lab100, "schlecht0.25", 500, seed)
    prio = L.prioritaet(lab100, seed)
    nummern = (4, 13, 15)
    werte = A.bewertungen(lab100, D, prio, seed, nummern)
    teile = [D["s"].shape[0]]
    assert teile[0] >= 2
    for nr in nummern:
        summe = 0.0
        for rest in (0, 1):
            lern = L.teilmenge(D, np.arange(rest, D["s"].shape[0], 2))
            pruef = L.teilmenge(D, np.arange(1 - rest, D["s"].shape[0], 2))
            pi = A.politik(lab100, lern, L.zaehlmodell(lab100, lern), prio, nr, seed)
            summe += _eigene_bewertung(lab100, lern, pruef, pi)
        assert werte[nr] == pytest.approx(summe / 2, abs=1e-6)
    assert np.isnan(werte[0])


def test_zweite_handinstanz_mit_zwei_fahrten_und_gleichstand():
    """Zwei Fahrten im Gang: die erste geradeaus, die zweite mit einem Umweg (Ost, West, Ost, Ost). Die Hälften lernen aus je einer Fahrt.

    Unter 'schleife' und 'falle' liefern viele Verfahren dieselbe Politik und dieselbe Bewertung: die Spitzenmenge enthält mehrere Nummern, der Schlüssel entscheidet."""
    inst = H.instanz()
    gerade = [(0, 1, 1), (1, 1, 2), (2, 1, 3)]
    umweg = [(0, 1, 1), (1, 3, 0), (0, 1, 1), (1, 1, 2), (2, 1, 3)]
    T = len(umweg)
    D = H.logdaten(inst, umweg)
    d1 = H.logdaten(inst, gerade)
    voll = {k: np.zeros((2, T), dtype=D[k].dtype) for k in ("s", "a", "s2", "r", "v")}
    for k in voll:
        voll[k][0, :3] = d1[k][0]
        voll[k][1] = D[k][0]
    voll["N"] = 8
    prio = L.prioritaet(inst, H.PRIORITAETS_SEED)
    werte = A.bewertungen(inst, voll, prio, 1)
    top = A.spitze(A.NUMMERN_ALLE, werte)
    assert len(top) >= 2
    assert A.NR_FEST in top and A.NR_KLONEN in top                 # beide Hälften enthalten den geraden Weg, beide Verfahren finden ihn
    g = A.alle_gaps(inst, voll, prio, 1)
    assert g[A.NR_FEST] == pytest.approx(0.0, abs=1e-12) and g[A.NR_KLONEN] == pytest.approx(0.0, abs=1e-12)
    wahl = A.waehle(top, A.schluessel(0, 0))
    assert wahl in top and wahl == A.waehle(top, A.schluessel(0, 0))


def test_pessimismus_gegen_eigene_wertiteration(lab100, datensatz_mix):
    """plane(c = 3, unbelegt = Falle) gegen eine eigene Iteration aus den rohen Übergängen."""
    D, seed = datensatz_mix
    prio = L.prioritaet(lab100, seed)
    M = L.zaehlmodell(lab100, D)
    _, _, Q = L.plane(lab100, M, prio, 1, 3.0, "falle")
    s, a, r, s2, v = D["s"], D["a"], D["r"], D["s2"], D["v"]
    S, g = lab100.S, lab100.gamma
    n = np.zeros((S, 4))
    rs = np.zeros((S, 4))
    T = np.zeros((S, 4, S))
    for e in range(s.shape[0]):
        for t in range(s.shape[1]):
            if v[e, t]:
                n[s[e, t], a[e, t]] += 1
                rs[s[e, t], a[e, t]] += r[e, t]
                T[s[e, t], a[e, t], s2[e, t]] += 1
    nn = np.maximum(n, 1)
    rmit = rs / nn
    P = T / nn[:, :, None]
    ende = lab100.welt.endzustand
    Q2 = np.zeros((S, 4))
    for _ in range(4000):
        Vw = np.where(ende, 0.0, Q2.max(axis=1))
        neu = np.where(n > 0, rmit - 3.0 / np.sqrt(nn) + g * (P @ Vw), -100.0)
        if np.abs(neu - Q2)[~ende].max() < 1e-10:
            Q2 = neu
            break
        Q2 = neu
    assert np.abs(Q - Q2)[~ende].max() < 1e-6


@pytest.mark.parametrize("lage,N", [("zufall", 500), ("schlecht0.25", 500), ("mix0.5", 2000)])
def test_klonen_und_pessimismus_stehen_in_der_wahltabelle_wie_im_gitter(lage, N):
    """Die Kandidaten auf allen Daten sind dieselben Politiken wie die Spalten des Gitters."""
    inst = W.instanz(103)
    seed = Dn.daten_seed(103)
    D = Dn.erzeuge(inst, lage, N, seed)
    prio = L.prioritaet(inst, seed)
    g = A.alle_gaps(inst, D, prio, seed)
    f = V.gaps_fest(inst, D, seed)
    for nr, spalte in ((A.NR_KLONEN, "klonen"), (14, "klonen_b50"), (A.NR_FEST, "pess3"), (3, "pess1"), (A.NR_GESEHEN, "bqs"), (16, "bq0"), (7, "restr1")):
        assert g[nr] == pytest.approx(f[spalte], abs=1e-12)

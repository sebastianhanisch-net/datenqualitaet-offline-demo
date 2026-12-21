"""Die Aussagen in Worten gegen die Zahlen: Urteile, Gleichstandsregel, nie gesehene Richtungen, feste Fehler, breites Raster."""

from pathlib import Path

import numpy as np
import pytest

import dqo_auswahl as A
import dqo_constants as C
import dqo_daten as Dn
import dqo_evaluation as Ev
import dqo_messung as M
import dqo_visualization as Vi
import dqo_welt as W
import dqo_zahlen as Z
import rw_logdaten as L

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
LAGEN = [(lage, N) for lage in C.LABOR_LAGEN for N in C.LABOR_N]


def de(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


@pytest.mark.parametrize("lage,N", LAGEN)
def test_urteil_reiter_3_gilt_unter_allen_drei_regeln(lage, N):
    r = Ev.reiter3(lage, N)
    art, text = Ev.verdikt_reiter3(r)
    d = [r[k] - r["fest"] for k in ("kp", "erste", "letzte")]
    assert de(r["fest"] - r["best"]) in text
    if "ist hier schlechter als der feste Abzug" in text:
        assert art == "warning" and min(d) > 0.01
        assert f"um {de(min(d))} bis {de(max(d))}." in text
    elif "praktisch gleichauf" in text:
        assert max(abs(x) for x in d) <= Ev.GLEICHAUF
    elif "ist hier nicht besser" in text:
        assert -Ev.GLEICHAUF <= min(d) <= 0.01 and max(d) > Ev.GLEICHAUF
        von, bis = de(max(min(d), 0.0)), de(max(d))
        if "Es liegt um" in text:
            assert max(d) - min(d) <= Ev.GLEICHAUF and (f"um {bis} dahinter" if von == bis else f"um {von} bis {bis} dahinter") in text
        else:
            assert max(d) - min(d) > Ev.GLEICHAUF and text.endswith(f"hängt an der Gleichstandsregel: {von} bis {bis}.")
    else:
        assert "besser oder schlechter" in text and min(d) < -Ev.GLEICHAUF
    assert "besser als der feste Abzug," not in text       # kein Urteil „die Daten sind besser“, das nur unter einer Regel gilt


def test_urteile_kommen_in_mehreren_arten_vor():
    """Die Prüfung oben ist nicht leer: mindestens Warnung und Info treten in den zeigbaren Lagen auf."""
    arten = {Ev.verdikt_reiter3(Ev.reiter3(lage, N))[0] for lage, N in LAGEN}
    assert {"warning", "info"} <= arten and "success" not in arten


def test_urteil_reiter_2_nennt_die_zahlen():
    for gk, gp in ((1.1, 0.9), (0.6, 0.01), (0.01, 0.3), (0.2, 0.21)):
        art, text = Ev.verdikt_reiter2(gk, gp)
        assert de(gk, 2) in text and de(gp, 2) in text
    assert "scheitern beide" in Ev.verdikt_reiter2(1.1, 1.1)[1]


@pytest.mark.parametrize("lage,N,lab", [("zufall", 500, 100), ("mix0.25", 500, 101), ("exp0.8", 500, 101), ("schlecht0.25", 500, None)])
def test_siebzehnfacher_gleichstand_ist_der_wert_minus_hundert(lage, N, lab):
    a = Ev.auswahl(lage, N, 1)
    voll = (1 << A.ANZAHL) - 1
    if lab is None:
        lab = int(a["lab"][np.flatnonzero(a["spitze"] == voll)[0]])
    assert int(a["spitze"][list(a["lab"]).index(lab)]) == voll
    inst = W.instanz(lab)
    seed = Dn.daten_seed(lab, Dn.ZIEHUNGEN[1])
    D = Dn.erzeuge(inst, lage, N, seed)
    assert A.bewertungen(inst, D, L.prioritaet(inst, seed), seed) == pytest.approx(np.full(17, -100.0), abs=1e-6)


def test_anzahl_der_gleichstaende_und_reiter_3_beispiel_zufall():
    assert Ev.alle_gleich("zufall", 500) == 120 and Ev.alle_gleich("zufall", 2000) == 111
    assert "in 120 alle 17 Verfahren gleich" in README and "mit 2 000 noch in 111" in README
    r = Ev.reiter3("zufall", 2000)
    assert f"gewürfelt {de(r['kp'])}, erstes {de(r['erste'])}, letztes {de(r['letzte'])}, fester Abzug {de(r['fest'])}" in README


def test_nie_gesehenes_wird_gewaehlt():
    u = {(lage, N): Z.unbelegt(lage, N, "pess3") for lage, N in (("zufall", 500), ("zufall", 2000), ("schlecht0.25", 500), ("exp0.2", 500), ("schlecht0.4", 2000))}
    a = u["zufall", 500]
    assert a["labs"] == 60
    assert f"in {a['datensaetze']} von 60 Datensätzen ({a['felder']} von {C.n_text(a['beobachtet'])} beobachteten Feldern)" in README
    assert f"2 000 Übergänge: in {u['zufall', 2000]['datensaetze']} von 60" in README
    assert f"q = 0,25, 500: in {u['schlecht0.25', 500]['datensaetze']} von 60" in README
    assert u["exp0.2", 500]["datensaetze"] == 0 and "Experte ε = 0,2, 500: in keinem" in README
    assert f"bei Zufall 500 bei {de(a['gap_hart'])} statt {de(a['gap'])}" in README
    assert f"bei Zufall 2 000 bei {de(u['zufall', 2000]['gap_hart'])} statt {de(u['zufall', 2000]['gap'])}" in README
    assert f"bei q = 0,40 und 2 000 bei {de(u['schlecht0.4', 2000]['gap_hart'])} statt {de(u['schlecht0.4', 2000]['gap'])}" in README
    b = Z.unbelegt("exp0.2", 500, "bq0")
    assert f"in {b['datensaetze']} von 60 Datensätzen, gap {de(b['gap'])} statt {de(b['gap_hart'])}" in README
    assert f"in {Z.unbelegt('zufall', 2000, 'pess3', 'B')['datensaetze']} von 60 Datensätzen gewählt" in README
    assert Z.unbelegt("zufall", 500, "restr1")["datensaetze"] > 0      # auch „mit −100 zählen“ verbietet nichts


@pytest.mark.parametrize("fall", [("A", "zufall", 500, "pess3"), ("A", "exp0.2", 500, "bq0"), ("B", "zufall", 2000, "pess3")])
def test_unbelegt_neu_gerechnet(fall):
    bel, lage, N, verfahren = fall
    for lab in (100, 131):
        z = M.zeile_unbelegt(lab, bel, lage, N, verfahren)
        alt = Ev.waehle_zeilen("unbelegt.csv", bel=bel, lage=lage, N=N, verfahren=verfahren, lab=lab)
        assert len(alt["lab"]) == 1
        for spalte, wert in zip(M.KOPF_UNBELEGT[5:], z[5:]):
            assert alt[spalte][0] == pytest.approx(wert, abs=2e-6), (fall, lab, spalte)


def test_feste_fehler_anteile():
    f = Z.fest(0.25)
    assert 0.23 < f["fest"] < 0.26 and 0.17 < f["falsch"] < 0.20      # „etwa ein Viertel“ fest, „knapp ein Fünftel“ falsch
    assert "knapp ein Fünftel aller Felder falsch" in README and "knapp ein Fünftel aller Felder falsch" in APP
    assert "25 % falschen" not in README + APP


def test_breites_raster_pessimismus_nirgends_schlechter():
    for lage in Dn.LAGEN_GITTER:
        for N in (2000, 10000):
            b = Z.breit(lage, N)
            assert b["pess3"] <= b["klonen"] + 1e-4, (lage, N)
    for lage in ("exp0", "exp0.2", "exp0.5"):
        for N in (2000, 10000):
            assert abs(Z.breit(lage, N)["pess3"] - Z.breit(lage, N)["klonen"]) < 0.001


def test_abzug_drei_nur_knapp_vorn():
    ab = Z.abstimmung()
    assert ab["beste_fest"] == 4 and 0 <= ab["pess1"] - ab["pess3"] < 0.002
    assert "praktisch gleich" in APP


def test_keine_aussage_vom_ausschluss():
    for text in (README, APP, (ROOT / "dqo_visualization.py").read_text(encoding="utf-8")):
        for alt in ("nur Gesehenes zulassen", "nur Gesehenes<br>zulassen", "schlechtestmöglich", "Planen nur über Gesehenes", "immer denselben Zug",
                    "anderes Fahrzeug", "Beschränkung auf Gesehenes"):
            assert alt not in text, alt


def test_balken_zeigt_beide_listenregeln():
    r = Ev.reiter3("schlecht0.25", 500)
    fig = Vi.bild_balken(r)
    marken = {s.name: s.y[0] for s in fig.data if s.name and s.name.startswith("Gleichstand:")}
    assert marken == {"Gleichstand: erstes der Liste": r["erste"], "Gleichstand: letztes der Liste": r["letzte"]}
    assert fig.layout.yaxis.range[1] > max(r["erste"], r["letzte"])

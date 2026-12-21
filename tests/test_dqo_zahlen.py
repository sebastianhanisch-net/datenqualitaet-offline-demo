"""Die Zahlen der README gegen die CSV unter messdaten/, und die CSV für zwei Labyrinthe neu gerechnet."""

import re
from pathlib import Path

import numpy as np
import pytest

import dqo_evaluation as Ev
import dqo_messung as M
import dqo_zahlen as Z

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def de(x, n=3):
    s = f"{x:.{n}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace(".", ",")


def test_tabelle_der_fahrer():
    namen = {"Zufall": "zufall", "Experte ε = 0,2": "exp0.2", "Experte ε = 0,8": "exp0.8", "Mischung 10 % Experte": "mix0.1", "Mischung 50 % Experte": "mix0.5",
             "feste Fehler q = 0,25": "schlecht0.25", "feste Fehler q = 0,40": "schlecht0.4", "sicher falsch δ = 0,15": "fehl0.15"}
    for name, lage in namen.items():
        zeile = next(z for z in README.splitlines() if z.startswith(f"| {name} ("))
        zellen = [c.strip() for c in zeile.strip("|").split("|")]
        assert zellen[0] == f"{name} ({de(Z.zelle(lage, 500)['geber'])})"
        soll = [de(Z.zelle(lage, N)["klonen"]) for N in (500, 10000, 50000)] + [de(Z.zelle(lage, N)["pess3"]) for N in (500, 10000, 50000)]
        assert zellen[1:] == soll, name


def test_zweite_ziehung_gleiches_urteil():
    assert Z.urteil_gleich_beide_ziehungen() == (60, 60)
    assert "In allen 60 Zellen (15 Fahrerarten mal 4 Datenmengen)" in README


def test_zufallsfahrten():
    z = Z.zufall()
    mittel = [z[f"klonen{N}"][0] for N in (500, 2000, 5000, 10000, 50000)]
    assert f"Nachmachen liegt im Mittel bei gap {de(min(mittel), 2)} bis {de(max(mittel), 2)}" in README
    assert [z[f"ueber1_{N}"] for N in (500, 2000, 5000, 10000, 50000)] == [60, 59, 60, 60, 60]
    assert f"im Mittel gap {de(z['zufallspolitik'][0])}" in README
    assert f"nie ankommen) {de(z['schleife'][0])} (je Labyrinth {de(z['schleife_min'])} bis {de(z['schleife_max'])})" in README
    assert f"hat {de(z['stoch5000'][0])} ± {de(z['stoch5000'][1])}" in README


def test_fuenf_ziehungen():
    k = [Z.band("zufall", N, "klonen") for N in (500, 2000, 10000, 50000)]
    assert f"Nachmachen {de(min(b[0] for b in k))} bis {de(max(b[1] for b in k))} (über alle N)" in README
    for N in (500, 2000, 10000, 50000):
        lo, hi, werte = Z.band("zufall", N, "pess3")
        assert len(werte) == 5
        assert f"{de(lo)} bis {de(hi)} ({f'{N:,}'.replace(',', ' ')})" in README
    lo, hi, _ = Z.band("schlecht0.25", 500, "klonen")
    k2 = [Z.band("schlecht0.25", N, "klonen") for N in (500, 2000, 10000, 50000)]
    assert f"Nachmachen {de(min(b[0] for b in k2))} bis {de(max(b[1] for b in k2))}, Pessimismus" in README
    for N in (500, 2000, 10000):
        lo, hi, _ = Z.band("schlecht0.25", N, "pess3")
        assert f"{de(lo)} bis {de(hi)} ({f'{N:,}'.replace(',', ' ')})" in README


def test_fester_fehler_ohne_rauschen_und_belohnung_b():
    e = Z.eps0("schlecht0.25", 0.0, 50000)
    assert f"Nachmachen {de(e['klonen'])}, Pessimismus {de(e['pess3'])} (mit Rauschen 0,2: {de(Z.eps0('schlecht0.25', 0.2, 50000)['pess3'])})" in README
    assert f"Pessimismus {de(Z.belohnung('A', 'zufall', 2000, 'pess3'))} gegen {de(Z.belohnung('B', 'zufall', 2000, 'pess3'))}" in README
    assert f"{de(Z.belohnung('A', 'schlecht0.25', 2000, 'pess3'))} gegen {de(Z.belohnung('B', 'schlecht0.25', 2000, 'pess3'))}" in README
    assert Z.belohnung_gleich("klonen") < 1e-6 and Z.belohnung_gleich("restr1") < 1e-6


def test_verfahrenswahl_tabelle():
    import dqo_daten as Dn
    r1, r2 = Z.regret(Dn.LAGEN_GITTER, 1), Z.regret(Dn.LAGEN_GITTER, 2)
    for name, s in (("fester Abzug 3", "fest"), ("die Daten wählen (Zufallsschlüssel)", "kreuz"), ("die Daten wählen, nur zwischen den Abzugsstufen", "kreuz_pess"),
                    ("planen ohne Abzug", "gesehen"), ("nachmachen", "klonen"), ("bei Gleichstand das erste der Liste", "erste"),
                    ("bei Gleichstand das letzte der Liste", "letzte"), ("bei Gleichstand das beste (braucht die Lösung)", "beste"),
                    ("bei Gleichstand das schlechteste", "schlechteste")):
        assert f"| {name} | {de(r1[s])} / {de(r2[s])} |" in README, name
    proz = lambda x: f"{100 * x:.0f}"
    assert f"({proz(r1['mehrere_anteil'])} % / {proz(r2['mehrere_anteil'])} % der Datensätze)" in README
    assert f"in {proz(r1['spreizung_anteil'])} % / {proz(r2['spreizung_anteil'])} % aller Datensätze" in README
    assert f"bei {proz(r1['leicht_anteil'])} % / {proz(r2['leicht_anteil'])} %" in README
    assert f"{de(r1['schwierig_fest'])} / {de(r2['schwierig_fest'])} dahinter, im größten Einzelfall {de(max(r1['fest_max_einzel'], r2['fest_max_einzel']), 2)}" in README


def test_je_lage_und_je_datensatz():
    z, j = Z.zellen_wahl(), Z.je_datensatz()
    assert z["zellen"] == 45 and z["unter_mittel"] == 0 and z["unter_ziehung"] == 0
    assert f"höchstens {de(z['fest_max_mittel'])} hinter dem besten" in README and f"je Ziehung höchstens {de(z['fest_max_ziehung'])}" in README
    assert j["gesamt"] == 5400 and "(5 400)" in README
    assert (f"besser in {de(j['besser_von'], 1)} bis {de(j['besser_bis'], 1)} % und schlechter in {de(j['schlechter_von'], 1)} bis {de(j['schlechter_bis'], 1)} %") in README
    assert f"(gewürfelt: {de(j['regel']['zufaellig'][0], 1)} % und {de(j['regel']['zufaellig'][1], 1)} %)" in README
    assert z["erste_unter"] == 2 and f"in 2 von 90 Lage-Ziehungen darunter, höchstens um {de(z['erste_unter_max'])}; „letztes“: in {z['letzte_unter']})" in README
    assert z["vorsprung_max"] <= Ev.GLEICHAUF                      # „um mehr als 0,002 besser: nirgends“ unter allen drei Regeln
    assert f"um mehr als {de(Ev.GLEICHAUF)} besser als der feste Abzug" in README


def test_startbeispiel_reiter_3():
    r = Ev.reiter3("schlecht0.25", 500)
    assert (f"bestes {de(r['best'])}, fester Abzug {de(r['fest'])}, planen ohne Abzug {de(r['gesehen'])}, Nachmachen {de(r['klonen'])}, "
            f"Daten wählen {de(r['kp'])} ({de(r['kp_min'])} bis {de(r['kp_max'])} über die Schlüssel; erstes der Liste {de(r['erste'])}, letztes {de(r['letzte'])})") in README
    r = Ev.reiter3("schlecht0.25", 2000)
    assert f"Bei N = 2 000 schrumpft der Unterschied: fester Abzug {de(r['fest'])}, Daten wählen {de(r['kp'])}" in README


def test_grenzen():
    b = Z.breit("zufall", 10000)
    assert f"noch bei {de(b['pess3'])} (Nachmachen {de(b['klonen'])})" in README
    d = Z.datenmass()
    assert f"Trefferquote von {de(d['ausgewogen'], 2)}" in README
    f = d["bei_festen_fehlern"]["fehl0.15"]
    assert f"nur {f['erkannt']} von {f['noetig']} Fällen" in README
    ab = Z.abstimmung()
    assert ab["beste_fest"] == 4
    assert f"feste Fehler q = 0,40: {de(Z.zelle('schlecht0.4', 10000)['pess3'])}, bei 50 000 noch {de(Z.zelle('schlecht0.4', 50000)['pess3'])}" in README


def test_csv_haben_die_erwarteten_zeilen():
    assert len(Ev.tabelle("gitter.csv")["lab"]) == 2 * 60 * 15 * 4
    assert len(Ev.tabelle("auswahl.csv")["lab"]) == 2 * 60 * 15 * 3
    assert len(Ev.tabelle("abstimm.csv")["lab"]) == 30 * 12 * 4
    assert len(Ev.tabelle("band.csv")["lab"]) == 5 * 60 * 9
    assert len(Ev.tabelle("zufall.csv")["lab"]) == 60


@pytest.mark.parametrize("lab", [100, 137])
def test_gitter_neu_gerechnet(lab):
    zeilen = M.zeilen_gitter(lab, ziehungen=(1,), lagen=("zufall", "mix0.25", "schlecht0.25"), stufen=(500, 10000))
    for z in zeilen:
        _, _, lage, N, *werte = z
        alt = Ev.waehle_zeilen("gitter.csv", lage=lage, N=N, ziehung=1, lab=lab)
        assert len(alt["lab"]) == 1
        for spalte, wert in zip(M.KOPF_GITTER[4:], werte):
            assert alt[spalte][0] == pytest.approx(wert, abs=2e-6), (lab, lage, N, spalte)


def test_auswahl_neu_gerechnet():
    lab = 121
    zeilen = M.zeilen_auswahl(lab, ziehungen=(2,), lagen=("schlecht0.25", "mix0.5"), stufen=(500,))
    for z in zeilen:
        _, _, lage, N, spitze, pess, *gaps = z
        alt = Ev.waehle_zeilen("auswahl.csv", lage=lage, N=N, ziehung=2, lab=lab)
        assert (int(alt["spitze"][0]), int(alt["spitze_pess"][0])) == (spitze, pess)
        assert np.array([alt[f"g{i}"][0] for i in range(17)]) == pytest.approx(gaps, abs=2e-6)

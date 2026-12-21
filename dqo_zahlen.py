"""Alle Kennzahlen, die README und App nennen, aus den CSV-Dateien unter messdaten/ (kein eigenes Rechnen der Verfahren).

Aufruf zum Ansehen: python dqo_zahlen.py"""

from functools import lru_cache

import numpy as np

import dqo_auswahl as A
import dqo_daten as Dn
import dqo_evaluation as Ev

SCHWIERIG = 0.05                    # Datensatz "schwierig": bestes Verfahren liegt schon mindestens so weit vom Optimum
KLONEN_REICHT = 0.05                # Datenmaß: Klonen um mehr als so viel schlechter als Pess3
DATENLAGEN_45 = tuple((lage, N) for lage in Dn.LAGEN for N in Dn.N_AUSWAHL)
BAND_LAGEN = Dn.LAGEN_GITTER        # "36 Zellen" = 12 Datenarten x 3 N; die schlecht-Lagen gesondert


def _mse(x):
    return (Ev.mittel(x), Ev.se(x))


@lru_cache(maxsize=1)
def zufall() -> dict:
    """Teil A: Klonen aus Zufallsdaten."""
    z = Ev.tabelle("zufall.csv")
    out = dict(schleife=_mse(z["schleife"]), schleife_min=float(z["schleife"].min()), schleife_max=float(z["schleife"].max()),
               zufallspolitik=_mse(z["zufallspolitik"]), zufallspolitik_pziel=_mse(z["zufallspolitik_pziel"]), stoch5000=_mse(z["stoch5000"]),
               pess3_5000=_mse(z["pess3_5000"]), pziel_optimal_min=float(z["pziel_optimal"].min()))
    for N in (500, 5000, 50000):
        out[f"klonen{N}"] = _mse(z[f"klonen{N}"])
        out[f"ueber1_{N}"] = int((z[f"klonen{N}"] > 1).sum())
        out[f"pziel{N}"] = _mse(z[f"pziel{N}"])
        out[f"pziel_unter_halb{N}"] = int((z[f"pziel{N}"] < 0.5).sum())
        out[f"minus_zufallspolitik{N}"] = _mse(z[f"klonen{N}"] - z["zufallspolitik"])
    for N in (2000, 10000):
        k = Ev.gitter("zufall", N, "klonen")
        out[f"klonen{N}"] = _mse(k)
        out[f"ueber1_{N}"] = int((k > 1).sum())
    k2000 = Ev.gitter("zufall", 2000, "klonen")
    lab = Ev.waehle_zeilen("gitter.csv", lage="zufall", N=2000, ziehung=1)["lab"]
    out["unter1_2000"] = [(int(l), float(v)) for l, v in zip(np.sort(lab), k2000) if v <= 1]
    return out


@lru_cache(maxsize=None)
def band(lage: str, N: int, spalte: str) -> tuple:
    """Kleinster und größter Mittelwert über die fünf Datenziehungen (band.csv)."""
    z = Ev.waehle_zeilen("band.csv", lage=lage, N=N)
    m = [float(z[spalte][z["versatz"] == v].mean()) for v in np.unique(z["versatz"])]
    return min(m), max(m), m


def band_geber(lage: str) -> tuple:
    return band(lage, 500, "geber")


@lru_cache(maxsize=None)
def zelle(lage: str, N: int, ziehung: int = 1) -> dict:
    """Mittel je Spalte und Zählungen einer Datenlage (gitter.csv)."""
    g = {s: Ev.gitter(lage, N, s, ziehung) for s in ("geber", "klonen", "klonen_b50", "bq0", "bqs", "restr1", "pess1", "pess3")}
    out = {s: Ev.mittel(v) for s, v in g.items()}
    out.update({s + "_se": Ev.se(v) for s, v in g.items()})
    out["pess_gegen_klonen"] = Ev.zaehlung(g["pess3"], g["klonen"])
    out["klonen_gegen_geber"] = Ev.zaehlung(g["klonen"], g["geber"])
    out["pess_gegen_geber"] = Ev.zaehlung(g["pess3"], g["geber"])
    out["klonen_schlechter_geber"] = int((g["klonen"] > g["geber"]).sum())
    out["differenz"] = _mse(g["klonen"] - g["pess3"])
    out["bqs_gleich_restr1"] = bool(np.all(np.abs(g["bqs"] - g["restr1"]) < 1e-6))
    return out


def urteil_gleich_beide_ziehungen() -> tuple:
    """(Zellen mit gleichem Urteil Klonen gegen Pess3 in beiden Ziehungen, Zellen insgesamt); Urteil: |Differenz| <= 0,01 gleich, sonst Vorzeichen."""
    gleich = gesamt = 0
    for lage in Dn.LAGEN:
        for N in Dn.N_STUFEN:
            u = []
            for z in (1, 2):
                d = zelle(lage, N, z)["differenz"][0]
                u.append(0 if abs(d) < 0.01 else (1 if d > 0 else -1))
            gleich += u[0] == u[1]
            gesamt += 1
    return gleich, gesamt


# ---------------------------------------------------------------- Teil D: feste Fehler ohne Rauschen

@lru_cache(maxsize=None)
def eps0(lage: str, eps: float, N: int) -> dict:
    z = Ev.waehle_zeilen("eps0.csv", lage=lage, eps=eps, N=N)
    return dict(geber=Ev.mittel(z["geber"]), klonen=Ev.mittel(z["klonen"]), pess3=Ev.mittel(z["pess3"]), zaehlung=Ev.zaehlung(z["pess3"], z["klonen"]))


# ---------------------------------------------------------------- Teil E: Verfahrenswahl

@lru_cache(maxsize=None)
def regret(lagen: tuple, ziehung: int) -> dict:
    """Rückstand auf das beste von 17 Verfahren, Mittel über alle Datensätze der Datenlagen (je 60 Labyrinthe und N = 500, 2 000, 10 000)."""
    teile = dict(fest=[], pess1=[], gesehen=[], klonen=[], kreuz=[], kreuz_pess=[], best=[], erste=[], letzte=[], beste=[], schlechteste=[])
    spitzen, gleicher_gap, spreizung, gesamt = 0, 0, 0, 0
    schluessel_mittel = []
    for lage in lagen:
        for N in Dn.N_AUSWAHL:
            a = Ev.auswahl(lage, N, ziehung)
            g, best = a["g"], a["g"].min(axis=1)
            teile["best"].append(best)
            teile["fest"].append(g[:, A.NR_FEST] - best)
            teile["pess1"].append(g[:, 3] - best)
            teile["gesehen"].append(g[:, A.NR_GESEHEN] - best)
            teile["klonen"].append(g[:, A.NR_KLONEN] - best)
            k = Ev.kreuz_gaps(lage, N, ziehung) - best
            teile["kreuz"].append(k.mean(axis=0))
            schluessel_mittel.append(k.mean(axis=1))
            teile["kreuz_pess"].append((Ev.kreuz_gaps(lage, N, ziehung, "spitze_pess") - best).mean(axis=0))
            for r in ("erste", "letzte", "beste", "schlechteste"):
                teile[r].append(Ev.regel_gaps(lage, N, ziehung, r) - best)
            m = ((a["spitze"][:, None] >> np.arange(A.ANZAHL)) & 1).astype(bool)
            mehrere = m.sum(axis=1) > 1
            spitzen += int(mehrere.sum())
            spanne = np.where(m, g, -np.inf).max(axis=1) - np.where(m, g, np.inf).min(axis=1)
            gleicher_gap += int((mehrere & (spanne <= 1e-6)).sum())
            spreizung += int((spanne > 0.01).sum())
            gesamt += len(best)
    out = {k: float(np.mean(np.concatenate(v))) for k, v in teile.items()}
    schl = np.mean(np.array(schluessel_mittel), axis=0)          # je Schlüssel: Mittel über die Zellen
    out["kreuz_min"], out["kreuz_max"] = float(schl.min()), float(schl.max())
    best_alle = np.concatenate(teile["best"])
    fest_alle = np.concatenate(teile["fest"])
    out["leicht_anteil"] = float((best_alle < 0.01).mean())
    s = best_alle >= SCHWIERIG
    out["schwierig_zahl"] = int(s.sum())
    out["schwierig_fest"] = float(fest_alle[s].mean())
    out["schwierig_fest_ueber_005"] = float((fest_alle[s] > 0.05).mean())
    out["fest_max_einzel"] = float(fest_alle.max())
    out["mehrere_anteil"] = spitzen / gesamt
    out["spreizung_anteil"] = spreizung / gesamt
    out["datensaetze"] = gesamt
    return out


@lru_cache(maxsize=1)
def zellen_wahl() -> dict:
    """Je Datenlage (45) und Ziehung: Rückstand des festen Abzugs und ob die Kreuzprüfung im Mittel darunter liegt."""
    fest_max_ziehung, fest_max_mittel, unter_ziehung, unter_mittel = 0.0, 0.0, 0, 0
    erste_unter, letzte_unter = [], []
    vorsprung_max = 0.0                                   # größter Vorsprung der Wahl vor dem festen Abzug, je Ziehung, über alle drei Regeln
    for lage, N in DATENLAGEN_45:
        r = Ev.reiter3(lage, N)
        for z, je in r["je"].items():
            fest_max_ziehung = max(fest_max_ziehung, je["fest"] - je["best"])
            unter_ziehung += je["kp"] < je["fest"] - 1e-9
            if je["erste"] < je["fest"] - 1e-9:
                erste_unter.append(je["fest"] - je["erste"])
            if je["letzte"] < je["fest"] - 1e-9:
                letzte_unter.append(je["fest"] - je["letzte"])
            vorsprung_max = max(vorsprung_max, *(je["fest"] - je[k] for k in ("kp", "erste", "letzte")))
        fest_max_mittel = max(fest_max_mittel, r["fest"] - r["best"])
        unter_mittel += r["kp"] < r["fest"] - 1e-9
    return dict(fest_max_ziehung=fest_max_ziehung, fest_max_mittel=fest_max_mittel, unter_ziehung=int(unter_ziehung), unter_mittel=int(unter_mittel),
                erste_unter=len(erste_unter), erste_unter_max=max(erste_unter, default=0.0), letzte_unter=len(letzte_unter), vorsprung_max=vorsprung_max,
                zellen=len(DATENLAGEN_45))


@lru_cache(maxsize=1)
def je_datensatz() -> dict:
    """Je Datensatz (45 Datenlagen x 60 Labyrinthe x 2 Ziehungen): um mehr als 0,01 besser oder schlechter als der feste Abzug.

    besser / schlechter: Gleichstände gewürfelt (Mittel über die Schlüssel); regel: dieselben Anteile (Prozent) je Regel."""
    besser = np.zeros(A.N_SCHLUESSEL)
    schlechter = np.zeros(A.N_SCHLUESSEL)
    fest_regel = {r: np.zeros(2) for r in ("erste", "letzte")}
    gesamt = 0
    for lage, N in DATENLAGEN_45:
        for z in Dn.ZIEHUNGEN:
            a = Ev.auswahl(lage, N, z)
            d = Ev.kreuz_gaps(lage, N, z) - a["g"][:, A.NR_FEST][None, :]
            besser += (d < -0.01).sum(axis=1)
            schlechter += (d > 0.01).sum(axis=1)
            for regel, summe in fest_regel.items():
                e = Ev.regel_gaps(lage, N, z, regel) - a["g"][:, A.NR_FEST]
                summe += ((e < -0.01).sum(), (e > 0.01).sum())
            gesamt += len(a["lab"])
    regeln = {"zufaellig": (100 * besser.mean() / gesamt, 100 * schlechter.mean() / gesamt)}
    regeln.update({r: (100 * s[0] / gesamt, 100 * s[1] / gesamt) for r, s in fest_regel.items()})
    return dict(gesamt=gesamt, besser=float(besser.mean()), schlechter=float(schlechter.mean()), besser_min=int(besser.min()), besser_max=int(besser.max()),
                schlechter_min=int(schlechter.min()), schlechter_max=int(schlechter.max()), regel=regeln,
                besser_von=min(v[0] for v in regeln.values()), besser_bis=max(v[0] for v in regeln.values()),
                schlechter_von=min(v[1] for v in regeln.values()), schlechter_bis=max(v[1] for v in regeln.values()))


@lru_cache(maxsize=1)
def abstimmung() -> dict:
    """c-Wahl und Datenart-Regel auf den 30 Abstimm-Labyrinthen (abstimm_verfahren.csv), geprüft auf den Mess-Labyrinthen."""
    t = Ev.tabelle("abstimm_verfahren.csv")
    mittel = {int(nr): float(t["gap_mittel"][t["nr"] == nr].mean()) for nr in np.unique(t["nr"])}
    beste_fest = min(range(7), key=lambda i: mittel[i])
    regel = {}
    for z in Dn.ZIEHUNGEN:
        teile = []
        for lage in Dn.LAGEN_GITTER:
            for N in Dn.N_AUSWAHL:
                m = (t["lage"] == lage) & (t["N"] == N)
                nr = int(t["nr"][m][np.argmin(t["gap_mittel"][m])])
                g = Ev.auswahl(lage, N, z)["g"]
                teile.append(g[:, nr] - g.min(axis=1))
        regel[z] = float(np.mean(np.concatenate(teile)))
    return dict(mittel_je_nummer=mittel, beste_fest=beste_fest, pess1=mittel[3], pess3=mittel[4], datenart_regel=regel)


@lru_cache(maxsize=1)
def datenmass() -> dict:
    """Trennt die mittlere Rendite der Episoden, ob Klonen genügt? Schwelle auf den Abstimm-Labyrinthen, Trefferquote auf den Mess-Labyrinthen (ausgewogen)."""
    a = Ev.tabelle("abstimm.csv")
    y_a = (a["klonen"] - a["pess3"]) > KLONEN_REICHT
    x_a = a["ret_mean"]
    best = (-1.0, None, None)
    for t in np.unique(x_a):
        for sgn in (1, -1):
            pred = sgn * (x_a - t) > 0
            b = 0.5 * (pred[y_a].mean() + (~pred[~y_a]).mean())
            if b > best[0]:
                best = (float(b), float(t), sgn)
    _, t, sgn = best
    xm, ym = [], []
    for lage in Dn.LAGEN_GITTER:
        for N in Dn.N_STUFEN:
            z = Ev.waehle_zeilen("gitter.csv", lage=lage, N=N, ziehung=1)
            xm.append(z["ret_mean"])
            ym.append((z["klonen"] - z["pess3"]) > KLONEN_REICHT)
    xm, ym = np.concatenate(xm), np.concatenate(ym)
    pred = sgn * (xm - t) > 0
    fehler = {}
    for lage in ("fehl0.15", "fehl0.3"):
        m = np.concatenate([np.full(60, lage)] * len(Dn.N_STUFEN))
        z = [Ev.waehle_zeilen("gitter.csv", lage=lage, N=N, ziehung=1) for N in Dn.N_STUFEN]
        x = np.concatenate([q["ret_mean"] for q in z])
        y = np.concatenate([(q["klonen"] - q["pess3"]) > KLONEN_REICHT for q in z])
        p = sgn * (x - t) > 0
        fehler[lage] = dict(noetig=int(y.sum()), erkannt=int((p & y).sum()), gesamt=len(m))
    return dict(schwelle=t, richtung=sgn, ausgewogen=float(0.5 * (pred[ym].mean() + (~pred[~ym]).mean())), bei_festen_fehlern=fehler)


# ---------------------------------------------------------------- Belohnung B und breites Raster

def belohnung(bel: str, lage: str, N: int, spalte: str) -> float:
    return Ev.mittel(Ev.waehle_zeilen("belohnung.csv", bel=bel, lage=lage, N=N)[spalte])


def belohnung_gleich(spalte: str) -> float:
    """Größte Abweichung zwischen A und B je Datensatz."""
    a = Ev.waehle_zeilen("belohnung.csv", bel="A")[spalte]
    b = Ev.waehle_zeilen("belohnung.csv", bel="B")[spalte]
    return float(np.abs(a - b).max())


@lru_cache(maxsize=None)
def breit(lage: str, N: int) -> dict:
    z = Ev.waehle_zeilen("breit.csv", lage=lage, N=N)
    return dict(klonen=Ev.mittel(z["klonen"]), pess3=Ev.mittel(z["pess3"]))


# ---------------------------------------------------------------- nie gesehene Richtungen, feste Fehler

def unbelegt(lage: str, N: int, verfahren: str, bel: str = "A") -> dict:
    """Wie oft wählt das Verfahren in einem beobachteten Feld eine nie gesehene Richtung (unbelegt.csv, 60 Labyrinthe, Ziehung 1)?"""
    z = Ev.waehle_zeilen("unbelegt.csv", bel=bel, lage=lage, N=N, verfahren=verfahren)
    return dict(datensaetze=int(z["betroffen"].sum()), felder=int(z["felder"].sum()), beobachtet=int(z["beobachtet"].sum()),
                gap=Ev.mittel(z["gap"]), gap_hart=Ev.mittel(z["gap_hart"]), labs=len(z["lab"]))


def fest(q: float) -> dict:
    """Anteil der Felder mit fest gewürfelter Richtung und Anteil aller Felder, deren feste Richtung nicht optimal ist."""
    z = Ev.waehle_zeilen("fest.csv", q=q)
    return dict(fest=float(z["fest"].sum() / z["felder"].sum()), falsch=float(z["falsch"].sum() / z["felder"].sum()))


def _druck():
    """Kompakte Übersicht für die Pflege der README."""
    import pprint
    pprint.pprint(dict(zufall=zufall(), urteil=urteil_gleich_beide_ziehungen(), zellen=zellen_wahl(), datensatz=je_datensatz(),
                       abstimmung=abstimmung(), datenmass=datenmass()), width=150)
    for lage in Dn.LAGEN:
        for N in Dn.N_STUFEN:
            z = zelle(lage, N)
            print(lage, N, " ".join(f"{s}={z[s]:.3f}" for s in ("geber", "klonen", "klonen_b50", "bq0", "bqs", "restr1", "pess1", "pess3")),
                  "pk", z["pess_gegen_klonen"], "kg", z["klonen_gegen_geber"], z["klonen_schlechter_geber"], "pg", z["pess_gegen_geber"],
                  "d", tuple(round(v, 3) for v in z["differenz"]), "z2", round(zelle(lage, N, 2)["klonen"], 3), round(zelle(lage, N, 2)["pess3"], 3))
    for lagen, name in ((Dn.LAGEN_GITTER, "gitter"), (Dn.LAGEN_SCHLECHT, "schlecht")):
        for z in (1, 2):
            print(name, z, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in regret(lagen, z).items()})
    for lage in Dn.LAGEN:
        for N in Dn.N_AUSWAHL:
            r = Ev.reiter3(lage, N)
            print("R3", lage, N, {k: round(r[k], 3) for k in ("best", "fest", "gesehen", "klonen", "kp", "kp_min", "kp_max")},
                  "z1", {k: round(v, 3) for k, v in r["je"][1].items()}, "z2", {k: round(v, 3) for k, v in r["je"][2].items()})
    for lage, N, sp in (("zufall", 500, "klonen"), ("zufall", 2000, "klonen"), ("zufall", 10000, "klonen"), ("zufall", 50000, "klonen")):
        print("band", lage, N, sp, band(lage, N, sp))
    for N in Dn.N_STUFEN:
        print("band zufall pess", N, band("zufall", N, "pess3"))
        print("band s25", N, "k", band("schlecht0.25", N, "klonen"), "p", band("schlecht0.25", N, "pess3"))
    print("band geber", band_geber("schlecht0.25"))
    print("band bq0 exp0.2", band("exp0.2", 50000, "bq0"))
    for lage in ("schlecht0.25", "fehl0.15"):
        for eps in (0.0, 0.2):
            for N in Dn.N_STUFEN:
                print("eps0", lage, eps, N, eps0(lage, eps, N))
    for bel in "AB":
        for lage in ("zufall", "exp0.2", "mix0.5", "schlecht0.25"):
            for N in (2000, 10000):
                print("bel", bel, lage, N, round(belohnung(bel, lage, N, "klonen"), 3), round(belohnung(bel, lage, N, "restr1"), 3), round(belohnung(bel, lage, N, "pess3"), 3))
    print("bel max abw", belohnung_gleich("klonen"), belohnung_gleich("restr1"))
    for lage in Dn.LAGEN_GITTER:
        print("breit", lage, {N: {k: round(v, 3) for k, v in breit(lage, N).items()} for N in (2000, 10000)})


if __name__ == "__main__":
    _druck()

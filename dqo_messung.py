"""Alle vorgerechneten Zahlen der Demo: rechnet die CSV-Dateien unter messdaten/ neu.

Aufruf (aus dem Repo-Ordner), ein Block oder mehrere, ohne Angabe alle:
    python dqo_messung.py gitter abstimm auswahl zufall eps0 band belohnung breit unbelegt
Die Dateien nennen in den ersten Zeilen (beginnend mit #) den Block, die Labyrinthe und die Daten-Seeds. Ein voller Lauf dauert auf einem Rechner mit
einem Kern rund 20 Minuten. Alle Zufallszahlen sind SplitMix64 (rw_rng)."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # vor dem ersten numpy-Import
    os.environ[_k] = "1"

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import dqo_auswahl as A  # noqa: E402
import dqo_daten as Dn  # noqa: E402
import dqo_verfahren as V  # noqa: E402
import dqo_welt as W  # noqa: E402
import rw_logdaten as L  # noqa: E402
import rw_rng as rng  # noqa: E402

ORDNER = Path(__file__).resolve().parent / "messdaten"
BREIT_N = (2000, 10000)
BAND_VERSAETZE = (1, 11, 23, 31, 41)
BAND_LAGEN = (("zufall", Dn.N_STUFEN), ("schlecht0.25", Dn.N_STUFEN), ("exp0.2", (50000,)))
EPS0_LAGEN = ("schlecht0.25", "fehl0.15")
BELOHNUNG_LAGEN = ("zufall", "exp0.2", "mix0.5", "schlecht0.25")
ZUFALL_N = (500, 5000, 50000)
ZUFALLSPOLITIKEN = 20


def fmt(x) -> str:
    if isinstance(x, (int, np.integer, str)):
        return str(x)
    return f"{float(x):.6f}"


def schreibe(name: str, kopf, zeilen, kommentar, ordner: Path = ORDNER):
    ordner.mkdir(parents=True, exist_ok=True)
    text = [f"# {k}" for k in kommentar] + [",".join(kopf)] + [",".join(fmt(v) for v in z) for z in zeilen]
    (ordner / name).write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- Bausteine je Labyrinth (auch die Tests rechnen damit nach)

def zeilen_gitter(lab: int, ziehungen=(1, 2), lagen=Dn.LAGEN, stufen=Dn.N_STUFEN):
    """(ziehung, lab, lage, N, geber, ret_mean, klonen, klonen_b50, bq0, bqs, restr1, pess1, pess3)."""
    inst = W.instanz(lab)
    out = []
    for z in ziehungen:
        seed = Dn.daten_seed(lab, Dn.ZIEHUNGEN[z])
        for lage in lagen:
            geber = Dn.fahrer_gap(inst, lage, seed)
            Dmax = Dn.erzeuge(inst, lage, max(stufen), seed)
            for N in stufen:
                D = L.kuerze(Dmax, N)
                g = V.gaps_fest(inst, D, seed)
                out.append((z, lab, lage, N, geber, float(V.episodenrendite(inst, D).mean())) + tuple(g[s] for s in V.SPALTEN))
    return out


KOPF_GITTER = ("ziehung", "lab", "lage", "N", "geber", "ret_mean") + V.SPALTEN


def zeilen_auswahl(lab: int, ziehungen=(1, 2), lagen=Dn.LAGEN, stufen=Dn.N_AUSWAHL):
    """(ziehung, lab, lage, N, spitze, spitze_pess, gap der 17 Verfahren). spitze: Bitmaske der gleichauf besten Bewertungen, spitze_pess: nur unter den Abzugsstufen."""
    inst = W.instanz(lab)
    out = []
    for z in ziehungen:
        seed = Dn.daten_seed(lab, Dn.ZIEHUNGEN[z])
        prio = L.prioritaet(inst, seed)
        for lage in lagen:
            Dmax = Dn.erzeuge(inst, lage, max(stufen), seed)
            for N in stufen:
                D = L.kuerze(Dmax, N)
                werte = A.bewertungen(inst, D, prio, seed)
                gaps = A.alle_gaps(inst, D, prio, seed)
                alle = A.maske(A.spitze(A.NUMMERN_ALLE, werte))
                pess = A.maske(A.spitze(A.NUMMERN_PESS, werte[list(A.NUMMERN_PESS)]))
                out.append((z, lab, lage, N, alle, pess) + tuple(gaps))
    return out


KOPF_AUSWAHL = ("ziehung", "lab", "lage", "N", "spitze", "spitze_pess") + tuple(f"g{i}" for i in range(A.ANZAHL))


# ---------------------------------------------------------------- Blöcke

def block_gitter():
    zeilen = []
    for lab in W.MESS_LABYRINTHE:
        zeilen += zeilen_gitter(lab)
    schreibe("gitter.csv", KOPF_GITTER, zeilen,
             ["python dqo_messung.py gitter", "Labyrinthe 100 bis 159 (8 x 8, p = 0,1, Belohnung A); Daten-Seed 7*lab+1 (Ziehung 1) und 7*lab+11 (Ziehung 2)",
              "gap exakt am Start; geber = gap dessen, der die Daten gefahren hat; ret_mean = mittlere abgezinste Rendite je Episode im Log"])


def block_abstimm():
    zeilen, verf = [], {}
    for lab in W.ABSTIMM_LABYRINTHE:
        inst = W.instanz(lab)
        seed = Dn.daten_seed(lab, 3)
        prio = L.prioritaet(inst, seed)
        for lage in Dn.LAGEN_GITTER:
            Dmax = Dn.erzeuge(inst, lage, max(Dn.N_STUFEN), seed)
            for N in Dn.N_STUFEN:
                D = L.kuerze(Dmax, N)
                M = L.zaehlmodell(inst, D)
                zeilen.append((lab, lage, N, float(V.episodenrendite(inst, D).mean()), inst.gap(V.klonen(inst, D, prio)), inst.gap(V.pessimismus(inst, M, prio, 3.0))))
                if N in Dn.N_AUSWAHL:
                    verf.setdefault((lage, N), []).append(A.alle_gaps(inst, D, prio, seed, M))
    komm = ["python dqo_messung.py abstimm", "Labyrinthe 2000 bis 2029 (8 x 8, p = 0,1); Daten-Seed 7*lab+3; nur die zwölf Datenarten des Gitters"]
    schreibe("abstimm.csv", ("lab", "lage", "N", "ret_mean", "klonen", "pess3"), zeilen, komm)
    mittel = [(lage, N, nr, float(np.mean([g[nr] for g in gs]))) for (lage, N), gs in verf.items() for nr in range(A.ANZAHL)]
    schreibe("abstimm_verfahren.csv", ("lage", "N", "nr", "gap_mittel"), mittel, komm + ["Mittel über die 30 Labyrinthe je Verfahren (Nummern siehe dqo_auswahl)"])


def block_auswahl():
    zeilen = []
    for lab in W.MESS_LABYRINTHE:
        zeilen += zeilen_auswahl(lab)
    schreibe("auswahl.csv", KOPF_AUSWAHL, zeilen,
             ["python dqo_messung.py auswahl", "Labyrinthe 100 bis 159; Daten-Seed 7*lab+1 (Ziehung 1) und 7*lab+11 (Ziehung 2)",
              "spitze / spitze_pess: Bitmaske der Verfahren mit gleich großem Bewertungswert (Abstand höchstens 1e-9); g0 bis g16: exakter gap auf allen Daten"])


def block_zufall():
    zeilen = []
    for lab in W.MESS_LABYRINTHE:
        inst = W.instanz(lab)
        seed = Dn.daten_seed(lab, 1)
        prio = L.prioritaet(inst, seed)
        fest = [V.zufaellige_politik(inst, j) for j in range(ZUFALLSPOLITIKEN)]
        Dmax = Dn.erzeuge(inst, "zufall", max(ZUFALL_N), seed)
        werte = [lab, V.schleifen_gap(inst), float(np.mean([inst.gap(p) for p in fest])), float(np.mean([V.p_ziel(inst, p) for p in fest])),
                 V.p_ziel(inst, inst.pistar)]
        for N in ZUFALL_N:
            D = L.kuerze(Dmax, N)
            pi = V.klonen(inst, D, prio)
            werte += [inst.gap(pi), V.p_ziel(inst, pi)]
            if N == 5000:
                werte += [inst.gap(V.pessimismus(inst, L.zaehlmodell(inst, D), prio, 3.0)), inst.gap(V.klonen_stochastisch(inst, D))]
        zeilen.append(tuple(werte))
    kopf = ("lab", "schleife", "zufallspolitik", "zufallspolitik_pziel", "pziel_optimal", "klonen500", "pziel500", "klonen5000", "pziel5000", "pess3_5000",
            "stoch5000", "klonen50000", "pziel50000")
    schreibe("zufall.csv", kopf, zeilen,
             ["python dqo_messung.py zufall", f"Labyrinthe 100 bis 159, Daten-Seed 7*lab+1, Zufallsfahrten; zufällige feste Politik: Mittel über {ZUFALLSPOLITIKEN} Schlüssel",
              "schleife = größtmöglicher gap (Ziel nie erreicht); pziel = exakte Wahrscheinlichkeit, das Ziel zu erreichen"])


def block_eps0():
    zeilen = []
    for lab in W.MESS_LABYRINTHE:
        inst = W.instanz(lab)
        seed = Dn.daten_seed(lab, 1)
        prio = L.prioritaet(inst, seed)
        for lage in EPS0_LAGEN:
            for eps in (0.0, 0.2):
                geber = Dn.fahrer_gap(inst, lage, seed, eps)
                Dmax = Dn.erzeuge(inst, lage, max(Dn.N_STUFEN), seed, eps)
                for N in Dn.N_STUFEN:
                    D = L.kuerze(Dmax, N)
                    M = L.zaehlmodell(inst, D)
                    zeilen.append((lab, lage, eps, N, geber, inst.gap(V.klonen(inst, D, prio)), inst.gap(V.pessimismus(inst, M, prio, 3.0))))
    schreibe("eps0.csv", ("lab", "lage", "eps", "N", "geber", "klonen", "pess3"), zeilen,
             ["python dqo_messung.py eps0", "Labyrinthe 100 bis 159, Daten-Seed 7*lab+1; fester Fehler ohne (eps = 0) und mit (eps = 0,2) Rauschen"])


def block_band():
    zeilen = []
    for off in BAND_VERSAETZE:
        for lab in W.MESS_LABYRINTHE:
            inst = W.instanz(lab)
            seed = Dn.daten_seed(lab, off)
            prio = L.prioritaet(inst, seed)
            for lage, stufen in BAND_LAGEN:
                geber = Dn.fahrer_gap(inst, lage, seed)
                Dmax = Dn.erzeuge(inst, lage, max(stufen), seed)
                for N in stufen:
                    D = L.kuerze(Dmax, N)
                    M = L.zaehlmodell(inst, D)
                    zeilen.append((off, lab, lage, N, geber, inst.gap(V.klonen(inst, D, prio)), inst.gap(V.pessimismus(inst, M, prio, 3.0)),
                                   inst.gap(V.batch_q_null(inst, M, prio))))
    schreibe("band.csv", ("versatz", "lab", "lage", "N", "geber", "klonen", "pess3", "bq0"), zeilen,
             ["python dqo_messung.py band", "Labyrinthe 100 bis 159; fünf Datenziehungen (Daten-Seed 7*lab + versatz)"])


def block_belohnung():
    zeilen = []
    for name, bel in (("A", None), ("B", L.BELOHNUNG_B)):
        for lab in W.MESS_LABYRINTHE:
            inst = W.instanz(lab, bel)
            seed = Dn.daten_seed(lab, 1)
            prio = L.prioritaet(inst, seed)
            for lage in BELOHNUNG_LAGEN:
                Dmax = Dn.erzeuge(inst, lage, max(BREIT_N), seed)
                for N in BREIT_N:
                    D = L.kuerze(Dmax, N)
                    M = L.zaehlmodell(inst, D)
                    zeilen.append((name, lab, lage, N, inst.gap(V.klonen(inst, D, prio)), inst.gap(V.beschraenkung(inst, M, prio, 1)),
                                   inst.gap(V.pessimismus(inst, M, prio, 3.0))))
    schreibe("belohnung.csv", ("bel", "lab", "lage", "N", "klonen", "restr1", "pess3"), zeilen,
             ["python dqo_messung.py belohnung", "Labyrinthe 100 bis 159, Daten-Seed 7*lab+1; A: Schritt -1, Ziel +10; B: Schritt 0, Ziel +10 (gleiche Wege)"])


def block_breit():
    zeilen = []
    for i in range(W.BREIT_ANZAHL):
        inst = W.breit_instanz(i)
        seed = 1500 + i
        prio = L.prioritaet(inst, seed)
        for lage in Dn.LAGEN_GITTER:
            Dmax = Dn.erzeuge(inst, lage, max(BREIT_N), seed)
            for N in BREIT_N:
                D = L.kuerze(Dmax, N)
                M = L.zaehlmodell(inst, D)
                zeilen.append((i, inst.zeilen, inst.p, lage, N, inst.gap(V.klonen(inst, D, prio)), inst.gap(V.pessimismus(inst, M, prio, 3.0))))
    schreibe("breit.csv", ("nr", "zeilen", "p", "lage", "N", "klonen", "pess3"), zeilen,
             ["python dqo_messung.py breit", "breites Raster: 60 Aufgaben mit 6 bis 12 Zeilen, Rutschen 0 bis 0,2, Labyrinth- und Daten-Seed 1500 + nr"])


def zeile_unbelegt(lab: int, bel: str, lage: str, N: int, verfahren: str):
    """(bel, lab, lage, N, verfahren, betroffen, felder, beobachtet, gap, gap_hart): wie oft wählt das Verfahren in einem beobachteten Feld eine nie gesehene Richtung?

    betroffen: 1, wenn das in mindestens einem Feld so ist; felder: Zahl dieser Felder; beobachtet: Felder (ohne Ziel) mit mindestens einem Beleg.
    gap_hart: dieselben Q-Werte, aber in beobachteten Feldern nur unter den gesehenen Richtungen gewählt (nicht neu geplant)."""
    inst = W.instanz(lab) if bel == "A" else W.instanz_b(lab)
    seed = Dn.daten_seed(lab, 1)
    D = Dn.erzeuge(inst, lage, N, seed)
    M = L.zaehlmodell(inst, D)
    prio = L.prioritaet(inst, seed)
    if verfahren == "pess3":
        pi, _, Q = L.plane(inst, M, prio, 1, 3.0, "falle")
    elif verfahren == "restr1":
        pi, _, Q = L.plane(inst, M, prio, 1, 0.0, "falle")
    else:
        pi, _, Q = L.plane(inst, M, prio, 1, 0.0, "opt0")
    gesehen = M["n"] >= 1
    beob = gesehen.any(axis=1) & inst.nz
    nie = beob & ~gesehen[np.arange(inst.S), pi]
    hart = np.where(beob, L.politik_aus_q(np.where(gesehen, Q, -np.inf), prio), pi)
    return (bel, lab, lage, N, verfahren, int(nie.any()), int(nie.sum()), int(beob.sum()), inst.gap(pi), inst.gap(hart))


UNBELEGT_FAELLE = tuple(("A", lage, N, v) for lage, N in (("zufall", 500), ("zufall", 2000), ("schlecht0.25", 500), ("schlecht0.4", 500), ("schlecht0.4", 2000),
                                                           ("exp0.2", 500)) for v in ("pess3", "restr1", "bq0")) + (
    ("B", "zufall", 2000, "pess3"), ("B", "schlecht0.25", 2000, "pess3"))
KOPF_UNBELEGT = ("bel", "lab", "lage", "N", "verfahren", "betroffen", "felder", "beobachtet", "gap", "gap_hart")


def block_unbelegt():
    zeilen = [zeile_unbelegt(lab, *fall) for fall in UNBELEGT_FAELLE for lab in W.MESS_LABYRINTHE]
    schreibe("unbelegt.csv", KOPF_UNBELEGT, zeilen,
             ["python dqo_messung.py unbelegt", "Labyrinthe 100 bis 159, Daten-Seed 7*lab+1; A: Schritt -1, B: Schritt 0",
              "felder: beobachtete Felder, in denen eine nie gesehene Richtung gewählt wird; gap_hart: dieselben Q-Werte, gewählt nur unter gesehenen Richtungen"])
    fest = []
    for q in Dn.SCHLECHT_STUFEN:
        for lab in W.MESS_LABYRINTHE:
            inst = W.instanz(lab)
            seed = Dn.daten_seed(lab, 1)
            a = np.arange(inst.S)
            gewuerfelt = (rng.uniform(seed, L.STROM_FEHL_AKT, 0, a) < q) & inst.nz
            richtung = rng.ganzzahl(seed, L.STROM_FEHL_AKT, 1, a, 4)
            fest.append((q, lab, int(gewuerfelt.sum()), int((gewuerfelt & ~inst.opt[a, richtung]).sum()), int(inst.nz.sum())))
    schreibe("fest.csv", ("q", "lab", "fest", "falsch", "felder"), fest,
             ["python dqo_messung.py unbelegt", "Experte mit festen Fehlern: Felder mit fest gewürfelter Richtung und davon die nicht optimalen (Daten-Seed 7*lab+1)"])


BLOECKE = dict(gitter=block_gitter, abstimm=block_abstimm, auswahl=block_auswahl, zufall=block_zufall, eps0=block_eps0, band=block_band,
               belohnung=block_belohnung, breit=block_breit, unbelegt=block_unbelegt)


def main(namen):
    namen = namen or list(BLOECKE)
    for n in namen:
        t0 = time.time()
        BLOECKE[n]()
        print(f"{n}: fertig in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

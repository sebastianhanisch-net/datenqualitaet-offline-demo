"""Die Rechnung von Hand: ein Gang mit vier Feldern (Zustände 0, 1, 2; Ziel 3), ohne Rutschen, Schritt -1, Ziel +10, gamma = 0,9.

Der Log ist eine einzige Fahrt mit elf Übergängen: viermal vor und zurück zwischen den Feldern 0 und 1, dann bis ins Ziel. Die Aktionen sind 0 Nord, 1 Ost, 2 Süd, 3 West."""

from functools import lru_cache

import numpy as np

import dqo_verfahren as V
import rw_logdaten as L
from rw_loeser import bewerte
from rw_welt import Belohnung, baue_welt

GAMMA = 0.9
FOLGE = [(0, 1, 1), (1, 3, 0)] * 4 + [(0, 1, 1), (1, 1, 2), (2, 1, 3)]       # (Feld, Aktion, Folgefeld)
PRIORITAETS_SEED = 5


def instanz(faktor: float = 1.0):
    """Die Gang-Aufgabe; `faktor` streckt alle Belohnungen."""
    welt = baue_welt(np.zeros((1, 4), dtype=bool), p=0.0)
    return L.Inst(welt=welt, bel=Belohnung(gamma=GAMMA).skaliert(faktor))


def logdaten(inst, folge=None):
    """Die Fahrt (oder eine andere Folge) als Datensatz im Format des Kerns (eine Episode)."""
    folge = FOLGE if folge is None else folge
    s = np.array([[x[0] for x in folge]])
    a = np.array([[x[1] for x in folge]])
    s2 = np.array([[x[2] for x in folge]])
    r = np.array([[inst.Rtab[x[0], x[1]] for x in folge]])          # ohne Rutschen: tatsächliche Richtung = Aktion
    return dict(s=s, a=a, s2=s2, r=r, v=np.ones_like(s, dtype=bool), N=len(folge))


@lru_cache(maxsize=1)
def rechnung() -> dict:
    """Die Zahlen der Handrechnung aus demselben Kern, der die Messung rechnet."""
    inst = instanz()
    D = logdaten(inst)
    M = L.zaehlmodell(inst, D)
    prio = L.prioritaet(inst, PRIORITAETS_SEED)
    pk = V.klonen(inst, D, prio)
    pp, _, Qp = L.plane(inst, M, prio, 1, 1.0, "falle")
    pb, _, Qb = L.plane(inst, M, prio, 1, 0.0, "schleife")
    start = inst.welt.start
    return dict(n=M["n"], vstar=[float(inst.vstar_vec[i]) for i in range(3)], vzufall=inst.vzufall, spanne=inst.spanne, vmin=inst.vmin,
                klonen=[int(x) for x in pk[:3]], wert_klonen=float(bewerte(inst.welt, inst.bel, pk)[start]), gap_klonen=inst.gap(pk),
                pess=[int(x) for x in pp[:3]], q_pess={k: float(Qp[k]) for k in ((2, 1), (1, 1), (0, 1), (1, 3))}, gap_pess=inst.gap(pp),
                q_bq={k: float(Qb[k]) for k in ((1, 1), (1, 3))}, gap_bq=inst.gap(pb))

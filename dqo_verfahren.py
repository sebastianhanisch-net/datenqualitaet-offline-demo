"""Die festen Verfahren: nachmachen (Klonen), planen ohne Abzug, vorsichtig die Belohnung lesen (Pessimismus) und die Vergleichsverfahren.

Pessimismus ist hier der Zählabzug: jedes belegte Paar bekommt c / Wurzel(n) von der Belohnung abgezogen (n = Zahl der Belege), ein nie belegtes Paar wird mit dem
schlechtesten möglichen Wert V_min = -1 / (1 - gamma) = -100 bewertet (nicht CQL). Ausgeschlossen ist es damit nicht: belegte Paare können durch den Abzug unter V_min
liegen. Gleichstände innerhalb eines Verfahrens entscheidet die feste Zufallspriorität des Kerns, nie die Reihenfolge der Richtungen."""

import numpy as np

import rw_logdaten as L
import rw_rng as rng
from rw_loeser import absorption

C_FEST = 3.0                 # fester Abzug der Seite (auf anderen Labyrinthen mit der Lösung gewählt)
STROM_BESTE = 36             # Gleichstand gleich hoher Renditen beim Klonen der besten Hälfte
ZUFALLSPOLITIKEN_SCHLUESSEL = 9000
SPALTEN = ("klonen", "klonen_b50", "bq0", "bqs", "restr1", "pess1", "pess3")


def klonen(inst, D, prio):
    """Häufigste Aktion je Zustand; Gleichstände und nie gesehene Zustände nach der festen Priorität."""
    return L.klonen(inst, D, prio)


def klonen_stochastisch(inst, D):
    return L.klonen_stoch(inst, D)


def episodenrendite(inst, D):
    """Abgezinster Ertrag je Episode."""
    disc = inst.gamma ** np.arange(D["r"].shape[1])
    return (D["r"] * disc[None, :]).sum(axis=1)


def beste_episoden(inst, D, anteil: float, seed: int):
    """Nummern der besten Episoden nach Rendite (Anteil in (0, 1]); gleiche Renditen nach eigenem Zufallsschlüssel."""
    G = episodenrendite(inst, D)
    E = len(G)
    k = max(1, int(np.ceil(anteil * E)))
    jit = rng.uniform(seed, STROM_BESTE, 0, np.arange(E))
    return np.sort(np.lexsort((jit, -G))[:k])


def klonen_beste_haelfte(inst, D, prio, seed: int):
    """Klonen nur aus der besseren Hälfte der Episoden (braucht die Renditen, ist also kein reines Klonen mehr)."""
    return L.klonen(inst, D, prio, beste_episoden(inst, D, 0.5, seed))


def pessimismus(inst, M, prio, c: float = C_FEST):
    return L.plane(inst, M, prio, 1, float(c), "falle")[0]


def beschraenkung(inst, M, prio, tau: int = 1):
    """Paare mit weniger als tau Belegen zählen mit V_min (ohne Abzug); ausgeschlossen sind sie nicht, bei Gleichstand mit V_min kann eines gewählt werden."""
    return L.plane(inst, M, prio, int(tau), 0.0, "falle")[0]


def batch_q_null(inst, M, prio):
    """Batch-Q mit Startwert 0 für nie belegte Paare."""
    return L.plane(inst, M, prio, 1, 0.0, "opt0")[0]


def batch_q_schleife(inst, M, prio):
    """Batch-Q, nie belegte Paare bleiben stehen (Schrittbelohnung, Wert -100)."""
    return L.plane(inst, M, prio, 1, 0.0, "schleife")[0]


def zufaellige_politik(inst, j: int):
    """Eine zufällig gezogene feste Politik (Schlüssel j)."""
    return L.prioritaet(inst, ZUFALLSPOLITIKEN_SCHLUESSEL + int(j)).argmax(axis=1)


def p_ziel(inst, pi) -> float:
    """Exakte Wahrscheinlichkeit, vom Start aus das Ziel zu erreichen."""
    return float(absorption(inst.welt, pi)[inst.welt.start])


def schleifen_gap(inst) -> float:
    """Größtmöglicher gap: die Politik erreicht das Ziel nie (Wert -100)."""
    return float((inst.vstar - inst.vmin) / inst.spanne)


def gaps_fest(inst, D, seed: int) -> dict:
    """gap aller festen Verfahren (SPALTEN) auf einem Datensatz; `seed` ist der Daten-Seed (Priorität und Gleichstände)."""
    prio = L.prioritaet(inst, seed)
    M = L.zaehlmodell(inst, D)
    return dict(klonen=inst.gap(klonen(inst, D, prio)),
                klonen_b50=inst.gap(klonen_beste_haelfte(inst, D, prio, seed)),
                bq0=inst.gap(batch_q_null(inst, M, prio)),
                bqs=inst.gap(batch_q_schleife(inst, M, prio)),
                restr1=inst.gap(beschraenkung(inst, M, prio, 1)),
                pess1=inst.gap(pessimismus(inst, M, prio, 1.0)),
                pess3=inst.gap(pessimismus(inst, M, prio, 3.0)))

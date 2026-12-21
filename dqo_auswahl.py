"""Die Daten selbst wählen lassen: 17 Verfahren, Kreuzprüfung auf zwei Episodenhälften und die Gleichstandsregel der Wahl.

Kreuzprüfung: jede Hälfte (gerade bzw. ungerade Episodennummern) lernt einmal jedes Verfahren; die jeweils andere Hälfte bewertet die gelernte Politik mit
Fitted Q Evaluation im Zählmodell (nie belegte Paare bleiben stehen, Wert -100). Gewertet wird der Mittelwert beider Richtungen am Start. Danach wird das gewählte Verfahren
auf allen Daten neu gelernt. Alle Verfahren im Abstand höchstens 1e-9 vom größten Bewertungswert bilden die Spitzenmenge; daraus wählt ein fester Zufallsschlüssel."""

import numpy as np

import dqo_verfahren as V
import rw_logdaten as L
import rw_rng as rng

# Feste Nummern der 17 Verfahren (Kennung, keine Rangfolge)
VERFAHREN = (("pess", 0.03), ("pess", 0.1), ("pess", 0.3), ("pess", 1.0), ("pess", 3.0), ("pess", 10.0), ("pess", 30.0),
             ("restr", 1), ("restr", 2), ("restr", 3), ("restr", 5), ("restr", 10), ("restr", 20),
             ("klonen",), ("klonen_b50",), ("bqs",), ("bq0",))
VERFAHREN_NAMEN = ("Pess0.03", "Pess0.1", "Pess0.3", "Pess1", "Pess3", "Pess10", "Pess30", "Restr1", "Restr2", "Restr3", "Restr5", "Restr10", "Restr20",
                   "Klonen", "KlonenB50", "BQs", "BQ0")
ANZAHL = len(VERFAHREN)
NR_FEST = 4                   # Pessimismus c = 3
NR_KLONEN = 13
NR_GESEHEN = 15               # Batch-Q mit Schleife ("planen ohne Abzug": eine nie gesehene Richtung lässt den Roboter stehen)
NUMMERN_ALLE = tuple(range(ANZAHL))
NUMMERN_PESS = tuple(range(7))
STROM_AUSWAHL = 53            # Strom der Gleichstandsschlüssel
N_SCHLUESSEL = 50             # Schlüsselziehungen z = 0 bis 49
TOL_WAHL = 1e-9


def politik(inst, D, M, prio, nr: int, seed: int):
    """Die Politik des Verfahrens Nummer `nr` auf dem Datensatz D (Zählmodell M)."""
    typ, *p = VERFAHREN[nr]
    if typ == "pess":
        return V.pessimismus(inst, M, prio, p[0])
    if typ == "restr":
        return V.beschraenkung(inst, M, prio, p[0])
    if typ == "klonen":
        return V.klonen(inst, D, prio)
    if typ == "klonen_b50":
        return V.klonen_beste_haelfte(inst, D, prio, seed)
    if typ == "bqs":
        return V.batch_q_schleife(inst, M, prio)
    return V.batch_q_null(inst, M, prio)


def haelften(D):
    """[(Lernteil, Bewertungsteil), (umgekehrt)] als Datensätze: gerade und ungerade Episodennummern."""
    gerade, ungerade = L.haelfte(D, 0), L.haelfte(D, 1)
    return [(gerade, ungerade), (ungerade, gerade)]


def bewertung_start(inst, M_bewertung, pi) -> float:
    """Wert am Start der Politik pi im Zählmodell der Bewertungshälfte (Fitted Q Evaluation, unendlicher Horizont, exakt)."""
    V_, _ = L.fqe(inst, M_bewertung, pi, "schleife")
    return float(V_[inst.welt.start])


def bewertungen(inst, D, prio, seed: int, nummern=NUMMERN_ALLE):
    """Bewertungswert (Mittel beider Richtungen) je Verfahren; NaN für nicht verlangte Nummern."""
    out = np.full(ANZAHL, np.nan)
    teile = []
    for lern, pruef in haelften(D):
        teile.append((lern, L.zaehlmodell(inst, lern), L.zaehlmodell(inst, pruef)))
    for nr in nummern:
        werte = [bewertung_start(inst, Mp, politik(inst, lern, Ml, prio, nr, seed)) for lern, Ml, Mp in teile]
        out[nr] = (werte[0] + werte[1]) / 2.0
    return out


def alle_gaps(inst, D, prio, seed: int, M=None):
    """Exakter gap jedes Verfahrens, gelernt auf allen Daten (braucht die Lösung, offline nicht möglich)."""
    M = L.zaehlmodell(inst, D) if M is None else M
    return np.array([inst.gap(politik(inst, D, M, prio, nr, seed)) for nr in NUMMERN_ALLE])


def spitze(nummern, werte, tol: float = TOL_WAHL):
    """Menge der Verfahrensnummern, deren Bewertungswert höchstens tol unter dem größten liegt (Eingaben in beliebiger Reihenfolge)."""
    nummern = list(nummern)
    werte = np.asarray(werte, dtype=float)
    top = werte.max()
    return frozenset(int(n) for n, w in zip(nummern, werte) if w >= top - tol)


def maske(menge) -> int:
    return sum(1 << int(n) for n in menge)


def aus_maske(m: int):
    return frozenset(n for n in NUMMERN_ALLE if (m >> n) & 1)


def datensatznummer(labyrinth: int, lage: str, N: int) -> int:
    """Kennung des Datensatzes für den Schlüssel. Zwölf Datenarten: (Lab - 100) x 36 + 3 x Art + N-Nummer;
    schlecht: eigene Zählung (Lab - 100) x 9 + 3 x q-Nummer + N-Nummer (N = 500, 2 000, 10 000)."""
    from dqo_daten import LAGEN_GITTER, LAGEN_SCHLECHT, N_AUSWAHL
    n = N_AUSWAHL.index(int(N))
    if lage in LAGEN_SCHLECHT:
        return (int(labyrinth) - 100) * 9 + 3 * LAGEN_SCHLECHT.index(lage) + n
    return (int(labyrinth) - 100) * 36 + 3 * LAGEN_GITTER.index(lage) + n


def schluessel(d: int, z: int):
    """Die 17 Zufallswerte der Schlüsselziehung z für den Datensatz d, nach Verfahrensnummer."""
    return rng.uniform((1000 + int(z)) * 100000 + int(d), STROM_AUSWAHL, 0, np.arange(ANZAHL))


def schluessel_viele(nummern_d, ziehungen) -> np.ndarray:
    """(Schlüsselziehungen, Datensätze, 17) auf einmal; dieselben Werte wie `schluessel(d, z)`."""
    d = np.asarray(list(nummern_d), dtype=np.uint64)
    z = np.asarray(list(ziehungen), dtype=np.uint64)
    seeds = (np.uint64(1000) + z)[:, None] * np.uint64(100000) + d[None, :]
    roh = rng.splitmix_u64(seeds[:, :, None], rng.index(STROM_AUSWAHL, 0, np.arange(ANZAHL)))
    return (roh >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))


def waehle(menge, key) -> int:
    """Das Verfahren der Spitzenmenge mit dem größten Zufallswert (nach fester Nummer, nicht nach Listenplatz)."""
    return max(sorted(menge), key=lambda n: key[n])


def waehle_erste(menge) -> int:
    return min(menge)


def waehle_letzte(menge) -> int:
    return max(menge)

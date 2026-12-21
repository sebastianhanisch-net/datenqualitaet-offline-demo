"""Datenlagen der Seite: wer die Logdaten gefahren hat, und die Erzeugung dazu (Datenkern `rw_logdaten`).

Ein Schlüssel wie "schlecht0.25" nennt Datenart und Stärke:
  zufall          jede Richtung gleich wahrscheinlich
  expE            Experte (optimale Aktion) mit Rauschen E (mit Wahrscheinlichkeit E eine zufällige Aktion)
  mixF            je Episode eine Münze: mit Anteil F der Experte mit Rauschen 0,2, sonst Zufall
  schlechtQ       Experte, der in einem Anteil Q der Zustände eine fest gezogene zufällige Aktion nimmt (kann zufällig richtig sein), danach Rauschen 0,2
  fehlD           Experte, der in einem Anteil D der Zustände eine fest gezogene sicher falsche Aktion nimmt, danach Rauschen 0,2 (nur Bestätigung)
Daten-Seed je Labyrinth: 7 x Labyrinth + Versatz (Versatz 1 = Ziehung 1, Versatz 11 = Ziehung 2)."""

import numpy as np

import rw_logdaten as L

EPS_STANDARD = L.EPS_EXPERTE
EXPERTE_STUFEN = (0.0, 0.2, 0.5, 0.8)
MIX_STUFEN = (0.1, 0.25, 0.5, 0.75, 0.9)
SCHLECHT_STUFEN = (0.1, 0.25, 0.4)
FEHL_STUFEN = (0.15, 0.3)

# Reihenfolge des Gitters der zwölf Datenarten (sie geht in die Datensatznummer der Verfahrenswahl ein, siehe dqo_auswahl)
LAGEN_GITTER = ("zufall",) + tuple(f"exp{e:g}" for e in EXPERTE_STUFEN) + tuple(f"mix{f:g}" for f in MIX_STUFEN) + tuple(f"fehl{d:g}" for d in FEHL_STUFEN)
LAGEN_SCHLECHT = tuple(f"schlecht{q:g}" for q in SCHLECHT_STUFEN)
LAGEN = LAGEN_GITTER + LAGEN_SCHLECHT

N_STUFEN = (500, 2000, 10000, 50000)      # Übergänge; ganze Episoden, bis mindestens N erreicht sind
N_AUSWAHL = (500, 2000, 10000)            # Verfahrenswahl und Reiter 2
ZIEHUNGEN = {1: 1, 2: 11}                 # Ziehung -> Versatz des Daten-Seeds


def daten_seed(labyrinth: int, versatz: int = 1) -> int:
    return 7 * int(labyrinth) + int(versatz)


def parameter(lage: str):
    """(Datenart des Kerns, Schlüsselwörter) zum Schlüssel."""
    if lage == "zufall":
        return "zufall", {}
    for vorn, art, name in (("schlecht", "schlecht", "q"), ("fehl", "fehl", "delta"), ("exp", "experte", "eps"), ("mix", "mix", "f")):
        if lage.startswith(vorn):
            return art, {name: float(lage[len(vorn):])}
    raise ValueError(lage)


def verhalten(inst, lage: str, seed: int, eps: float = EPS_STANDARD):
    """(Liste der (S, 4)-Verhaltensmatrizen, Mischung je Episode oder None). `eps` gilt für schlecht und fehl (Rauschen über der festen Aktion)."""
    art, kw = parameter(lage)
    if art in ("schlecht", "fehl"):
        kw = dict(kw, eps=eps)
    return L.verhalten(inst, art, seed, **kw)


def erzeuge(inst, lage: str, N: int, seed: int, eps: float = EPS_STANDARD):
    """Logdaten der Lage mit mindestens N Übergängen."""
    behav, mix = verhalten(inst, lage, seed, eps)
    return L.logdaten(inst, behav, N, seed, mix=mix)


def fahrer_gap(inst, lage: str, seed: int, eps: float = EPS_STANDARD) -> float:
    """Exakter gap dessen, der die Daten gefahren hat (bei Mischung: Mittel der Werte am Start, weil je Episode eine Politik gewählt wird)."""
    behav, mix = verhalten(inst, lage, seed, eps)
    if mix is None:
        return float(inst.gap(behav[0]))
    return float(np.dot(mix, [inst.gap(b) for b in behav]))

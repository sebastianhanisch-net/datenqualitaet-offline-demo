"""Brücke zum gemeinsamen Datenkern (`rw_logdaten`): welche Aufgaben die Demo rechnet.

Lagerroboter 8 x 8, Regale etwa 22 %, Start unten links, Ziel oben rechts, Rutschen quer mit p = 0,1, Belohnung A (Schritt -1, Ziel +10, gamma = 0,99).
Belohnung B (Schritt 0, Ziel +10) ist die benannte Variante; das "breite Raster" (Zeilen 6 bis 12, Rutschen 0 bis 0,2) nur als Gegenprobe."""

import rw_logdaten as L

ZEILEN = 8
P_RUTSCHEN = 0.1
WELT_SEED_APP = 908                     # Beispielwelt der Seite (ausgesucht, keine Messung)
MESS_LABYRINTHE = tuple(range(100, 160))
ABSTIMM_LABYRINTHE = tuple(range(2000, 2030))
BREIT_ANZAHL = 60


def instanz(labyrinth: int, bel=None) -> "L.Inst":
    """Die Aufgabe zum Labyrinth-Seed `labyrinth` (8 x 8, p = 0,1) mit exakter Lösung; bel None: Belohnung A."""
    return L.Inst(ZEILEN, int(labyrinth), P_RUTSCHEN, bel)


def instanz_b(labyrinth: int) -> "L.Inst":
    return instanz(labyrinth, L.BELOHNUNG_B)


def breit_instanz(i: int) -> "L.Inst":
    """Breites Raster, Nummer i: Zeilen 6 bis 12, Rutschen 0 bis 0,2, Labyrinth-Seed 1500 + i."""
    return L.breite_instanz(int(i))


def app_instanz() -> "L.Inst":
    return instanz(WELT_SEED_APP)

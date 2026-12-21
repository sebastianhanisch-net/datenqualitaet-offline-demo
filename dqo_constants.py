"""Regler-Werte, Namen, Farben und Voreinstellungen der Seite."""

import dqo_daten as Dn

FAHRER = ("zufall", "experte", "mix", "schlecht")
FAHRER_NAMEN = {"zufall": "Zufall", "experte": "Experte mit Rauschen", "mix": "Mischung aus Experte und Zufall", "schlecht": "Experte mit Fehlern"}

# Auswahl der Reiter 2 und 3: "Wer hat gefahren?"
LABOR_LAGEN = ("zufall", "exp0.2", "exp0.8", "mix0.1", "mix0.25", "mix0.5", "schlecht0.25")
LABOR_N = Dn.N_AUSWAHL

DEFAULT_FAHRER = "schlecht"
DEFAULT_EPS = 0.2
DEFAULT_MIX = 0.5
DEFAULT_Q = 0.25
DEFAULT_R2_LAGE = "schlecht0.25"
DEFAULT_R2_N = 2000
DEFAULT_SEED = 3001                 # Daten-Seed der Beispielwelt
SEED_MIN, SEED_MAX = 1, 999999
DEFAULT_R3_LAGE = "schlecht0.25"
DEFAULT_R3_N = 500

FARBE_KLONEN = "#e8871e"
FARBE_PESS = "#1f77b4"
FARBE_FAHRER = "#7f7f7f"
FARBE_ZUFALL = "#bdbdbd"
FARBE_GESEHEN = "#8c6bb1"
FARBE_WAHL = "#2ca02c"
FARBE_BEST = "#111111"
FARBE_ROT = "#d62728"


def n_text(N: int) -> str:
    """Zahl mit Leerzeichen als Tausendertrenner."""
    return f"{int(N):,}".replace(",", " ")


def komma(x, stellen: int = 3) -> str:
    s = f"{float(x):.{stellen}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace(".", ",")


def lage_name(lage: str) -> str:
    """Lesbarer Name einer Datenlage."""
    if lage == "zufall":
        return "Zufallsfahrten"
    art, kw = Dn.parameter(lage)
    wert = list(kw.values())[0]
    if art == "experte":
        return f"Experte, Rauschen ε = {wert:g}".replace(".", ",")
    if art == "mix":
        return f"Mischung: {round(100 * wert)} % Experte, Rest Zufall"
    if art == "schlecht":
        return f"Experte mit Fehlern (q = {wert:g})".replace(".", ",")
    return f"Experte mit sicher falschen Aktionen (δ = {wert:g})".replace(".", ",")


def lage_aus_reglern(fahrer: str, eps: float, mix: float, q: float) -> str:
    """Schlüssel der Datenlage aus den Reglern von Reiter 1."""
    if fahrer == "zufall":
        return "zufall"
    if fahrer == "experte":
        return f"exp{eps:g}"
    if fahrer == "mix":
        return f"mix{mix:g}"
    return f"schlecht{q:g}"


PRESETS = {
    "Feste Fehler im Experten": {"fahrer": "schlecht", "eps": DEFAULT_EPS, "mix": DEFAULT_MIX, "q": 0.25, "lage": "schlecht0.25", "n": 2000, "seed": DEFAULT_SEED,
                                 "lage3": "schlecht0.25", "n3": 500},
    "Nur Zufallsfahrten": {"fahrer": "zufall", "eps": DEFAULT_EPS, "mix": DEFAULT_MIX, "q": DEFAULT_Q, "lage": "zufall", "n": 2000, "seed": DEFAULT_SEED,
                           "lage3": "zufall", "n3": 2000},
    "Experte mit viel Rauschen": {"fahrer": "experte", "eps": 0.8, "mix": DEFAULT_MIX, "q": DEFAULT_Q, "lage": "exp0.8", "n": 2000, "seed": DEFAULT_SEED,
                                  "lage3": "exp0.8", "n3": 500},
    "Ein Viertel Experte": {"fahrer": "mix", "eps": DEFAULT_EPS, "mix": 0.25, "q": DEFAULT_Q, "lage": "mix0.25", "n": 2000, "seed": DEFAULT_SEED,
                            "lage3": "mix0.25", "n3": 500},
}
PRESET_HELP = {
    "Feste Fehler im Experten": "Der Fahrer hat in etwa einem Viertel der Felder eine feste, meist falsche Richtung, die er fast immer nimmt (Voreinstellung).",
    "Nur Zufallsfahrten": "Die Logdaten stammen von einem Fahrer, der jede Richtung würfelt.",
    "Experte mit viel Rauschen": "Der Fahrer fährt meist zufällig (ε = 0,8), sonst richtig.",
    "Ein Viertel Experte": "Jede Fahrt stammt mit 25 % Wahrscheinlichkeit vom Experten, sonst vom Zufall.",
}

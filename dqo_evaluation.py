"""Auswertung: die vorgerechneten CSV-Dateien lesen und zusammenfassen, die Urteile der Seite und die Live-Rechnung von Reiter 2.

Mittelwerte sind Mittel über die 60 Labyrinthe (100 bis 159), "±" ist ihr Standardfehler. "besser / gleich / schlechter" zählt Labyrinthe mit einem Band von 0,01."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import dqo_auswahl as A
import dqo_constants as C
import dqo_daten as Dn
import dqo_verfahren as V
import dqo_welt as W
import rw_logdaten as L

ORDNER = Path(__file__).resolve().parent / "messdaten"
BAND = 0.01
TEXTSPALTEN = ("lage", "bel", "verfahren")
REGELN = ("zufaellig", "erste", "letzte")    # Gleichstandsregeln, die ohne die Lösung auskommen


@lru_cache(maxsize=None)
def tabelle(name: str) -> dict:
    """CSV -> {Spalte: numpy-Feld}; Zeilen mit # sind Kommentar."""
    zeilen = [z for z in (ORDNER / name).read_text(encoding="utf-8").splitlines() if z and not z.startswith("#")]
    kopf = zeilen[0].split(",")
    spalten = list(zip(*(z.split(",") for z in zeilen[1:])))
    out = {}
    for k, werte in zip(kopf, spalten):
        out[k] = np.array(werte) if k in TEXTSPALTEN else np.array([float(v) for v in werte])
    return out


def waehle_zeilen(name: str, **filt) -> dict:
    """Zeilen der Tabelle, die alle Bedingungen erfüllen (Zahlen auf 1e-9 gleich)."""
    t = tabelle(name)
    m = np.ones(len(next(iter(t.values()))), dtype=bool)
    for k, v in filt.items():
        m &= (t[k] == v) if isinstance(v, str) else (np.abs(t[k] - v) < 1e-9)
    return {k: a[m] for k, a in t.items()}


def mittel(x) -> float:
    return float(np.mean(x))


def se(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def zaehlung(a, b, band: float = BAND):
    """(Zahl der Labyrinthe mit a kleiner als b, gleich, größer) mit Band; bei gap ist kleiner besser."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return int((d < -band).sum()), int((np.abs(d) <= band).sum()), int((d > band).sum())


# ---------------------------------------------------------------- Gitter (Reiter 1)

def gitter(lage: str, N: int, spalte: str, ziehung: int = 1):
    """Werte je Labyrinth (100 bis 159) für eine Datenlage, Datenmenge und Spalte aus gitter.csv."""
    z = waehle_zeilen("gitter.csv", lage=lage, N=N, ziehung=ziehung)
    return z[spalte][np.argsort(z["lab"])]


@lru_cache(maxsize=None)
def kurve(lage: str, ziehung: int = 1) -> dict:
    """Für die N-Stufen: Mittel und Standardfehler von Klonen und Pess3 und der gap des Fahrers."""
    out = dict(N=list(Dn.N_STUFEN), klonen=[], klonen_se=[], pess=[], pess_se=[], fahrer=[], besser=[])
    for N in Dn.N_STUFEN:
        k, p, g = gitter(lage, N, "klonen", ziehung), gitter(lage, N, "pess3", ziehung), gitter(lage, N, "geber", ziehung)
        out["klonen"].append(mittel(k))
        out["klonen_se"].append(se(k))
        out["pess"].append(mittel(p))
        out["pess_se"].append(se(p))
        out["fahrer"].append(mittel(g))
        out["besser"].append(zaehlung(p, k))         # (Pessimismus besser, gleich, schlechter)
    return out


# ---------------------------------------------------------------- Verfahrenswahl (Reiter 3)

@lru_cache(maxsize=None)
def auswahl(lage: str, N: int, ziehung: int) -> dict:
    """Die 60 Datensätze einer Datenlage, Datenmenge und Ziehung: Labyrinthe, gap der 17 Verfahren (60, 17), Spitzenmengen."""
    z = waehle_zeilen("auswahl.csv", lage=lage, N=N, ziehung=ziehung)
    o = np.argsort(z["lab"])
    G = np.stack([z[f"g{i}"][o] for i in range(A.ANZAHL)], axis=1)
    return dict(lab=z["lab"][o].astype(int), g=G, spitze=z["spitze"][o].astype(np.int64), spitze_pess=z["spitze_pess"][o].astype(np.int64))


@lru_cache(maxsize=None)
def schluessel_tabelle(lage: str, N: int) -> np.ndarray:
    """(50, 60, 17): die Zufallswerte je Schlüsselziehung und Datensatz (gleich für beide Datenziehungen)."""
    return A.schluessel_viele([A.datensatznummer(lab, lage, N) for lab in W.MESS_LABYRINTHE], range(A.N_SCHLUESSEL))


@lru_cache(maxsize=None)
def kreuz_gaps(lage: str, N: int, ziehung: int, spalte: str = "spitze") -> np.ndarray:
    """(50, 60): gap der gewählten Politik je Schlüsselziehung und Labyrinth (Zufallsschlüssel bei Gleichstand); spalte "spitze_pess": nur Abzugsstufen."""
    a = auswahl(lage, N, ziehung)
    key = schluessel_tabelle(lage, N)
    m = a[spalte]
    in_spitze = ((m[:, None] >> np.arange(A.ANZAHL)) & 1).astype(bool)
    wahl = np.where(in_spitze[None], key, -1.0).argmax(axis=2)
    return a["g"][np.arange(len(m))[None, :], wahl]


def regel_gaps(lage: str, N: int, ziehung: int, regel: str) -> np.ndarray:
    """gap je Labyrinth unter einer anderen Gleichstandsregel: erste, letzte, beste, schlechteste (die letzten beiden brauchen die Lösung)."""
    a = auswahl(lage, N, ziehung)
    m = ((a["spitze"][:, None] >> np.arange(A.ANZAHL)) & 1).astype(bool)
    n = len(a["spitze"])
    if regel == "erste":
        return a["g"][np.arange(n), m.argmax(axis=1)]
    if regel == "letzte":
        return a["g"][np.arange(n), A.ANZAHL - 1 - m[:, ::-1].argmax(axis=1)]
    if regel == "beste":
        return np.where(m, a["g"], np.inf).min(axis=1)
    if regel == "schlechteste":
        return np.where(m, a["g"], -np.inf).max(axis=1)
    raise ValueError(regel)


def alle_gleich(lage: str, N: int) -> int:
    """Zahl der Datensätze (60 Labyrinthe x 2 Ziehungen), in denen alle 17 Verfahren gleich bewertet werden."""
    voll = (1 << A.ANZAHL) - 1
    return sum(int((auswahl(lage, N, z)["spitze"] == voll).sum()) for z in Dn.ZIEHUNGEN)


@lru_cache(maxsize=None)
def reiter3(lage: str, N: int) -> dict:
    """Die Balken von Reiter 3: Mittel beider Datenziehungen über die 60 Labyrinthe; Kreuzprüfung mit Spannweite über die 2 x 50 Schlüsselmittel.

    kp: Gleichstände gewürfelt; erste / letzte: bei Gleichstand das erste bzw. letzte Verfahren der Liste; gleich: Datensätze mit 17-fachem Gleichstand."""
    je = {}
    kp_mittel = []
    for z in Dn.ZIEHUNGEN:
        a = auswahl(lage, N, z)
        je[z] = dict(best=mittel(a["g"].min(axis=1)), fest=mittel(a["g"][:, A.NR_FEST]), gesehen=mittel(a["g"][:, A.NR_GESEHEN]),
                     klonen=mittel(a["g"][:, A.NR_KLONEN]), kp=mittel(kreuz_gaps(lage, N, z)),
                     erste=mittel(regel_gaps(lage, N, z, "erste")), letzte=mittel(regel_gaps(lage, N, z, "letzte")))
        kp_mittel.append(kreuz_gaps(lage, N, z).mean(axis=1))
    alle = np.concatenate(kp_mittel)
    out = {k: float(np.mean([je[z][k] for z in je])) for k in ("best", "fest", "gesehen", "klonen", "erste", "letzte")}
    out.update(kp=float(alle.mean()), kp_min=float(alle.min()), kp_max=float(alle.max()), gleich=alle_gleich(lage, N), je=je)
    return out


# ---------------------------------------------------------------- Reiter 2 (live)

@dataclass
class Labor:
    inst: object
    D: dict
    n: np.ndarray                 # (S, 4) Belege je Zustand und Aktion
    klonen: np.ndarray            # (S,) Politik
    pess: np.ndarray
    gap_klonen: float
    gap_pess: float
    gap_fahrer: float
    seed: int
    lage: str
    N: int


def labor(lage: str, N: int, seed: int) -> Labor:
    """Eine Welt, ein Datensatz: nachmachen und vorsichtig lesen (Welt 908)."""
    inst = W.app_instanz()
    D = Dn.erzeuge(inst, lage, N, seed)
    prio = L.prioritaet(inst, seed)
    M = L.zaehlmodell(inst, D)
    pk, pp = V.klonen(inst, D, prio), V.pessimismus(inst, M, prio)
    return Labor(inst, D, M["n"], pk, pp, float(inst.gap(pk)), float(inst.gap(pp)), float(Dn.fahrer_gap(inst, lage, seed)), int(seed), lage, int(N))


def rote_felder(inst, pi) -> np.ndarray:
    """Zustände (ohne Ziel), in denen pi eine nicht optimale Aktion wählt."""
    return np.flatnonzero(inst.nz & ~inst.opt[np.arange(inst.S), pi])


# ---------------------------------------------------------------- Urteile (reine Funktionen)

def verdikt_reiter1(lage: str, k: dict):
    """(Art, Text) zur Kurve einer Datenlage: Klonen gegen Pessimismus bei der kleinsten und der größten Datenmenge."""
    n_max = C.n_text(k["N"][-1])
    k0, k1, p1 = k["klonen"][0], k["klonen"][-1], k["pess"][-1]
    if all(abs(a - b) <= BAND for a, b in zip(k["klonen"], k["pess"])):
        return "success", f"Gleichauf: Nachmachen und vorsichtiges Lesen liegen bei jeder Datenmenge höchstens {C.komma(BAND, 2)} auseinander."
    if k1 <= BAND:
        return "info", (f"Nachmachen holt mit mehr Daten auf: von {C.komma(k0, 2)} bei {C.n_text(k['N'][0])} Übergängen auf {C.komma(k1, 2)} bei {n_max}. "
                        f"Die Mehrheit je Feld stimmt, es braucht nur genug Beobachtungen.")
    if p1 < k1 - BAND:
        if k["klonen"][-2] - k1 > BAND:
            return "warning", (f"Nachmachen holt mit mehr Daten auf, liegt bei {n_max} Übergängen aber noch bei {C.komma(k1, 2)}; vorsichtiges Lesen kommt "
                               f"auf {C.komma(p1, 3)}.")
        return "warning", (f"Auch bei {n_max} Übergängen liegt das Nachmachen noch bei {C.komma(k1, 2)}; vorsichtiges Lesen kommt auf {C.komma(p1, 3)}. "
                           "Die Belohnung zu lesen hilft hier, mehr Daten allein ändern am Nachmachen fast nichts (gemessen bis 50 000).")
    return "info", f"Bei {n_max} Übergängen: Nachmachen {C.komma(k1, 2)}, vorsichtiges Lesen {C.komma(p1, 3)}."


def verdikt_reiter2(gap_klonen: float, gap_pess: float):
    if gap_klonen - gap_pess > 0.05:
        return "warning", f"Mit diesem Datensatz fährt das Nachgemachte deutlich schlechter (gap {C.komma(gap_klonen, 2)} gegen {C.komma(gap_pess, 2)})."
    if gap_pess - gap_klonen > 0.05:
        return "info", f"Mit diesem Datensatz ist das Nachmachen besser (gap {C.komma(gap_klonen, 2)} gegen {C.komma(gap_pess, 2)}). Ein einzelner Datensatz ist keine Messung."
    if min(gap_klonen, gap_pess) > 0.5:
        return "warning", (f"Mit diesem Datensatz scheitern beide (gap {C.komma(gap_klonen, 2)} und {C.komma(gap_pess, 2)}). "
                           "Ein anderer Datensatz oder mehr Übergänge können anders ausgehen.")
    return "success", f"Mit diesem Datensatz liegen beide nah beieinander (gap {C.komma(gap_klonen, 2)} gegen {C.komma(gap_pess, 2)})."


GLEICHAUF = 0.002      # so klein gilt ein Abstand zwischen Wahl und festem Abzug als gleichauf


def verdikt_reiter3(r: dict):
    """Urteil, das unter allen drei Gleichstandsregeln gilt (gewürfelt, erstes, letztes Verfahren der Liste)."""
    d_fest = r["fest"] - r["best"]
    d = [r[k] - r["fest"] for k in ("kp", "erste", "letzte")]
    lo, hi = min(d), max(d)
    basis = f"Der feste Abzug liegt im Mittel {C.komma(d_fest)} hinter dem besten von 17 Verfahren."
    regeln = "ob man Gleichstände würfelt oder das erste bzw. letzte Verfahren der Liste nimmt"
    if lo > 0.01:
        return "warning", (f"{basis} Die Daten entscheiden zu lassen, ist hier schlechter als der feste Abzug, egal {regeln}: "
                           f"um {C.komma(lo)} bis {C.komma(hi)}.")
    if hi < -GLEICHAUF:
        return "success", f"{basis} Die Daten entscheiden zu lassen, ist hier besser als der feste Abzug, egal {regeln}: um {C.komma(-hi)} bis {C.komma(-lo)}."
    if max(abs(lo), abs(hi)) <= GLEICHAUF:
        return "info", f"{basis} Die Daten entscheiden zu lassen, ist praktisch gleichauf (höchstens {C.komma(GLEICHAUF)} Unterschied), egal {regeln}."
    if lo >= -GLEICHAUF:
        von, bis = C.komma(max(lo, 0.0)), C.komma(hi)
        if hi - lo <= GLEICHAUF:
            spanne = bis if von == bis else f"{von} bis {bis}"
            return "info", f"{basis} Die Daten entscheiden zu lassen, ist hier nicht besser: Es liegt um {spanne} dahinter, egal {regeln}."
        return "info", f"{basis} Die Daten entscheiden zu lassen, ist hier nicht besser. Wie weit es dahinter liegt, hängt an der Gleichstandsregel: {von} bis {bis}."
    return "info", (f"{basis} Ob die Daten hier besser oder schlechter wählen als der feste Abzug, hängt an der Gleichstandsregel "
                    f"({C.komma(lo)} bis {C.komma(hi)} Unterschied im gap).")

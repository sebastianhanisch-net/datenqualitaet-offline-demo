"""Bitgleichheit und Plattform-Festigkeit.

* Die Kern-Dateien (rw_*.py) sind unverändert (Prüfsummen über den Text mit Zeilenende LF).
* Die Datensätze entstehen ganzzahlig aus SplitMix64: Zustände und Aktionen haben feste Prüfsummen.
* 12 Vergleichszellen x 7 Verfahren und 3 Zellen x 17 Verfahren gegen fest gespeicherte Referenzwerte (tests/referenz.json) auf 1e-6."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import dqo_auswahl as A
import dqo_daten as Dn
import dqo_verfahren as V
import dqo_welt as W
import rw_logdaten as L

ROOT = Path(__file__).resolve().parent.parent
REFERENZ = json.loads((Path(__file__).resolve().parent / "referenz.json").read_text(encoding="utf-8"))

SHA256 = {
    "rw_rng.py": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186",
    "rw_welt.py": "420e5d031891e0c5cdf60fe2a36ae0497cc3e79c62c54ea7a700675324b72915",
    "rw_loeser.py": "c457b197468502a6f7df51e4fb7dd60a56e03e680c11ccb1cdc7f5927e20c696",
    "rw_logdaten.py": "52cf68301d457bb68a42cd713d9864b7327d79e8a9bbf985c730758039212cc5",
}


@pytest.mark.parametrize("datei", sorted(SHA256))
def test_kern_unveraendert(datei):
    text = (ROOT / datei).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == SHA256[datei]


def _pruefsumme(D):
    teile = (D["s"], D["a"], D["s2"], D["v"].astype(np.int64))
    return hashlib.sha256(b"".join(np.asarray(t, dtype=np.int64).tobytes() for t in teile)).hexdigest()[:16]


@pytest.mark.parametrize("zelle", REFERENZ["gitter"], ids=lambda z: f"{z['lab']}-{z['lage']}-{z['N']}")
def test_vergleichszellen_gegen_referenz(zelle):
    inst = W.instanz(zelle["lab"])
    seed = Dn.daten_seed(zelle["lab"])
    D = Dn.erzeuge(inst, zelle["lage"], zelle["N"], seed)
    g = V.gaps_fest(inst, D, seed)
    assert Dn.fahrer_gap(inst, zelle["lage"], seed) == pytest.approx(zelle["geber"], abs=1e-6)
    for s in V.SPALTEN:
        assert g[s] == pytest.approx(zelle[s], abs=1e-6), s


@pytest.mark.parametrize("zelle", REFERENZ["wahl"], ids=lambda z: f"{z['lab']}-{z['lage']}-{z['N']}")
def test_kandidaten_und_bewertungen_gegen_referenz(zelle):
    inst = W.instanz(zelle["lab"])
    seed = Dn.daten_seed(zelle["lab"])
    D = Dn.erzeuge(inst, zelle["lage"], zelle["N"], seed)
    prio = L.prioritaet(inst, seed)
    assert A.alle_gaps(inst, D, prio, seed) == pytest.approx(zelle["gaps"], abs=1e-6)
    assert A.bewertungen(inst, D, prio, seed) == pytest.approx(zelle["werte"], abs=1e-6)


def test_datensaetze_ganzzahlig_fest():
    """Zustände und Aktionen dreier Datensätze (Labyrinth 100, Datenziehung 1) haben feste Prüfsummen."""
    inst = W.instanz(100)
    ist = {lage: _pruefsumme(Dn.erzeuge(inst, lage, 2000, Dn.daten_seed(100))) for lage in ("zufall", "mix0.5", "schlecht0.25")}
    assert ist == FESTE_SUMMEN


FESTE_SUMMEN = {"zufall": "8c9c2f0cb5ef924a", "mix0.5": "17741b654137af80", "schlecht0.25": "bc9ccec5399c01ae"}

"""Gemeinsame Pfade und BLAS auf einem Thread (vor dem ersten numpy-Import)."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dqo_daten as Dn  # noqa: E402
import dqo_welt as W  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def lab100():
    return W.instanz(100)


@pytest.fixture(scope="session")
def datensatz_mix(lab100):
    """Mischung 50 %, 2 000 Übergänge, Labyrinth 100, Datenziehung 1."""
    seed = Dn.daten_seed(100)
    return Dn.erzeuge(lab100, "mix0.5", 2000, seed), seed

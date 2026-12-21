"""Texte und Quellen: Zufall nur über SplitMix64, keine internen Verweise, keine absoluten Pfade, einheitlicher Reihenname, Verweise auf die Nachbarstücke."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE = sorted(ROOT.glob("*.py"))
TEXTE = MODULE + [ROOT / "README.md"] + sorted((ROOT / "messdaten").glob("*.csv"))
EIGENE = [p for p in MODULE if not p.name.startswith("rw_")]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_kein_anderer_zufall_als_splitmix():
    for p in MODULE:
        if p.name.startswith("rw_"):
            continue
        assert "default_rng" not in p.read_text(encoding="utf-8"), p.name
    assert "np.random" not in "".join(p.read_text(encoding="utf-8") for p in EIGENE)


def test_keine_internen_verweise():
    verboten = re.compile(r"rl-erweiterung|PLAN-\d|BAU-\d|BAU-B|AUFTRAG-|Vormessung|\bV2\b|\bV1\b|messung_plan|FORTSCHRITT|ZUSCHNITT", re.IGNORECASE)
    for p in EIGENE + [ROOT / "README.md"] + sorted((ROOT / "messdaten").glob("*.csv")):
        treffer = verboten.findall(p.read_text(encoding="utf-8"))
        assert not treffer, (p.name, treffer)


def test_keine_absoluten_pfade():
    muster = re.compile(r"[A-Za-z]:\\|/c/Users|/home/|Users[\\/]sebas")
    for p in TEXTE + sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "tests").glob("*.json")):
        if p.name == "test_dqo_quellen.py":
            continue
        assert not muster.search(p.read_text(encoding="utf-8")), p.name


def test_reihenname_und_nachbarstuecke():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for text in (README, app):
        assert "Offline-Reinforcement-Learning" in text
        for repo in ("logdaten-lernen-demo", "abdeckungsluecke-demo", "pessimismus-offline-demo", "politik-ohne-test-demo", "verhaltensklonen-demo"):
            assert repo in text, repo
    assert "Teil der Reihe „Offline-Reinforcement-Learning“" in README


def test_readme_hat_die_abschnitte():
    for t in ("## Warum dieses Problem", "## Modell", "## Methodik", "## Befunde", "## Ehrliche Grenzen", "## Quellen", "## Verifikation", "## Dateistruktur",
              "## Bewusst nicht umgesetzt", "## Lokal ausführen", "## Tests ausführen"):
        assert t in README, t


def test_umlaute_statt_ersatzschreibung():
    """Keine Ersatzschreibungen in Anzeigetexten (Stichprobe häufiger Wörter)."""
    for p in (ROOT / "app.py", ROOT / "README.md", ROOT / "dqo_constants.py", ROOT / "dqo_evaluation.py"):
        text = p.read_text(encoding="utf-8").replace("ueber-mich.html", "")     # Adresse der Website
        assert not re.search(r"\b(fuer|ueber|koennen|waehlt|groesser|Zustaende|Uebergaenge)\b", text), p.name

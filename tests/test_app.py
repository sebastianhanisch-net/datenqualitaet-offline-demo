"""Smoke-Test über Streamlits AppTest: Standard, jeder Regler an Minimum und Maximum, jede Datenlage, die Urteile."""

import os
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import dqo_constants as C
import dqo_daten as Dn
import dqo_evaluation as Ev
import dqo_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_die_seite_zeigt_alle_abschnitte():
    at = _app()
    assert at.title[0].value == "🤖 Kopieren oder die Belohnung lesen?"
    labels = [e.label for e in at.expander]
    for t in ("So ist die Demo aufgebaut", "So funktioniert Nachmachen und vorsichtiges Lesen", "🧮 Rechnen von Hand", "🔬 Fachteil: Nachweise und Gegenproben",
              "📐 Mathematische Formulierung"):
        assert t in labels, t
    assert "🚧 Wo die Annahmen enden" in [s.value for s in at.subheader]
    assert [t.label for t in at.tabs] == ["Kopieren oder die Belohnung lesen?", "Wo geht das Nachmachen schief?", "Können die Daten das selbst entscheiden?"]
    assert len(at.metric) == 3
    assert len(at.success) + len(at.info) + len(at.warning) >= 3
    assert len(at.dataframe) >= 4


@pytest.mark.parametrize("fahrer,slider,werte", [("zufall", None, ()), ("experte", "r1_eps", (0.0, 0.8)), ("mix", "r1_mix", (0.1, 0.9)), ("schlecht", "r1_q", (0.1, 0.4))])
def test_reiter_1_jeder_fahrer_und_die_regler_an_den_raendern(fahrer, slider, werte):
    at = _app()
    at.selectbox(key="r1_fahrer").set_value(fahrer).run()
    assert not at.exception
    if slider is None:
        assert not at.get("select_slider")
    for w in werte:
        at.select_slider(key=slider).set_value(w).run()
        assert not at.exception


@pytest.mark.parametrize("lage", C.LABOR_LAGEN)
def test_reiter_2_und_3_jede_datenlage(lage):
    at = _app()
    at.selectbox(key="r2_lage").set_value(lage).run()
    at.radio(key="r2_n").set_value(C.LABOR_N[0]).run()
    at.selectbox(key="r3_lage").set_value(lage).run()
    at.radio(key="r3_n").set_value(C.LABOR_N[-1]).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert len(at.metric) == 3


def test_seed_an_den_raendern_und_laufzeit_der_live_rechnung():
    at = _app()
    for s in (C.SEED_MIN, C.SEED_MAX):
        at.number_input(key="r2_seed").set_value(s).run()
        assert not at.exception
    t = time.time()
    Ev.labor("zufall", 10000, 12345)
    assert time.time() - t < 10.0


def test_die_voreinstellung_zeigt_den_unterschied():
    lab = Ev.labor(C.DEFAULT_R2_LAGE, C.DEFAULT_R2_N, C.DEFAULT_SEED)
    assert lab.gap_klonen > lab.gap_pess + 0.2
    assert len(Ev.rote_felder(lab.inst, lab.klonen)) > len(Ev.rote_felder(lab.inst, lab.pess))


def test_urteile_folgen_den_zahlen():
    for lage in ["zufall"] + [f"exp{e:g}" for e in Dn.EXPERTE_STUFEN] + [f"mix{f:g}" for f in Dn.MIX_STUFEN] + [f"schlecht{q:g}" for q in Dn.SCHLECHT_STUFEN]:
        art, text = Ev.verdikt_reiter1(lage, Ev.kurve(lage))
        assert art in ("success", "info", "warning") and text
    assert Ev.verdikt_reiter1("zufall", Ev.kurve("zufall"))[0] == "warning"
    assert Ev.verdikt_reiter2(0.6, 0.0)[0] == "warning"
    assert Ev.verdikt_reiter2(0.0, 0.6)[0] == "info"
    assert Ev.verdikt_reiter2(0.01, 0.02)[0] == "success"
    assert Ev.verdikt_reiter2(1.05, 1.04)[0] == "warning"
    def urteil(kp, erste, letzte):
        return Ev.verdikt_reiter3(dict(fest=0.1, best=0.09, kp=kp, erste=erste, letzte=letzte))

    assert urteil(0.3, 0.2, 0.4)[0] == "warning" and "egal" in urteil(0.3, 0.2, 0.4)[1]
    assert urteil(0.3, 0.101, 0.4) == ("info", urteil(0.3, 0.101, 0.4)[1]) and "hängt an der Gleichstandsregel" in urteil(0.3, 0.101, 0.4)[1]
    assert "praktisch gleichauf" in urteil(0.101, 0.1, 0.099)[1]
    assert "besser oder schlechter" in urteil(0.3, 0.08, 0.1)[1]
    assert urteil(0.08, 0.07, 0.09)[0] == "success"


def test_ausgesuchte_voreinstellung_wird_benannt():
    at = _app()
    assert any("ausgesucht" in c.value and "Startwert" in c.value for c in at.caption)
    at.radio(key="r3_n").set_value(2000).run()
    assert not any("Dieser Startwert ist ausgesucht" in c.value for c in at.caption)

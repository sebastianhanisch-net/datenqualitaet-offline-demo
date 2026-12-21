"""Layout (DEMO-PLAYBOOK Abschnitt 2): fester Kopf, Beispiele oben in der Seitenleiste, jeder Regler steht in SETTING_SPECS, höchstens zwei Regler je Bild
(Reiter 2: zwei Regler plus Seed und Knopf), alle Diagramme mit festen Achsen."""

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

import dqo_constants as C
import dqo_evaluation as Ev
import dqo_presets as P
import dqo_visualization as Vi

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER = ("slider", "number_input", "select_slider", "selectbox", "multiselect", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beispiele_stehen_oben_in_der_seitenleiste():
    at = _app()
    assert [b.label for b in at.sidebar.button] == list(C.PRESETS)
    assert at.sidebar.header[0].value == "🎯 Schnellstart"


def test_jeder_regler_steht_in_setting_specs():
    at = _app()
    for fahrer in ("experte", "mix", "schlecht"):
        at.selectbox(key="r1_fahrer").set_value(fahrer).run()
        schluessel = {w.key for art in REGLER for w in at.get(art) if w.key}
        assert schluessel <= set(P.SETTING_SPECS), schluessel - set(P.SETTING_SPECS)


def test_hoechstens_zwei_regler_je_reiter():
    at = _app()
    erwartet = [{"r1_fahrer", "r1_q"}, {"r2_lage", "r2_n", "r2_seed"}, {"r3_lage", "r3_n"}]
    for tab, soll in zip(at.tabs, erwartet):
        ist = {w.key for art in REGLER for w in tab.get(art) if w.key}
        assert ist == soll


def test_diagramme_haben_feste_achsen():
    lab = Ev.labor("schlecht0.25", 500, 3001)
    for fig in (Vi.bild_kurve("zufall", Ev.kurve("zufall")), Vi.bild_raster(lab, lab.klonen, "a"), Vi.bild_balken(Ev.reiter3("zufall", 500))):
        d = fig.to_dict()["layout"]
        assert d["xaxis"]["fixedrange"] and d["yaxis"]["fixedrange"]

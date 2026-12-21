"""Permalink (Einrasten, Ungültiges), Voreinstellungen und das Behalten ausgeblendeter Regler."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import dqo_constants as C
import dqo_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**params) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in params.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_jedes_preset_stellt_alle_regler_ein():
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name


def test_start_ist_das_erste_preset_und_hervorgehoben():
    at = _app()
    erstes = next(iter(C.PRESETS))
    assert at.sidebar.button(key=f"preset_{erstes}").proto.type == "primary"
    for name in list(C.PRESETS)[1:]:
        assert at.sidebar.button(key=f"preset_{name}").proto.type == "secondary"


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_laden_setzt_alle_reiter(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    p = C.PRESETS[name]
    assert at.selectbox(key="r1_fahrer").value == p["fahrer"]
    assert at.selectbox(key="r2_lage").value == p["lage"] and at.radio(key="r2_n").value == p["n"]
    assert at.selectbox(key="r3_lage").value == p["lage3"] and at.radio(key="r3_n").value == p["n3"]
    assert at.sidebar.button(key=f"preset_{name}").proto.type == "primary"


def test_permalink_wird_uebernommen_und_zahlen_rasten_ein():
    at = _app(fahrer="experte", eps="0.45", n="2600", seed="12", lage3="zufall", n3="123456")
    assert at.selectbox(key="r1_fahrer").value == "experte"
    assert at.select_slider(key="r1_eps").value == 0.5
    assert at.radio(key="r2_n").value == 2000 and at.number_input(key="r2_seed").value == 12
    assert at.selectbox(key="r3_lage").value == "zufall" and at.radio(key="r3_n").value == 10000


def test_ungueltige_permalinks_werden_uebergangen():
    at = _app(fahrer="mond", eps="nan", q="abc", lage="x", seed="-5", n="")
    assert at.selectbox(key="r1_fahrer").value == C.DEFAULT_FAHRER
    assert at.selectbox(key="r2_lage").value == C.DEFAULT_R2_LAGE
    assert at.number_input(key="r2_seed").value == C.SEED_MIN
    assert at.radio(key="r2_n").value == C.DEFAULT_R2_N


def test_ausgeblendeter_regler_behaelt_seinen_wert():
    at = _app()
    at.selectbox(key="r1_fahrer").set_value("experte").run()
    at.select_slider(key="r1_eps").set_value(0.8).run()
    at.selectbox(key="r1_fahrer").set_value("zufall").run()
    assert not at.get("select_slider")
    at.selectbox(key="r1_fahrer").set_value("experte").run()
    assert at.select_slider(key="r1_eps").value == 0.8


def test_adresszeile_spiegelt_die_einstellungen():
    at = _app()
    at.selectbox(key="r2_lage").set_value("zufall").run()
    assert at.query_params["lage"] == ["zufall"] or at.query_params["lage"] == "zufall"


def test_neuer_datensatz_aendert_den_seed():
    at = _app()
    vorher = at.number_input(key="r2_seed").value
    at.button(key="neuer_datensatz").click().run()
    assert not at.exception
    assert at.number_input(key="r2_seed").value != vorher

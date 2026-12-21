"""Permalink (Begrenzen, Einrasten), Voreinstellungen in der Seitenleiste und der Zufalls-Button.

Drei Regler von Reiter 1 ("Wie stark?") hängen davon ab, wer gefahren hat; nur einer ist sichtbar. Damit ihr Wert nicht verloren geht, gilt das KEPT-Muster:
der Wert liegt zusätzlich unter einem eigenen Schlüssel, und `seed_widget` setzt ihn unmittelbar vor dem Zeichnen."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import dqo_constants as C
import dqo_daten as Dn


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object


def _wahl(werte):
    """Nur exakt erlaubte Werte (Text)."""
    def cast(v):
        if v in werte:
            return v
        raise ValueError(v)
    return cast


def _naechster(werte):
    """Auf den nächsten erlaubten Zahlenwert einrasten (kleinerer bei Gleichstand)."""
    def cast(v):
        x = float(v)
        if not math.isfinite(x):
            raise ValueError(v)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _seed(v):
    x = int(v)
    return max(C.SEED_MIN, min(C.SEED_MAX, x))


SETTING_SPECS = {
    "r1_fahrer": SettingSpec("fahrer", _wahl(C.FAHRER), C.DEFAULT_FAHRER),
    "r1_eps": SettingSpec("eps", _naechster(Dn.EXPERTE_STUFEN), C.DEFAULT_EPS),
    "r1_mix": SettingSpec("mix", _naechster(Dn.MIX_STUFEN), C.DEFAULT_MIX),
    "r1_q": SettingSpec("q", _naechster(Dn.SCHLECHT_STUFEN), C.DEFAULT_Q),
    "r2_lage": SettingSpec("lage", _wahl(C.LABOR_LAGEN), C.DEFAULT_R2_LAGE),
    "r2_n": SettingSpec("n", _naechster(C.LABOR_N), C.DEFAULT_R2_N),
    "r2_seed": SettingSpec("seed", _seed, C.DEFAULT_SEED),
    "r3_lage": SettingSpec("lage3", _wahl(C.LABOR_LAGEN), C.DEFAULT_R3_LAGE),
    "r3_n": SettingSpec("n3", _naechster(C.LABOR_N), C.DEFAULT_R3_N),
}
PRESET_KEYS = {spec.url_param: key for key, spec in SETTING_SPECS.items()}
# Regler, die nicht immer sichtbar sind, und ihr Aufbewahrungsschlüssel
KEPT = {"r1_eps": "_kept_r1_eps", "r1_mix": "_kept_r1_mix", "r1_q": "_kept_r1_q"}


def aktueller_wert(state_key):
    """Wert eines Reglers, auch wenn er gerade nicht sichtbar ist."""
    spec = SETTING_SPECS[state_key]
    if state_key in KEPT:
        return st.session_state.get(state_key, st.session_state.get(KEPT[state_key], spec.default))
    return st.session_state.get(state_key, spec.default)


def stash_kept_widget_state():
    """Am Anfang jedes Laufs: sichtbare, ausblendbare Regler aufbewahren."""
    for key, kept in KEPT.items():
        if key in st.session_state:
            st.session_state[kept] = st.session_state[key]


def seed_widget(state_key):
    """Unmittelbar vor dem Zeichnen: fehlt der Regler-Zustand, aus dem Aufbewahrten setzen."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def init_session_state_defaults():
    for key, spec in SETTING_SPECS.items():
        if key in KEPT:
            st.session_state.setdefault(KEPT[key], spec.default)
        else:
            st.session_state.setdefault(key, spec.default)


def _setze(state_key, wert):
    if state_key in KEPT:
        st.session_state[KEPT[state_key]] = wert
        if state_key in st.session_state:
            st.session_state[state_key] = wert
    else:
        st.session_state[state_key] = wert


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen; ungültige werden übergangen, Zahlen eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                wert = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            _setze(key, wert)
    st.session_state["permalink_loaded"] = True


def sync_query_params():
    try:
        for key, spec in SETTING_SPECS.items():
            st.query_params[spec.url_param] = str(aktueller_wert(key))
    except Exception:
        pass


def apply_preset(name):
    for url, key in PRESET_KEYS.items():
        _setze(key, C.PRESETS[name][url])


def aktives_preset():
    """Name des Presets, dessen Werte genau den Einstellungen entsprechen, sonst None."""
    for name, preset in C.PRESETS.items():
        if all(aktueller_wert(key) == preset[spec.url_param] for key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispiel laden (stellt alle drei Reiter ein):")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def neuer_datensatz():
    st.session_state["r2_seed"] = random.randint(C.SEED_MIN, C.SEED_MAX)

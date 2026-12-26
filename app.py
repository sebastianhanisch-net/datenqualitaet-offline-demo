"""Kopieren oder die Belohnung lesen? Offline-Reinforcement-Learning, Teil 5: Wann reicht Nachmachen, wann muss man die Belohnung lesen?

Ein Lagerroboter lernt nur aus dem Fahrtenbuch eines Fahrers. Die Seite vergleicht das Nachmachen (Klonen) mit dem vorsichtigen Lesen der Belohnung (Pessimismus)
für verschiedene Fahrer und Datenmengen. Die Messreihen sind vorgerechnet (messdaten/, neu rechnen mit dqo_messung.py), die Beispielwelt rechnet die App selbst."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # vor dem ersten numpy-Import
    os.environ.setdefault(_k, "1")

import streamlit as st  # noqa: E402

import dqo_auswahl as A  # noqa: E402
import dqo_constants as C  # noqa: E402
import dqo_daten as Dn  # noqa: E402
import dqo_evaluation as Ev  # noqa: E402
import dqo_hand as H  # noqa: E402
import dqo_presets as P  # noqa: E402
import dqo_visualization as Vi  # noqa: E402
import dqo_zahlen as Z  # noqa: E402
from dqo_layout import dunkles_design, kopf_css  # noqa: E402

_z = C.komma
GH = "https://github.com/sebastianhanisch-net/"

st.set_page_config(page_title="Kopieren oder die Belohnung lesen?", page_icon="🤖", layout="wide")

st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🤖 Kopieren oder die Belohnung lesen?")

st.markdown(
    """Ein Lagerroboter soll vom Start zum Ziel fahren, darf aber **nicht üben**: Es gibt nur das Fahrtenbuch eines früheren Fahrers (die **Logdaten**).
Man kann den Fahrer **nachmachen** (in jedem Feld die häufigste Richtung, „Klonen“) oder die **Belohnung** lesen, die im Fahrtenbuch steht, und dabei vorsichtig sein bei allem,
was selten vorkommt („Pessimismus“). Welcher Weg besser ist, hängt davon ab, **wer gefahren hat** und **wie viel** er gefahren ist."""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/nachmachen-oder-belohnung-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter hat nur das Fahrtenbuch eines früheren Fahrers. Er kann den Fahrer nachmachen: in jedem Feld die Richtung, die dieser dort am häufigsten nahm.

Oder er liest auch das Ergebnis jeder Fahrt und ist bei selten Gesehenem vorsichtig. Das nennt man Pessimismus.

Nachmachen genügt, wenn die Mehrheit in jedem Feld richtig ist und jedes Feld oft genug vorkommt. Hat der Fahrer eine feste falsche Angewohnheit, kopiert Nachmachen sie mit. Wer die Ergebnisse liest, kann sie ablegen, wenn die richtige Richtung im Buch steht.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/nachmachen-oder-belohnung-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        f"""
1. **Die Welt:** ein Raster aus 8 × 8 Feldern mit Regalen; unten links startet der Roboter, oben rechts liegt das Ziel. Jeder Zug kostet 1, das Ziel gibt 10. Mit 10 % Wahrscheinlichkeit rutscht er quer.
2. **Das Maß „gap“:** wie weit eine Fahrweise vom Optimum entfernt ist. **0** = so gut wie möglich, **1** = so schlecht wie würfeln bei jedem Zug. Die Lösung kennt die Demo, der Lernende nicht.
3. **Reiter 1** zeigt Mittelwerte über 60 Labyrinthe, **Reiter 2** eine Welt zum Anfassen, **Reiter 3** ob die Daten selbst sagen können, was zu tun ist.

Teil der Reihe „Offline-Reinforcement-Learning“: [Aus Logdaten lernen]({GH}logdaten-lernen-demo), [Die Lücke in den Logdaten]({GH}abdeckungsluecke-demo),
[Misstrauen gegen Lücken]({GH}pessimismus-offline-demo) und [Eine Politik prüfen, ohne sie zu fahren]({GH}politik-ohne-test-demo).
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Beispiel zu teilen.")

P.stash_kept_widget_state()
P.load_permalink_settings()
P.init_session_state_defaults()

with st.sidebar:
    P.sidebar_presets()
    st.header("⚙️ Einstellungen")
    st.caption("Die Regler stehen in den drei Reitern. Die Beispiele oben stellen alle Reiter auf einmal ein.")


@st.cache_resource(show_spinner=False, max_entries=32)
def _labor(lage, N, seed):
    return Ev.labor(lage, N, seed)


tab1, tab2, tab3 = st.tabs(["Kopieren oder die Belohnung lesen?", "Wo geht das Nachmachen schief?", "Können die Daten das selbst entscheiden?"])

# ---------------------------------------------------------------- Reiter 1
with tab1:
    spalte1, spalte2 = st.columns(2)
    with spalte1:
        st.selectbox("Wie fährt der Fahrer?", C.FAHRER, format_func=C.FAHRER_NAMEN.get, key="r1_fahrer")
    fahrer = st.session_state["r1_fahrer"]
    with spalte2:
        if fahrer == "experte":
            P.seed_widget("r1_eps")
            st.select_slider("Wie stark? Rauschen ε des Experten", options=list(Dn.EXPERTE_STUFEN), key="r1_eps", format_func=lambda x: _z(x, 1),
                             help="Mit Wahrscheinlichkeit ε nimmt der Fahrer eine gewürfelte Richtung statt der richtigen.")
        elif fahrer == "mix":
            P.seed_widget("r1_mix")
            st.select_slider("Wie stark? Anteil der Expertenfahrten", options=list(Dn.MIX_STUFEN), key="r1_mix", format_func=lambda x: f"{round(100 * x)} %",
                             help="Jede Fahrt stammt mit dieser Wahrscheinlichkeit vom Experten (Rauschen 0,2), sonst vom Würfel.")
        elif fahrer == "schlecht":
            P.seed_widget("r1_q")
            st.select_slider("Wie stark? Anteil der Felder mit festem Fehler", options=list(Dn.SCHLECHT_STUFEN), key="r1_q", format_func=lambda x: f"{round(100 * x)} %",
                             help="In diesem Anteil der Felder hat er eine fest gewürfelte Richtung (sie kann zufällig richtig sein), die er fast immer nimmt; sonst fährt er richtig. Dazu Rauschen 0,2.")
        else:
            st.caption("Beim reinen Zufall gibt es nichts einzustellen: jede Richtung ist gleich wahrscheinlich.")
    lage = C.lage_aus_reglern(fahrer, P.aktueller_wert("r1_eps"), P.aktueller_wert("r1_mix"), P.aktueller_wert("r1_q"))
    k = Ev.kurve(lage, 1)
    st.plotly_chart(Vi.bild_kurve(lage, k), width="stretch", key="kurve", config={"displayModeBar": False})
    art, text = Ev.verdikt_reiter1(lage, k)
    getattr(st, art)(text)
    k2 = Ev.kurve(lage, 2)
    zeilen = []
    for i, N in enumerate(k["N"]):
        b, g, s = k["besser"][i]
        zeilen.append({"Übergänge": C.n_text(N), "Fahrer": "–" if lage == "zufall" else _z(k["fahrer"][i]),
                       "Nachmachen": f"{_z(k['klonen'][i])} ± {_z(k['klonen_se'][i])}", "Pessimismus": f"{_z(k['pess'][i])} ± {_z(k['pess_se'][i])}",
                       "Pessimismus besser / gleich / schlechter": f"{b} / {g} / {s}", "2. Ziehung: Nachmachen": _z(k2["klonen"][i]),
                       "2. Ziehung: Pessimismus": _z(k2["pess"][i])})
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("gap, Mittel über 60 Labyrinthe (8 × 8, Rutschen 10 %), Start unten links; Band und ± = Standardfehler. „besser / gleich / schlechter“ zählt Labyrinthe, "
               "gleich heißt höchstens 0,01 auseinander. Pessimismus ist hier der feste Abzug 3 / √Anzahl. Nie Gesehenes zählt fest mit −100 (so viel wie nie ankommen), ist aber nicht "
               "verboten: Der Abzug kann eine selten gesehene Richtung darunter drücken, dann wählt das Verfahren auch eine nie gesehene. "
               "Die Kurve zeigt die 1. Datenziehung, die letzten Spalten eine zweite mit neuen Zufallszahlen.")
    if lage == "zufall":
        zf = Z.zufall()
        st.info(f"Schlechter als Zufall? Ja: Nachgemachte Zufallsfahrten liegen bei 5 000 Übergängen im Mittel bei gap {_z(zf['klonen5000'][0], 2)}. "
                f"Das ist so schlecht wie eine zufällig gewählte **feste** Fahrweise, die das Ziel in der Regel nie erreicht (gap {_z(zf['zufallspolitik'][0], 2)}; "
                f"höchstmöglich im Mittel {_z(zf['schleife'][0])}). Wer dagegen bei jedem Zug neu würfelt, hat gap 1.")
    elif fahrer == "mix":
        st.caption("Bei Mischungen wechselt der Fahrer je Fahrt: die Spalte „Fahrer“ ist der Mittelwert aus Experten- und Zufallsfahrten.")

# ---------------------------------------------------------------- Reiter 2
with tab2:
    st.markdown("Eine Welt, ein Fahrtenbuch: links wird **nachgemacht**, rechts wird die **Belohnung vorsichtig gelesen**. Die Rechnung läuft in diesem Moment.")
    spalte1, spalte2, spalte3 = st.columns([2, 1, 1])
    with spalte1:
        st.selectbox("Wer hat gefahren?", C.LABOR_LAGEN, format_func=C.lage_name, key="r2_lage")
    with spalte2:
        st.radio("Datenmenge (Übergänge)", C.LABOR_N, format_func=C.n_text, key="r2_n", horizontal=True)
    with spalte3:
        st.number_input("Zufalls-Seed der Daten", min_value=C.SEED_MIN, max_value=C.SEED_MAX, step=1, key="r2_seed")
        st.button("🎲 neuer Datensatz", on_click=P.neuer_datensatz, key="neuer_datensatz")
    lab = _labor(st.session_state["r2_lage"], st.session_state["r2_n"], int(st.session_state["r2_seed"]))
    m1, m2, m3 = st.columns(3)
    m1.metric("gap beim Nachmachen", _z(lab.gap_klonen))
    m2.metric("gap beim vorsichtigen Lesen", _z(lab.gap_pess))
    m3.metric("gap des Fahrers selbst", _z(lab.gap_fahrer))
    links, rechts = st.columns(2)
    with links:
        st.plotly_chart(Vi.bild_raster(lab, lab.klonen, "Nachmachen (Klonen)"), width="stretch", key="raster_klonen", config={"displayModeBar": False})
    with rechts:
        st.plotly_chart(Vi.bild_raster(lab, lab.pess, "Vorsichtig lesen (Pessimismus)"), width="stretch", key="raster_pess", config={"displayModeBar": False})
    art, text = Ev.verdikt_reiter2(lab.gap_klonen, lab.gap_pess)
    getattr(st, art)(text)
    nie = int((lab.n.sum(axis=1)[lab.inst.nz] == 0).sum())
    st.caption(f"**Rot:** eine Richtung, die nicht die beste ist. Darunter steht, wie oft das Feld im Fahrtenbuch vorkommt und welcher Anteil der häufigsten Richtung gehört; "
               f"die anderen Felder zeigen das beim Darüberfahren. Rot in einem Feld, das der Roboter mit dieser Fahrweise vom Start aus kaum erreicht, ändert den gap wenig. "
               f"Nie beobachtet: {nie} von {int(lab.inst.nz.sum())} Feldern bei diesem Datensatz (grau, oder rot, wenn die gewählte Richtung nicht die beste ist); dort entscheidet "
               f"ein fester Zufallsschlüssel. Die Welt (Labyrinth-Seed {lab.inst.seed}) ist ein ausgesuchtes Beispiel, keine Messung: bei Zufallsfahrten tut sich das vorsichtige "
               f"Lesen in ihr besonders schwer. Den Durchschnitt zeigt Reiter 1.")

# ---------------------------------------------------------------- Reiter 3
with tab3:
    st.markdown("Ohne die Lösung weiß niemand, welches Verfahren gut ist. Versuch: **die Daten in zwei Hälften teilen**, 17 Verfahren auf einer Hälfte lernen und auf der anderen "
                "bewerten, dann das scheinbar beste nehmen.")
    spalte1, spalte2 = st.columns(2)
    with spalte1:
        st.selectbox("Wer hat gefahren?", C.LABOR_LAGEN, format_func=C.lage_name, key="r3_lage")
    with spalte2:
        st.radio("Datenmenge (Übergänge)", C.LABOR_N, format_func=C.n_text, key="r3_n", horizontal=True)
    r = Ev.reiter3(st.session_state["r3_lage"], st.session_state["r3_n"])
    st.plotly_chart(Vi.bild_balken(r), width="stretch", key="balken", config={"displayModeBar": False})
    art, text = Ev.verdikt_reiter3(r)
    getattr(st, art)(text)
    st.markdown(f"**Die Wahl durch die Daten je nach Gleichstandsregel:** Gleichstände gewürfelt: {_z(r['kp'])}; das erste Verfahren der Liste: {_z(r['erste'])}; "
                f"das letzte: {_z(r['letzte'])}. "
                + (f"In {r['gleich']} von 120 Datensätzen (60 Labyrinthe, 2 Ziehungen) bewertet die Kreuzprüfung alle 17 Verfahren gleich (−100: keines erreicht im Modell der "
                   "Prüfhälfte das Ziel); dort ist die Wahl reines Würfeln bzw. reine Listenreihenfolge." if r["gleich"]
                   else "In keinem der 120 Datensätze (60 Labyrinthe, 2 Ziehungen) bewertet die Kreuzprüfung alle 17 Verfahren gleich."))
    st.dataframe([{"Verfahren": n, "Mittel": _z(r[s]), "1. Ziehung": _z(r["je"][1][s]), "2. Ziehung": _z(r["je"][2][s])}
                  for n, s in (("bestes von 17 (nur mit der Lösung bekannt)", "best"), ("fester Abzug", "fest"), ("die Daten wählen, Gleichstände gewürfelt", "kp"),
                               ("die Daten wählen, erstes der Liste", "erste"), ("die Daten wählen, letztes der Liste", "letzte"),
                               ("planen ohne Abzug", "gesehen"), ("nachmachen", "klonen"))], hide_index=True, width="stretch")
    zw, jd = Z.zellen_wahl(), Z.je_datensatz()
    st.markdown(
        f"**Man muss dafür die Datenart nicht kennen:** im Mittel über 60 Labyrinthe lag derselbe feste Abzug in jeder Datenlage höchstens {_z(zw['fest_max_mittel'])} hinter dem besten von "
        f"17 Verfahren (Mittel beider Ziehungen; einzeln je Ziehung höchstens {_z(zw['fest_max_ziehung'])}). Die Wahl durch die Daten war in keiner Datenlage und Ziehung im Mittel "
        f"um mehr als {_z(Ev.GLEICHAUF)} besser als dieser Abzug, unter keiner der drei Regeln. In einzelnen Datensätzen war sie selten besser "
        f"({_z(jd['besser_von'], 1)} bis {_z(jd['besser_bis'], 1)} %) und öfter schlechter ({_z(jd['schlechter_von'], 0)} bis {_z(jd['schlechter_bis'], 0)} %)."
    )
    st.caption(f"Den festen Abzug hat jemand vorher mit der Lösung eingestellt. Der Balken „die Daten entscheiden lassen“ ist der Mittelwert über {A.N_SCHLUESSEL} Zufallsschlüssel "
               f"(bei Gleichstand wird gewürfelt, damit die Reihenfolge der Liste kein Verfahren bevorzugt) und beide Ziehungen; der Strich zeigt die Spannweite dieser Mittel, "
               f"die beiden Marken das erste und das letzte Verfahren der Liste. Die Prozentzahlen oben: Anteil von {C.n_text(jd['gesamt'])} Datensätzen, in denen die Wahl den gap "
               f"um mehr als 0,01 senkt bzw. erhöht, Spanne über die drei Regeln.")
    if st.session_state["r3_lage"] == C.DEFAULT_R3_LAGE and st.session_state["r3_n"] == C.DEFAULT_R3_N:
        spaeter = Ev.reiter3(C.DEFAULT_R3_LAGE, 2000)
        st.caption(f"Dieser Startwert ist ausgesucht: hier sind die Unterschiede besonders gut zu sehen. Bei N = 2 000 schrumpft der Unterschied: fester Abzug {_z(spaeter['fest'])}, "
                   f"Daten wählen {_z(spaeter['kp'])}.")
    with st.expander("Die 17 Verfahren"):
        st.markdown("Fester Abzug c / √Anzahl mit c = 0,03, 0,1, 0,3, 1, 3, 10, 30; ohne Abzug, aber Richtungen mit weniger als 1, 2, 3, 5, 10 oder 20 Belegen zählen fest mit −100 "
                    "(so viel wie nie ankommen); Nachmachen; Nachmachen nur aus der besseren Hälfte der Fahrten; Planen ohne Abzug, bei dem eine nie gesehene Richtung den Roboter "
                    "stehen lässt; dasselbe, bei dem sie 0 zählt und dadurch verlockend wirkt. Verboten ist eine nie gesehene Richtung in keinem der planenden Verfahren: Stehen die "
                    "gesehenen Richtungen eines Feldes genauso schlecht oder schlechter da, kann auch sie gewählt werden.")

# ---------------------------------------------------------------- Erklärungen
with st.expander("So funktioniert Nachmachen und vorsichtiges Lesen", expanded=True):
    st.markdown(
        """
* **Nachmachen (Klonen):** in jedem Feld die Richtung, die der Fahrer dort am häufigsten genommen hat. Die Belohnung wird nicht gelesen.
* **Vorsichtig lesen (Pessimismus):** aus dem Fahrtenbuch zählt man, wohin eine Richtung führt und was sie bringt, und plant damit den besten Weg. Jede Richtung bekommt einen **Abzug** von 3 / √Anzahl: was selten gesehen wurde, zählt weniger. Nie Gesehenes zählt fest mit −100, so viel wie nie ankommen. Verboten ist es nicht: Eine selten gesehene Richtung kann durch den Abzug noch darunter fallen, dann wählt das Verfahren auch eine nie gesehene (bei Zufallsfahrten häufig).
* **Wann reicht Nachmachen?** Wenn die Mehrheit in jedem Feld richtig ist und jedes Feld oft genug vorkommt. Dann verschwindet das Rauschen des Fahrers mit mehr Daten.
* **Wann nicht?** Bei Zufallsfahrten (es gibt keine Mehrheit) und bei festen Fehlern (die falsche Richtung **ist** die Mehrheit). Mehr Daten helfen dann nicht. Die Belohnung zu lesen kann beides reparieren, **wenn die richtige Richtung im Fahrtenbuch vorkommt**.
"""
    )
    st.markdown(f"Verwandt: [Verhaltensklonen]({GH}verhaltensklonen-demo) (Nachmachen mit einem gelernten Modell) und "
                f"[Eine Politik prüfen, ohne sie zu fahren]({GH}politik-ohne-test-demo) (wie die Bewertung aus Logdaten überhaupt geht).")

with st.expander("🧮 Rechnen von Hand"):
    h = H.rechnung()
    st.markdown(
        """Ein Gang mit vier Feldern, Ziel rechts, ohne Rutschen; jeder Zug kostet 1, das Ziel gibt 10, eine Belohnung einen Zug später ist 90 % wert.
Das Fahrtenbuch ist eine einzige Fahrt mit elf Zügen: viermal Ost und wieder West zwischen Feld 0 und 1, dann bis ins Ziel."""
    )
    st.dataframe([{"Feld und Richtung": t, "wie oft": int(h["n"][s, a])} for t, s, a in (("Feld 0, Ost", 0, 1), ("Feld 1, West", 1, 3), ("Feld 1, Ost", 1, 1), ("Feld 2, Ost", 2, 1))],
                 hide_index=True)
    q = h["q_pess"]
    st.markdown(
        f"""* **Nachmachen:** in Feld 1 war West die Mehrheit (4 gegen 1). Der Roboter pendelt zwischen Feld 0 und 1: Wert {_z(h['wert_klonen'], 0)}, gap {_z(h['gap_klonen'])}.
* **Vorsichtig lesen mit Abzug 1 / √Anzahl:** Feld 2, Ost: 9 − 1/1 = {_z(q[(2, 1)], 0)}. Feld 1, Ost: −1 − 1/1 + 0,9 · 8 = {_z(q[(1, 1)], 1)}. Feld 0, Ost: −1 − 1/√5 + 0,9 · 5,2 = {_z(q[(0, 1)])}.
  Feld 1, West: −1 − 1/2 + 0,9 · 3,233 = {_z(q[(1, 3)])}. Ost schlägt West trotz nur einem Beleg: gap {_z(h['gap_pess'], 0)}.
* **Planen ohne Abzug:** Feld 1, Ost = {_z(h['q_bq'][(1, 1)], 1)}, West = {_z(h['q_bq'][(1, 3)])}: auch hier gewinnt Ost."""
    )
    st.caption("Die Zahlen rechnet derselbe Code wie die Messreihen. Die beste Fahrweise hat den Wert 5,39, reines Würfeln −5,548 (Bruchrechnung −19180/3457).")

with st.expander("🔬 Fachteil: Nachweise und Gegenproben"):
    ab, dm = Z.abstimmung(), Z.datenmass()
    st.markdown("**Weitere Arten nachzumachen** (60 Labyrinthe, 2 000 Übergänge, Datenziehung 1; gap):")
    st.dataframe([{"Fahrer": C.lage_name(l), "Nachmachen": _z(Z.zelle(l, 2000)["klonen"]), "nur bessere Hälfte der Fahrten": _z(Z.zelle(l, 2000)["klonen_b50"]),
                   "Pessimismus": _z(Z.zelle(l, 2000)["pess3"])} for l in ("zufall", "exp0.2", "mix0.5", "schlecht0.25")], hide_index=True, width="stretch")
    zf = Z.zufall()
    st.markdown(
        f"""* „Nur die bessere Hälfte“ braucht die Belohnungen (es ist kein reines Nachmachen mehr).
* Wer nach der Häufigkeit **würfelt** statt die Mehrheit zu nehmen, hat bei Zufallsfahrten und 5 000 Übergängen gap {_z(zf['stoch5000'][0])} (Mehrheit: {_z(zf['klonen5000'][0])}).
* **Fester Fehler ohne Rauschen:** fährt der Fahrer immer gleich, fehlt die richtige Richtung im Fahrtenbuch. Bei 50 000 Übergängen und q = 0,25 (etwa ein Viertel der Felder
  mit fest gewürfelter Richtung, knapp ein Fünftel aller Felder falsch) liegen dann
  Nachmachen bei {_z(Z.eps0('schlecht0.25', 0.0, 50000)['klonen'])} und Pessimismus bei {_z(Z.eps0('schlecht0.25', 0.0, 50000)['pess3'])}; mit Rauschen 0,2 kommt Pessimismus auf {_z(Z.eps0('schlecht0.25', 0.2, 50000)['pess3'])}.
* **Nie gesehene Richtungen:** Zufallsfahrten, 500 Übergänge: in {Z.unbelegt('zufall', 500, 'pess3')['datensaetze']} von 60 Datensätzen wählt der Pessimismus in mindestens
  einem beobachteten Feld eine nie gesehene Richtung. Wählt man dort mit denselben Werten nur unter den gesehenen, liegt der gap bei
  {_z(Z.unbelegt('zufall', 500, 'pess3')['gap_hart'])} statt {_z(Z.unbelegt('zufall', 500, 'pess3')['gap'])} (bei 2 000 Übergängen {_z(Z.unbelegt('zufall', 2000, 'pess3')['gap_hart'])} statt {_z(Z.unbelegt('zufall', 2000, 'pess3')['gap'])}).
* **Woher die Zahl 3?** Auf 30 anderen Labyrinthen (Seeds 2000 bis 2029) lag unter den sieben Abzugsstufen c = {_z(A.VERFAHREN[ab['beste_fest']][1], 0)} im Mittel knapp vorn
  (gap {_z(ab['pess3'], 4)} gegen {_z(ab['pess1'], 4)} mit c = 1; praktisch gleich). Wählt man dort sogar für jede Datenart und Datenmenge ein eigenes Verfahren, liegt man auf den 60 Labyrinthen
  {_z(ab['datenart_regel'][1])} (1. Ziehung) bzw. {_z(ab['datenart_regel'][2])} (2. Ziehung) hinter dem besten.
* **Lässt sich an den Daten ablesen, ob Nachmachen reicht?** Die mittlere Rendite je Fahrt trennt die Fälle mit ausgewogener Trefferquote {_z(dm['ausgewogen'], 2)}
  (Schwelle auf 30 anderen Labyrinthen gewählt). Bei 15 % sicher falschen Feldern erkennt sie nur {dm['bei_festen_fehlern']['fehl0.15']['erkannt']} von
  {dm['bei_festen_fehlern']['fehl0.15']['noetig']} Datensätzen, in denen Nachmachen deutlich schlechter ist: ein sicheres Maß ist sie nicht.
* **Andere Belohnung** (Schritt 0 statt −1, gleiche Wege): Nachmachen ändert sich nicht. Pessimismus liest die Belohnung und kann sich ändern: bei Zufallsfahrten und 2 000
  Übergängen gap {_z(Z.belohnung('A', 'zufall', 2000, 'pess3'))} (A) gegen {_z(Z.belohnung('B', 'zufall', 2000, 'pess3'))} (B). Unter B zählt Nie-Gesehenes 0 statt −100; der Abzug
  drückt dann viele gesehene Richtungen darunter.
* **Nicht verwechseln:** Off-Policy-Bewertung schätzt nur den Wert einer gegebenen Fahrweise. CQL bestraft die Q-Werte eines Netzes für unbelegte Aktionen; hier wird nur gezählt.
* **Theorie (nur genannt):** Rashidinejad u. a. (2021, arXiv 2103.12021) untersuchen Pessimismus zwischen Nachmachen und gewöhnlichem Offline-RL. Ihre Schranken sind hier nicht nachgerechnet."""
    )
    rg = Z.regret(Dn.LAGEN_GITTER, 1)
    st.markdown(f"**Wie wählt man bei Gleichstand?** Oft bewerten mehrere Verfahren gleich ({_z(100 * rg['mehrere_anteil'], 0)} % der Datensätze, davon fällt der wahre gap "
                f"in {_z(100 * rg['spreizung_anteil'], 0)} % aller Datensätze um mehr als 0,01 auseinander). Rückstand auf das beste Verfahren (zwölf Fahrerarten: Zufall, Experte, "
                "Mischung, „sicher falsch“; drei Datenmengen, 1. Ziehung):")
    st.dataframe([{"Regel": t, "Rückstand": _z(rg[s])} for t, s in (("fester Zufallsschlüssel (wie oben)", "kreuz"), ("erstes der Liste", "erste"), ("letztes der Liste", "letzte"),
                                                                  ("das beste (braucht die Lösung)", "beste"), ("das schlechteste", "schlechteste"),
                                                                  ("Zufallsschlüssel, nur die Abzugsstufen", "kreuz_pess"), ("fester Abzug 3 (keine Wahl)", "fest"))],
                 hide_index=True)
    st.markdown("**Breites Raster** (60 Aufgaben, 6 bis 12 Zeilen, Rutschen 0 bis 20 %; nur als Richtungsprobe), 10 000 Übergänge:")
    st.dataframe([{"Fahrer": C.lage_name(l), "Nachmachen": _z(Z.breit(l, 10000)["klonen"]), "Pessimismus": _z(Z.breit(l, 10000)["pess3"])}
                  for l in ("zufall", "exp0.2", "mix0.5", "fehl0.3")], hide_index=True, width="stretch")

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """| Annahme | Was das heißt | Was sonst gilt |
|---|---|---|
| **Kleine Tabelle** | Jedes Feld wird einzeln gezählt. Große Räume brauchen ein Modell, das verallgemeinert. | dann entscheidet auch das Modell |
| **Der Zustand ist vollständig** | Der Roboter sieht sein Feld genau. | bei verdeckten Zuständen kann Nachmachen auch mit gutem Fahrer scheitern |
| **Fahrten sind unabhängig** | Jede Fahrt ist neu gewürfelt. | echte Fahrtenbücher hängen zusammen |
| **Belohnung steht im Log** | Ohne Belohnung bleibt nur das Nachmachen. | Belohnung schätzen ist eine eigene Aufgabe |
| **Richtige Richtung kommt vor** | Nie gesehene Richtungen kann kein Verfahren lernen. | dann hilft nur neue Daten sammeln |
| **Der Abzug 3 wurde mit der Lösung eingestellt** | Auf anderen Labyrinthen derselben Art. | in einer neuen Aufgabenart ist er nicht garantiert gut |"""
)

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/nachmachen-oder-belohnung-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein Fahrtenbuch: Übergänge aus Feld, Richtung, Belohnung und nächstem Feld. Gesucht ist eine Fahrweise. Verglichen werden Nachmachen (Klonen) und Planen mit Abzug.

| Symbol | Bedeutung |
|---|---|
| $n(s,a)$ | Zahl der Übergänge mit Feld $s$ und Richtung $a$ |
| $\hat r, \hat P$ | Mittel und Häufigkeiten aus den Daten |
| $c$ | Stärke des Abzugs, hier $c = 3$ |
| $\hat Q(s,a) = -100$ | Wert nie gesehener Richtungen |
| gap | 0 = optimal, 1 = so schlecht wie würfeln bei jedem Zug |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/nachmachen-oder-belohnung-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.latex(r"\pi_{\text{klon}}(s)=\arg\max_a n(s,a)")
    st.markdown("$n(s,a)$: Zahl der Übergänge im Fahrtenbuch mit Feld $s$ und Richtung $a$. Gleichstände entscheidet eine feste Zufallspriorität.")
    st.latex(r"\hat Q(s,a)=\hat r(s,a)-\frac{c}{\sqrt{n(s,a)}}+\gamma\sum_{s'}\hat P(s'\mid s,a)\,\max_{b}\hat Q(s',b),\qquad \hat Q(s,a)=\frac{-1}{1-\gamma}\ \text{ für } n(s,a)=0")
    st.markdown(r"$\hat r, \hat P$: Mittel und Häufigkeiten aus den Daten, $\gamma = 0{,}99$, $c = 3$. Gewählt wird in jedem Feld $\arg\max_a \hat Q(s,a)$ über **alle** vier Richtungen: "
                r"belegte Paare können wegen des Abzugs unter $-100$ liegen, dann gewinnt eine nie belegte.")
    st.latex(r"\mathrm{gap}(\pi)=\frac{V^*(s_0)-V^\pi(s_0)}{V^*(s_0)-V^{\text{Zufall}}(s_0)}")
    st.markdown("Die Bewertung zur Wahl des Verfahrens rechnet $V^\\pi$ im Zählmodell der jeweils anderen Datenhälfte (Fitted Q Evaluation, exakt gelöst) "
                "und mittelt beide Richtungen.")

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning "
    "([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
P.sync_query_params()

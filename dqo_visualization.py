"""Plotly-Bilder. Alle Achsen sind fest (fixedrange), damit Touch-Scrollen nicht am Bild hängen bleibt."""

import numpy as np
import plotly.graph_objects as go

import dqo_constants as C
import dqo_evaluation as Ev
import rw_logdaten as L
from rw_loeser import pfad
from rw_welt import AKTION_NAMEN, AKTION_PFEILE


def _fest(fig, hoehe):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=30, b=10), dragmode=False)
    return fig


def bild_kurve(lage: str, k: dict):
    """gap gegen Datenmenge (logarithmisch): Nachmachen, vorsichtig Lesen, der Fahrer selbst, Zufall; Band = Standardfehler über 60 Labyrinthe."""
    x = k["N"]
    fig = go.Figure()
    for name, mit, fehl, farbe in (("nachmachen (Klonen)", "klonen", "klonen_se", C.FARBE_KLONEN),
                                   ("vorsichtig die Belohnung lesen (Pessimismus)", "pess", "pess_se", C.FARBE_PESS)):
        oben = [m + s for m, s in zip(k[mit], k[fehl])]
        unten = [m - s for m, s in zip(k[mit], k[fehl])]
        fig.add_trace(go.Scatter(x=x + x[::-1], y=oben + unten[::-1], fill="toself", fillcolor=farbe, opacity=0.18, line=dict(width=0), hoverinfo="skip",
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=k[mit], mode="lines+markers", name=name, line=dict(color=farbe, width=3),
                                 hovertemplate="N = %{x}<br>gap %{y:.3f}<extra>" + name + "</extra>"))
    if lage != "zufall":
        fig.add_trace(go.Scatter(x=x, y=k["fahrer"], mode="lines", name="der Fahrer selbst", line=dict(color=C.FARBE_FAHRER, dash="dash"),
                                 hovertemplate="gap des Fahrers %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[1.0, 1.0], mode="lines", name="wie Zufall", line=dict(color=C.FARBE_ZUFALL, dash="dot"), hoverinfo="skip"))
    fig.update_xaxes(type="log", tickvals=x, ticktext=[C.n_text(v) for v in x], title="Übergänge im Datensatz (N)")
    fig.update_yaxes(range=[-0.03, 1.22], title="gap (0 = optimal, 1 = wie Zufall)")
    fig.update_layout(legend=dict(orientation="h", y=-0.25))
    return _fest(fig, 430)


def bild_raster(lab: "Ev.Labor", pi: np.ndarray, titel: str):
    """Ein Labyrinth mit dem besten Weg und je Feld einem Pfeil der Politik pi; rot: nicht optimal (dort Zahl der Beobachtungen und häufigste Aktion)."""
    inst = lab.inst
    w = inst.welt
    fig = go.Figure()
    # Formen und Beschriftungen gesammelt setzen: einzeln angefügt baut Plotly die Liste jedes Mal neu auf (merklich langsam)
    formen, marken = [], []
    for r in range(w.zeilen):
        for c in range(w.spalten):
            feld = dict(type="rect", x0=c - 0.5, x1=c + 0.5, y0=r - 0.5, y1=r + 0.5, layer="below")
            if w.wand[r, c]:
                formen.append(dict(feld, fillcolor="#555555", line=dict(width=0)))
            else:
                formen.append(dict(feld, line=dict(color="rgba(128,128,128,0.35)", width=1)))
    weg, _ = pfad(w, inst.pistar)
    fig.add_trace(go.Scatter(x=[w.zellen[s][1] for s in weg], y=[w.zellen[s][0] for s in weg], mode="lines", name="bester Weg",
                             line=dict(color="rgba(44,160,44,0.45)", width=9), hoverinfo="skip"))
    rot = set(Ev.rote_felder(inst, pi).tolist())
    n_s = lab.n.sum(axis=1)
    xs, ys, texte, farben, hover = [], [], [], [], []
    for s in range(inst.S):
        r, c = w.zellen[s]
        if not inst.nz[s]:
            continue
        a = int(pi[s])
        xs.append(c)
        ys.append(r - (0.14 if s in rot else 0.0))
        texte.append(AKTION_PFEILE[a])
        farben.append(C.FARBE_ROT if s in rot else ("#999999" if n_s[s] == 0 else "#222222"))
        if n_s[s] == 0:
            beob = "nie beobachtet: die Richtung entscheidet ein fester Zufallsschlüssel"
        else:
            m = int(np.argmax(lab.n[s]))
            beob = (f"{int(n_s[s])} Beobachtungen, häufigste Richtung {AKTION_NAMEN[m]} ({round(100 * lab.n[s, m] / n_s[s])} %)"
                    f"<br>davon hier gewählte Richtung: {int(lab.n[s, a])}")
        hover.append(f"Feld ({r + 1}, {c + 1}): {AKTION_NAMEN[a]}<br>{beob}" + ("<br>nicht optimal" if s in rot else ""))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=texte, textfont=dict(size=22, color=farben), hovertext=hover, hoverinfo="text", showlegend=False))
    for s in rot:
        r, c = w.zellen[s]
        anteil = f"{int(n_s[s])}× · {round(100 * lab.n[s].max() / n_s[s])} %" if n_s[s] > 0 else "0×"
        marken.append(dict(x=c, y=r + 0.27, text=anteil, showarrow=False, font=dict(size=9, color=C.FARBE_ROT), bgcolor="rgba(255,255,255,0.85)"))
    for s, buchstabe in ((w.start, "Start"), (w.ziel, "Ziel")):
        r, c = w.zellen[s]
        marken.append(dict(x=c, y=r - 0.38, text=buchstabe, showarrow=False, font=dict(size=10, color="#2ca02c"), bgcolor="rgba(255,255,255,0.85)"))
    fig.update_layout(shapes=formen, annotations=marken)
    # unsichtbare Eckmarker halten das Raster quadratisch, ohne feste Bereiche
    fig.add_trace(go.Scatter(x=[-0.55, w.spalten - 0.45], y=[-0.55, w.zeilen - 0.45], mode="markers", marker=dict(opacity=0), hoverinfo="skip", showlegend=False))
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, constrain="domain")
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, scaleanchor="x", autorange="reversed")
    fig.update_layout(title=dict(text=titel, font=dict(size=15)), showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
    return _fest(fig, 460)


def bild_balken(r: dict):
    """Reiter 3: vier Balken (gap), am letzten die Spannweite und die Listenregeln, dazu die Linie 'bestes von 17 Verfahren'."""
    namen = ["nachmachen", "planen<br>ohne Abzug", "fester Abzug", "die Daten<br>entscheiden lassen"]
    werte = [r["klonen"], r["gesehen"], r["fest"], r["kp"]]
    farben = [C.FARBE_KLONEN, C.FARBE_GESEHEN, C.FARBE_PESS, C.FARBE_WAHL]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen, y=werte, marker_color=farben, text=[C.komma(v) for v in werte], textposition="outside", showlegend=False,
                         hovertemplate="%{x}<br>gap %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[namen[3], namen[3]], y=[r["kp_min"], r["kp_max"]], mode="lines+markers", line=dict(color="#222222", width=2),
                             marker=dict(symbol="line-ew-open", size=14), name="Spannweite über die Gleichstandsschlüssel",
                             hovertemplate="%{y:.3f}<extra>Spannweite</extra>"))
    for regel, name, symbol in (("erste", "Gleichstand: erstes der Liste", "triangle-right"), ("letzte", "Gleichstand: letztes der Liste", "triangle-left")):
        fig.add_trace(go.Scatter(x=[namen[3]], y=[r[regel]], mode="markers", marker=dict(symbol=symbol, size=13, color="#ffffff", line=dict(color="#222222", width=2)),
                                 name=name, hovertemplate="%{y:.3f}<extra>" + name + "</extra>"))
    fig.add_trace(go.Scatter(x=namen, y=[r["best"]] * 4, mode="lines", line=dict(color=C.FARBE_BEST, dash="dash"),
                             name="bestes von 17 Verfahren (nur mit der Lösung bekannt)", hovertemplate="bestes: %{y:.3f}<extra></extra>"))
    oben = max(werte + [r["kp_max"], r["erste"], r["letzte"]]) * 1.2 + 0.02
    fig.update_yaxes(range=[0, oben], title="gap (0 = optimal, 1 = wie Zufall)")
    fig.update_layout(legend=dict(orientation="h", y=-0.2))
    return _fest(fig, 430)

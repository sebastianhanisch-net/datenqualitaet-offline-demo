# Kopieren oder die Belohnung lesen? Offline-Reinforcement-Learning mit Logdaten – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-datenqualitaet-offline-demo.streamlit.app/)** · [GitHub](https://github.com/sebastianhanisch-net/datenqualitaet-offline-demo)

*Hinweis: Die Live-Adresse gilt erst nach dem Deploy der App; bis dahin führt sie ins Leere.*

Teil der Reihe „Offline-Reinforcement-Learning“: [Aus Logdaten lernen](https://github.com/sebastianhanisch-net/logdaten-lernen-demo), [Die Lücke in den Logdaten](https://github.com/sebastianhanisch-net/abdeckungsluecke-demo), [Misstrauen gegen Lücken](https://github.com/sebastianhanisch-net/pessimismus-offline-demo) und [Eine Politik prüfen, ohne sie zu fahren](https://github.com/sebastianhanisch-net/politik-ohne-test-demo). Verwandt: [Verhaltensklonen](https://github.com/sebastianhanisch-net/verhaltensklonen-demo) (Nachmachen mit einem gelernten Modell, andere Labyrinthe und anderes Maß).

## Warum dieses Problem

Ein Lagerroboter soll vom Start zum Ziel, darf aber nicht üben: Es gibt nur das Fahrtenbuch eines früheren Fahrers. Zwei Wege liegen nahe: den Fahrer **nachmachen** (in jedem Feld die häufigste Richtung) oder die **Belohnung** im Fahrtenbuch lesen und bei selten Gesehenem vorsichtig sein (**Pessimismus**). Die Demo fragt, bei welchen Fahrern und wie vielen Daten welcher Weg genügt.

## Modell

* **Welt:** Raster 8 × 8 mit Regalen, Start unten links, Ziel oben rechts, mit Wahrscheinlichkeit 0,1 rutscht der Roboter quer. Jeder Zug kostet 1, das Ziel gibt 10, Abzinsung γ = 0,99.
* **Maß gap:** (V* − V der Fahrweise) / (V* − V beim Würfeln) am Start, exakt berechnet. 0 = optimal, 1 = wie Würfeln. Die Lösung kennt nur die Auswertung, nie ein Verfahren.
* **Fahrer:** Zufall; Experte mit Rauschen ε; Mischung (je Fahrt Experte oder Zufall); Experte mit Fehlern (in einem Anteil q der Felder eine fest gewürfelte Richtung, die er fast immer nimmt, sonst richtig; dazu Rauschen 0,2; bei q = 0,25 ist knapp ein Fünftel aller Felder falsch). Zur Bestätigung zusätzlich „sicher falsche“ Richtungen in einem Anteil δ.
* **Datenmenge:** ganze Fahrten (höchstens 64 Züge), bis mindestens N Übergänge erreicht sind, N = 500, 2 000, 10 000, 50 000.
* **Zufall:** Datensätze und Messungen nutzen SplitMix64; die Zufallszahlen sind auf jeder Plattform dieselben.

## Methodik

* **Nachmachen (Klonen):** häufigste Richtung je Feld; Gleichstände und nie gesehene Felder nach einer festen Zufallspriorität.
* **Pessimismus:** aus dem Fahrtenbuch Übergangshäufigkeiten und mittlere Belohnungen zählen, von jeder Belohnung 3 / √Anzahl abziehen, nie Gesehenes fest mit dem schlechtesten möglichen Wert (−100, so viel wie nie ankommen) bewerten, dann planen. **Verboten ist Nie-Gesehenes damit nicht:** Der Abzug kann eine selten gesehene Richtung unter −100 drücken, dann wählt das Verfahren auch eine nie gesehene (Häufigkeit unten). Das ist ein Zählabzug (in der Art von VI-LCB), **nicht CQL**. Die 3 wurde auf 30 anderen Labyrinthen (Seeds 2000 bis 2029) mit der Lösung gewählt.
* **Selbst wählen lassen:** 17 Verfahren: Abzug c = 0,03 bis 30; ohne Abzug, aber Richtungen mit weniger als 1 bis 20 Belegen zählen fest mit −100; Nachmachen; Nachmachen nur aus der besseren Hälfte; Planen ohne Abzug, bei dem eine nie gesehene Richtung den Roboter stehen lässt; dasselbe, bei dem sie 0 zählt und dadurch verlockend wirkt. Keines der planenden Verfahren verbietet Nie-Gesehenes: Stehen die gesehenen Richtungen eines Feldes genauso schlecht oder schlechter da, kann auch eine nie gesehene gewählt werden. Die Fahrten werden in gerade und ungerade geteilt, jede Hälfte lernt, die andere bewertet (Fitted Q Evaluation im Zählmodell), beide Richtungen gemittelt. Bei Gleichstand entscheidet ein fester Zufallsschlüssel (50 Ziehungen): Die Nummern der Verfahren sind nur Kennungen, eine Listenregel würde eine Verfahrensfamilie bevorzugen. Das erste und das letzte Verfahren der Liste stehen als Gegenprobe dabei.
* **Messung:** 60 Labyrinthe (Seeds 100 bis 159), zwei Datenziehungen (Daten-Seed 7 × Labyrinth + 1 und + 11), für zwei Datenlagen fünf Ziehungen. Alle Zahlen liegen als CSV unter `messdaten/` und lassen sich mit `dqo_messung.py` neu rechnen.

## Befunde (gemessen, keine Behauptungen)

Mittel über 60 Labyrinthe, Datenziehung 1, gap. „K“ = Nachmachen, „P“ = Pessimismus (Abzug 3).

| Fahrer (gap) | K 500 | K 10 000 | K 50 000 | P 500 | P 10 000 | P 50 000 |
|---|---|---|---|---|---|---|
| Zufall (1,000) | 1,124 | 1,123 | 1,124 | 0,868 | 0,031 | 0,001 |
| Experte ε = 0,2 (0,042) | 0,007 | 0,000 | 0,000 | 0,005 | 0,000 | 0,000 |
| Experte ε = 0,8 (0,498) | 0,663 | 0,001 | 0,000 | 0,005 | 0,000 | 0,000 |
| Mischung 10 % Experte (0,904) | 1,101 | 0,824 | 0,258 | 0,327 | 0,001 | 0,000 |
| Mischung 50 % Experte (0,521) | 0,456 | 0,021 | 0,004 | 0,020 | 0,000 | 0,000 |
| feste Fehler q = 0,25 (0,344) | 0,577 | 0,562 | 0,562 | 0,104 | 0,009 | 0,004 |
| feste Fehler q = 0,40 (0,549) | 0,843 | 0,831 | 0,831 | 0,309 | 0,054 | 0,022 |
| sicher falsch δ = 0,15 (0,263) | 0,464 | 0,449 | 0,449 | 0,025 | 0,001 | 0,001 |

* **Zweite Datenziehung:** In allen 60 Zellen (15 Fahrerarten mal 4 Datenmengen) fällt der Vergleich Nachmachen gegen Pessimismus gleich aus (Unterschied unter 0,01 oder dasselbe Vorzeichen).
* **Kernbotschaft: Nachmachen kopiert die Mehrheit, Pessimismus liest die Belohnung. Nachmachen genügt, wenn die Mehrheit in jedem Feld richtig ist und jedes Feld oft genug vorkommt; bei Zufallsfahrten und festen Fehlern genügt es auf keiner gemessenen Datenmenge. Pessimismus mit Abzug 3 (Nie-Gesehenes zählt −100, ist aber nicht verboten) kommt dort mit genug Daten nahe null, sofern die richtige Richtung im Fahrtenbuch vorkommt.**
* **Nachmachen genügt** bei Experte ε = 0,8 mit 10 000 Übergängen (gap 0,001) und bei der Mischung mit 90 % Experte schon mit 500 (0,034).
* **Pessimismus mit genug Daten:** bei Zufallsfahrten und festen Fehlern und 10 000 Übergängen zwischen 0,001 und 0,061 (Zufall, fünf Ziehungen: 0,027 bis 0,061; feste Fehler q = 0,40: 0,054, bei 50 000 noch 0,022).
* **Nie Gesehenes wird trotzdem gewählt** (60 Labyrinthe, Datenziehung 1): Zufallsfahrten, 500 Übergänge: in 50 von 60 Datensätzen (715 von 2 243 beobachteten Feldern), 2 000 Übergänge: in 26 von 60; feste Fehler q = 0,25, 500: in 8 von 60; Experte ε = 0,2, 500: in keinem. Wählt man dort mit denselben Werten nur unter den gesehenen Richtungen, liegt der gap bei Zufall 500 bei 0,882 statt 0,868, bei Zufall 2 000 bei 0,483 statt 0,434, bei q = 0,40 und 2 000 bei 0,092 statt 0,101. Wo Nie-Gesehenes 0 zählt (Startwert 0), ist es verlockend: Experte ε = 0,2, 500: in 60 von 60 Datensätzen, gap 1,030 statt 0,612 bei Wahl nur unter Gesehenem.
* **Zufallsfahrten:** Nachmachen liegt im Mittel bei gap 1,12 bis 1,13, über 1 in 60 von 60 Labyrinthen bei N = 500, 5 000, 10 000 und 50 000, in 59 von 60 bei N = 2 000. Ursache ist die *feste* Fahrweise, die das Ziel in der Regel nie erreicht: Eine zufällig gewählte feste Politik hat im Mittel gap 1,123, höchstmöglich (nie ankommen) 1,127 (je Labyrinth 1,029 bis 1,222). Wer bei jedem Zug neu würfelt, hat gap 1; nach der Häufigkeit würfelndes Nachmachen bei N = 5 000 hat 1,013 ± 0,007 (Standardfehler).
* **Fünf Datenziehungen (kleinstes und größtes Mittel).** Zufall: Nachmachen 1,117 bis 1,126 (über alle N), Pessimismus 0,836 bis 0,949 (500), 0,434 bis 0,516 (2 000), 0,027 bis 0,061 (10 000), 0,001 bis 0,004 (50 000). Feste Fehler q = 0,25: Nachmachen 0,524 bis 0,624, Pessimismus 0,031 bis 0,107 (500), 0,005 bis 0,053 (2 000), 0,001 bis 0,009 (10 000).
* **Feste Fehler ohne Rauschen** (ε = 0, der Fahrer fährt immer gleich): Pessimismus hilft nicht erkennbar, weil die richtige Richtung fehlt. Bei q = 0,25 und N = 50 000: Nachmachen 0,562, Pessimismus 0,556 (mit Rauschen 0,2: 0,004).
* **Belohnung anders geschrieben** (Schritt 0 statt −1, gleiche Wege): Nachmachen und das Planen ohne Abzug, bei dem Nie-Gesehenes den schlechtesten Wert zählt, liefern in allen geprüften Datensätzen denselben gap, der Abzug nicht: Zufall, N = 2 000: Pessimismus 0,434 gegen 0,618; feste Fehler q = 0,25: 0,053 gegen 0,147. Unter der zweiten Schreibweise zählt Nie-Gesehenes 0 statt −100; der Abzug drückt dann viele gesehene Richtungen darunter (Zufall, N = 2 000: nie Gesehenes wird in 59 von 60 Datensätzen gewählt).

### Können die Daten selbst entscheiden?

Rückstand auf das beste von 17 Verfahren (braucht die Lösung), Mittel über die zwölf Fahrerarten des Hauptgitters (Zufall, Experte, Mischung, „sicher falsch“; ohne „feste Fehler“), drei Datenmengen (500, 2 000, 10 000) und 60 Labyrinthe; 1. / 2. Ziehung:

| Weg | Rückstand |
|---|---|
| fester Abzug 3 | 0,003 / 0,003 |
| die Daten wählen (Zufallsschlüssel) | 0,064 / 0,059 |
| die Daten wählen, nur zwischen den Abzugsstufen | 0,018 / 0,018 |
| planen ohne Abzug | 0,041 / 0,033 |
| nachmachen | 0,316 / 0,311 |
| bei Gleichstand das erste der Liste | 0,015 / 0,015 |
| bei Gleichstand das letzte der Liste | 0,058 / 0,063 |
| bei Gleichstand das beste (braucht die Lösung) | 0,011 / 0,010 |
| bei Gleichstand das schlechteste | 0,134 / 0,123 |

* Oft bewerten mehrere Verfahren gleich (57 % / 59 % der Datensätze), und in 15 % / 16 % aller Datensätze fällt der wahre gap darin um mehr als 0,01 auseinander.
* Im Mittel je Fahrerart und Datenmenge (45 Lagen, auch mit festen Fehlern) lag der feste Abzug höchstens 0,019 hinter dem besten Verfahren (Mittel beider Ziehungen; je Ziehung höchstens 0,027), und die Wahl durch die Daten war in keiner Lage und Ziehung um mehr als 0,002 besser als der feste Abzug, unter keiner der drei Regeln (gewürfelt: nie besser; „erstes der Liste“: in 2 von 90 Lage-Ziehungen darunter, höchstens um 0,002; „letztes“: in 1). In einzelnen Datensätzen (5 400) war sie um mehr als 0,01 besser in 0,7 bis 0,9 % und schlechter in 9,2 bis 16,5 % der Fälle, je nach Regel (gewürfelt: 0,7 % und 13,9 %).
* Die 0,003 sind ein Mittel mit vielen leichten Datensätzen (bei 83 % / 81 % liegt das beste Verfahren unter 0,01): in den schwierigen (bestes mindestens 0,05) liegt der feste Abzug 0,016 / 0,021 dahinter, im größten Einzelfall 0,69.
* Ein Start, der den Unterschied gut zeigt (feste Fehler q = 0,25, N = 500, ausgesucht): bestes 0,092, fester Abzug 0,097, planen ohne Abzug 0,173, Nachmachen 0,600, Daten wählen 0,255 (0,192 bis 0,328 über die Schlüssel; erstes der Liste 0,169, letztes 0,343). Bei N = 2 000 schrumpft der Unterschied: fester Abzug 0,031, Daten wählen 0,053.
* **Die Wahl durch die Daten kann stark an der Gleichstandsregel hängen, vor allem bei wenig Daten.** Von 120 Datensätzen (60 Labyrinthe, 2 Ziehungen) bewertet die Kreuzprüfung bei Zufallsfahrten mit 500 Übergängen in 120 alle 17 Verfahren gleich (−100: keines erreicht im Modell der Prüfhälfte das Ziel), mit 2 000 noch in 111; dort ist die Wahl reines Würfeln bzw. reine Listenreihenfolge. Beispiel Zufall, 2 000: gewürfelt 0,706, erstes 0,478, letztes 0,496, fester Abzug 0,475.

## Ehrliche Grenzen

1. Alle Zahlen gelten für das 8 × 8-Raster, Rutschen 0,1, die Belohnung oben, γ = 0,99, 60 Labyrinthe und N = 500 bis 50 000 (Verfahrenswahl bis 10 000). Keine Gefahrzellen, keine Näherung.
2. Ein **breites Raster** (60 Aufgaben, 6 bis 12 Zeilen, Rutschen 0 bis 0,2) ist nur eine Richtungsprobe: Pessimismus ist dort im Mittel in keiner gemessenen Lage (2 000 und 10 000 Übergänge) schlechter als Nachmachen, bei Experten mit ε bis 0,5 praktisch gleichauf; bei Zufallsfahrten ist er auch bei 10 000 Übergängen noch bei 0,459 (Nachmachen 1,094), also nicht „nahe null“.
3. „Experte: Nachmachen genügt“ gilt für ε ≤ 0,5 ab N = 2 000 und für ε = 0,2 schon ab 500; bei ε = 0,8 und wenig Daten ist Nachmachen deutlich schlechter.
4. Bei Mischungen ist Pessimismus im Mittel besser, praktisch relevant (Unterschied über 0,01 in den meisten Labyrinthen) bei 50 % Experte nur bis N = 10 000, bei 10 % Experte bis N = 50 000.
5. Feste Fehler: Nachmachen bleibt auf seinem Wert; Pessimismus lernt den Fehler weg, **wenn die richtige Richtung im Fahrtenbuch vorkommt**.
6. Der Pessimismus hier ist ein Zählabzug, kein CQL. Die Garantie von BCQ (mindestens so gut wie das Verhalten) wird nicht behauptet.
7. Der Abzug steht in **Belohnungseinheiten**: Alle Belohnungen mal k bei festem c wirkt wie c / k bei unveränderter Belohnung.
8. Der Abzug 3 wurde **mit der Lösung** auf anderen Labyrinthen derselben Art gewählt. „Die Wahl durch die Daten war nicht (um mehr als 0,002) besser“ gilt nur im Mittel je Lage und nur für diesen Aufbau (17 Verfahren, Fitted Q Evaluation, die drei Gleichstandsregeln ohne Lösung, Vergleichswert c = 3).
9. Die mittlere Rendite je Fahrt erkennt nicht verlässlich, ob Nachmachen genügt: Sie erreicht eine ausgewogene Trefferquote von 0,78 (Schwelle auf 30 anderen Labyrinthen), bei 15 % sicher falschen Feldern erkennt sie nur 125 von 220 Fällen, in denen Nachmachen deutlich schlechter ist. Andere Maße der Logdaten sind hier nicht nachgewiesen.
10. Theoriearbeiten geben Raten und Schranken, keine Rasterwerte.
11. Die Zahlen schwanken mit der Datenziehung (siehe fünf Ziehungen oben).
12. Die Brücke zur Demo [Verhaltensklonen](https://github.com/sebastianhanisch-net/verhaltensklonen-demo) vergleicht keine Zahlen: anderer Versuchsaufbau, anderes Maß.

## Quellen

Die folgenden Arbeiten sind hier nur als Einordnung genannt. Titel, Autoren und Jahr sind an den arXiv-Übersichtsseiten geprüft (Zusammenfassung, nicht der Volltext). Keine Zahl daraus steht im Code.

* Rashidinejad, Zhu, Ma, Jiao, Russell (2021), Bridging Offline Reinforcement Learning and Imitation Learning: A Tale of Pessimism, arXiv 2103.12021 (ein Pessimismus-Verfahren liegt zwischen Nachmachen und gewöhnlichem Offline-RL, ohne die Datenzusammensetzung zu kennen).
* Kumar, Hong, Singh, Levine (2022), When Should We Prefer Offline Reinforcement Learning Over Behavioral Cloning?, arXiv 2204.05618.
* Fujimoto, Meger, Precup (2019), Off-Policy Deep Reinforcement Learning without Exploration (BCQ), arXiv 1812.02900.
* Paine u. a. (2020), Hyperparameter Selection for Offline Reinforcement Learning, arXiv 2007.09055.

## Verifikation

* **Handrechnung** (Gang mit vier Feldern, elf Züge) gegen Bruchrechnung.
* **Eigenschaften** aus den Definitionen (Würfeln hat gap 1, Abzug 0 ist das Planen mit −100 für Unbelegtes, Belohnung mal k entspricht Abzug durch k, beim Nachmachen ist die Reihenfolge der Fahrten egal, Gleichstandsregel an festen Nummern).
* **Zweite Rechnung:** eigene Wertiteration aus den rohen Übergängen gegen die Planung und die Kreuzprüfung.
* **Bitgleichheit:** 12 Zellen mit 7 Verfahren und 3 Zellen mit 17 Verfahren gegen fest gespeicherte Werte, Prüfsummen der Datensätze und der Kern-Dateien.
* **Zahlen:** die Werte der Tabellen und die meisten Einzelwerte dieser Datei gegen die CSV; `gitter.csv`, `auswahl.csv` und `unbelegt.csv` werden stichprobenweise neu gerechnet.

## Dateistruktur

```
app.py                  Streamlit-App (drei Reiter)
dqo_welt.py             Aufgaben (8 x 8, breites Raster, Beispielwelt 908)
dqo_daten.py            Fahrerarten und Logdaten
dqo_verfahren.py        Nachmachen, Pessimismus, Vergleichsverfahren
dqo_auswahl.py          17 Verfahren, Kreuzprüfung, Gleichstandsregel
dqo_messung.py          rechnet messdaten/*.csv
dqo_evaluation.py       liest die CSV, Urteile, Live-Rechnung
dqo_zahlen.py           Kennzahlen aus den CSV
dqo_hand.py             Handrechnung
dqo_constants.py, dqo_presets.py, dqo_layout.py, dqo_visualization.py
rw_logdaten.py, rw_welt.py, rw_loeser.py, rw_rng.py   gemeinsamer Datenkern (unverändert übernommen)
messdaten/              vorgerechnete Messungen
tests/
```

## Bewusst nicht umgesetzt

* Kein Netz, keine Näherung: nur gezählte Tabellen, damit die Lösung exakt bekannt ist.
* Kein CQL und kein BCQ als Verfahren.
* Keine Skala relativ zur Belohnungsspanne und kein eigener Reiter für die Belohnung.
* Keine Live-Rechnung aller 17 Verfahren; Reiter 3 zeigt vorgerechnete Mittel.

## Lokal ausführen

```
pip install -r requirements.txt
streamlit run app.py
```

Die Messungen neu rechnen (ein Kern, rund 20 Minuten):

```
python dqo_messung.py
```

## Tests ausführen

```
pip install -r requirements-dev.txt
python -m pytest tests/
```

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).

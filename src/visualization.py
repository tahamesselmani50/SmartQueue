import csv
from pathlib import Path

import cv2
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.subplots import make_subplots

from src.heatmap import WaitingHeatmap
from src.queue_events import QueueEvents


CONGESTION_LEVELS = {"FAIBLE": 1, "MODEREE": 2, "ELEVEE": 3}


class VideoAnalytics:
    def __init__(self, width: int, height: int) -> None:
        self.heatmap = WaitingHeatmap(width, height)
        self.reference_frame: NDArray | None = None
        self.rows: list[tuple[float, int, str | None]] = []
        self.previous_positions: list[tuple[float, float]] = []

    def observe(
        self,
        frame: NDArray,
        timestamp: float,
        waiting_positions: list[tuple[float, float]],
        waiting_count: int,
        congestion: str | None,
    ) -> None:
        if self.reference_frame is None:
            self.reference_frame = frame.copy()

        if self.rows:
            elapsed = timestamp - self.rows[-1][0]
            self.heatmap.add(self.previous_positions, elapsed)

        self.rows.append((timestamp, waiting_count, congestion))
        self.previous_positions = waiting_positions.copy()

    def write(self, folder: Path, events: QueueEvents) -> None:
        if self.reference_frame is None:
            raise RuntimeError("Aucune image analysée pour les graphiques.")

        folder.mkdir(parents=True, exist_ok=True)

        image = self.heatmap.render(self.reference_frame)
        if not cv2.imwrite(str(folder / "heatmap-attente.png"), image):
            raise RuntimeError("Impossible d'enregistrer la carte de chaleur.")

        with (folder / "historique.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(("temps_video_s", "personnes_en_attente", "congestion"))
            for timestamp, count, congestion in self.rows:
                writer.writerow((f"{timestamp:.3f}", count, congestion or ""))

        events.write_waiting_summary(folder / "attente-par-piste.csv")
        self.figure(events).write_html(
            str(folder / "historique.html"),
            include_plotlyjs=True,
        )

    def figure(self, events: QueueEvents) -> go.Figure:
        times = [row[0] for row in self.rows]
        counts = [row[1] for row in self.rows]
        figure = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            subplot_titles=(
                "Personnes dans la zone d'attente",
                "Événements confirmés",
                "Niveau de congestion",
                "Temps d'attente mesurés",
            ),
        )

        figure.add_trace(
            go.Scatter(x=times, y=counts, name="En attente", line_shape="hv"),
            row=1, col=1,
        )

        available = []
        if {"entry", "waiting"} <= events.zones.keys():
            available.append(("ENTREE", "Entrées"))
        if "exit" in events.zones:
            available.append(("SORTIE", "Sorties"))
        if {"service", "exit", "waiting"} <= events.zones.keys():
            available.append(("ABANDON_CONFIRME", "Abandons"))

        for event_name, label in available:
            event_times = sorted(
                time for time, _, event, _ in events.rows if event == event_name
            )
            figure.add_trace(
                go.Scatter(
                    x=[times[0], *event_times, times[-1]],
                    y=[0, *range(1, len(event_times) + 1), len(event_times)],
                    name=label,
                    line_shape="hv",
                ),
                row=2, col=1,
            )

        levels = [CONGESTION_LEVELS[level] if level is not None else None
                  for _, _, level in self.rows]
        if any(level is not None for level in levels):
            figure.add_trace(
                go.Scatter(x=times, y=levels, name="Congestion", line_shape="hv"),
                row=3, col=1,
            )
            figure.update_yaxes(
                tickvals=[1, 2, 3],
                ticktext=["Faible", "Modérée", "Élevée"],
                row=3, col=1,
            )

        waits = [
            (time, wait)
            for time, _, event, wait in events.rows
            if event == "DEBUT_SERVICE" and wait is not None
        ]
        if waits:
            figure.add_trace(
                go.Scatter(
                    x=[time for time, _ in waits],
                    y=[wait for _, wait in waits],
                    mode="markers",
                    name="Attente complète",
                ),
                row=4, col=1,
            )
        else:
            figure.add_annotation(
                x=0.5, y=0.5,
                xref="x4 domain", yref="y4 domain",
                text="Aucune durée d'attente complète observée.",
                showarrow=False,
            )

        title = "SmartQueue AI — Historique vidéo"
        if "exit" not in events.zones:
            title += "<br><sup>Sorties et abandons non évaluables pour cette scène</sup>"
        elif "service" not in events.zones:
            title += "<br><sup>Abandons non évaluables pour cette scène</sup>"

        figure.update_layout(title=title, height=900, template="plotly_white")
        figure.update_yaxes(title_text="Personnes", row=1, col=1)
        figure.update_yaxes(title_text="Cumul", row=2, col=1)
        figure.update_yaxes(title_text="Secondes", row=4, col=1)
        figure.update_xaxes(title_text="Temps vidéo (s)", row=4, col=1)
        return figure

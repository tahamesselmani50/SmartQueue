import base64
import hashlib
import json
from html import escape
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.video_processor import process_video
from src.zone_canvas import zone_canvas
from src.zone_manager import read_reference_frame
from src.zone_suggestion import suggest_waiting_zone


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
CONFIG = ROOT / "config"
WORK = ROOT / "outputs" / "streamlit"
AIRPORT = DATASET / "development" / "queue-management-demo.mp4"
STATISTICS = ROOT / "outputs" / "statistics"
ALERT_CONFIG = CONFIG / "alertes.json"
VIDEO_TYPES = {".mp4", ".avi"}
ZONE_LABELS = {
    "entry": "Entrée",
    "waiting": "Attente",
    "service": "Service",
    "exit": "Sortie",
}

st.set_page_config(page_title="SmartQueue AI", layout="wide", initial_sidebar_state="expanded")
st.html(ROOT / ".streamlit" / "interface.css")


def page_header(title: str, detail: str | None = None, status: str | None = None, ready: bool = False) -> None:
    subtitle = f"<p>{escape(detail)}</p>" if detail else ""
    status_class = "sq-status ready" if ready else "sq-status"
    badge = f'<span class="{status_class}">{escape(status)}</span>' if status else ""
    st.html(f'<header class="sq-hero"><div><h1>{escape(title)}</h1>{subtitle}</div>{badge}</header>')


def source_label(source: Path) -> str:
    if source == AIRPORT:
        return "Aéroport · vidéo de référence"
    if source.name == "file-cafeteria-seq26.mp4":
        return "Cafétéria · importée" if source.is_relative_to(WORK) else "Cafétéria · jeu de données"
    return source.name


def go_to(page: str) -> None:
    st.session_state["navigation"] = page


def source_key(source: Path) -> str:
    relative_path = source.relative_to(ROOT).as_posix()
    return hashlib.sha256(relative_path.encode()).hexdigest()[:16]


def list_sources() -> list[Path]:
    return sorted(
        path
        for folder in (DATASET, WORK / "uploads")
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_TYPES
    )


def config_path(source: Path) -> Path:
    if source == AIRPORT:
        return CONFIG / "aeroport-zones.json"
    return CONFIG / "streamlit" / f"{source_key(source)}-zones.json"


def video_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Vidéo illisible : {path.name}")
        return max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        capture.release()


def latest_result(source: Path) -> dict[str, Path] | None:
    runs = WORK / "analyses" / source_key(source)
    completed = list(runs.glob("*/complete.json"))
    if completed:
        run = max(completed, key=lambda path: path.stat().st_mtime_ns).parent
        return {
            "video": run / "annotee.mp4",
            "stats": run / "historique",
            "events": run / "evenements.csv",
        }

    if source == AIRPORT:
        stats = STATISTICS / "aeroport-analyse"
        if (stats / "historique.csv").is_file():
            return {
                "video": ROOT / "outputs" / "videos" / "aeroport-analytique.mp4",
                "stats": stats,
                "events": STATISTICS / "aeroport-evenements-zones-corrigees.csv",
            }
    return None


def import_and_analyze(source: Path | None) -> None:
    page_header("Importer et analyser", "Importer un fichier vidéo ou analyser la vidéo sélectionnée.")
    import_column, analysis_column = st.columns(2)
    with import_column:
        with st.container(border=True, key="sq-panel-import"):
            st.subheader("Importer une vidéo")
            upload = st.file_uploader("Fichier vidéo", type=["mp4", "avi"])
            add_video = st.button("Ajouter cette vidéo", disabled=upload is None)

    if upload is not None and add_video:
        name = Path(upload.name).name
        if Path(name).suffix.lower() not in VIDEO_TYPES:
            st.error("Choisis un fichier MP4 ou AVI.")
            return
        payload = upload.getbuffer()
        digest = hashlib.sha256(payload).hexdigest()[:16]
        path = WORK / "uploads" / digest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.write_bytes(payload)
        st.session_state["next_source"] = path
        st.rerun()

    with analysis_column, st.container(border=True, key="sq-panel-analysis"):
        st.subheader("Vidéo sélectionnée")
        if source is None:
            st.info("Importe une vidéo ou sélectionne un fichier dans la barre latérale.")
            return
        st.write(source_label(source))
        st.caption(source.name)
        zones = config_path(source)
        if not zones.is_file():
            st.info("Enregistre la zone d’attente pour lancer l’analyse.")
            st.button("Configurer les zones", type="primary", on_click=go_to, args=("Configurer les zones",))
            return

        st.caption("Détection YOLO11n · suivi ByteTrack")
        run_analysis = st.button("Analyser la vidéo", type="primary")
        if latest_result(source) is not None:
            st.button("Voir la dernière analyse", on_click=go_to, args=("Statistiques",))

    if run_analysis:
        folder = WORK / "analyses" / source_key(source) / uuid4().hex
        progress = st.progress(0.0, text="Chargement de YOLO11n et ByteTrack")

        def report(done: int, total: int | None) -> None:
            if total:
                progress.progress(min(done / total, 1.0), text=f"{done}/{total} images")
            else:
                progress.progress(0.0, text=f"{done} images traitées")

        try:
            process_video(
                source=source,
                output=folder / "annotee.mp4",
                max_frames=None,
                tracker="bytetrack",
                zones=zones,
                events_csv=folder / "evenements.csv",
                alerts_config=ALERT_CONFIG,
                analytics_dir=folder / "historique",
                progress_callback=report,
            )
            (folder / "complete.json").write_text("{}", encoding="utf-8")
        except (RuntimeError, OSError, ValueError, cv2.error) as error:
            st.error(str(error))
        else:
            progress.progress(1.0, text="Analyse terminée")
            st.success("Les résultats sont disponibles dans Statistiques.")


def configure_zones(source: Path) -> None:
    page_header("Configurer les zones", source_label(source))
    path = config_path(source)
    config = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}
    key = source_key(source)
    last_frame = video_frame_count(source) - 1
    reference = min(config.get("reference_frame", 0), last_frame)
    frame_index = 0
    image_column, zone_column, optional_column = st.columns([1, 1, 1.4])
    with image_column:
        if last_frame:
            frame_index = int(st.number_input(
                "Image de référence", min_value=0, max_value=last_frame, value=reference,
                step=1, key=f"frame-{key}",
            ))

    frame = read_reference_frame(source, frame_index)
    height, width = frame.shape[:2]
    draft_key = f"zones-{key}"
    if draft_key not in st.session_state:
        st.session_state[draft_key] = config.get("zones", {}).copy()
    zones = st.session_state[draft_key]

    with zone_column:
        active = st.selectbox("Zone à dessiner", list(ZONE_LABELS), format_func=ZONE_LABELS.get)
    with optional_column:
        provisional = st.multiselect(
            "Zones provisoires",
            options=["service", "exit"],
            default=config.get("provisional_zones", ["service", "exit"]),
            format_func=ZONE_LABELS.get,
            key=f"provisional-{key}",
            help="Garde une zone provisoire si le passage correspondant est hors champ.",
        )
    def save_zones() -> None:
        payload = {
            **config,
            "video": source.name,
            "provisional_zones": [name for name in provisional if name in zones],
            "resolution": {"width": width, "height": height},
            "reference_frame": frame_index,
            "zones": zones,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.stem}-{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        st.success(f"Configuration enregistrée dans {path.relative_to(ROOT)}.")

    st.subheader("Suggestion automatique")
    st.caption("Analyse jusqu’à la première minute pour repérer où les personnes s’arrêtent puis avancent.")
    suggestion_key = f"waiting-suggestion-{key}-{source.stat().st_mtime_ns}"
    if st.button("Proposer automatiquement la zone d’attente"):
        progress = st.progress(0.0, text="Recherche des trajectoires dans la vidéo")

        def show_progress(done: int, total: int) -> None:
            progress.progress(min(done / total, 1.0), text=f"{done}/{total} images analysées")

        try:
            st.session_state[suggestion_key] = suggest_waiting_zone(source, show_progress)
        finally:
            progress.empty()

    if suggestion_key in st.session_state:
        suggestion = st.session_state[suggestion_key]
        if suggestion is None:
            st.warning(
                "Aucune file unique n’a pu être isolée. "
                "Tu peux choisir une autre vidéo ou dessiner la zone d’attente."
            )
        else:
            polygon = np.asarray(suggestion.polygon, dtype=np.int32)
            yellow = (0, 220, 255)
            tint = frame.copy()
            cv2.fillPoly(tint, [polygon], yellow)
            preview = cv2.addWeighted(frame, 0.78, tint, 0.22, 0)
            cv2.polylines(preview, [polygon], True, yellow, 3, cv2.LINE_AA)
            st.image(
                preview, channels="BGR",
                caption=f"Contour proposé à partir de {suggestion.supporting_tracks} pistes.",
            )
            if st.button("Appliquer et enregistrer la zone proposée"):
                zones["waiting"] = suggestion.polygon
                save_zones()

    st.subheader("Ajustement des zones")
    st.caption("Clique sur le contour de la zone, puis sur Valider le polygone.")

    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("Impossible de préparer l'image de référence.")
    image = "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode()
    canvas_key = f"canvas-{key}-{frame_index}-{active}"
    error_key = f"zone-error-{key}"

    def store_polygon() -> None:
        points = st.session_state[canvas_key].polygon["points"]
        contour = np.asarray(points, dtype=np.int32)
        if len(set(map(tuple, points))) < 3 or cv2.contourArea(contour) <= 0:
            st.session_state[error_key] = "Dessine au moins trois sommets qui forment une surface."
            return
        st.session_state[draft_key][active] = points
        st.session_state.pop(error_key, None)

    zone_canvas(
        data={
            "image": image, "width": width, "height": height,
            "active": active, "zones": zones,
        },
        default={"polygon": None},
        key=canvas_key,
        on_polygon_change=store_polygon,
    )
    if error_key in st.session_state:
        st.warning(st.session_state[error_key])

    ready_count = sum(name in zones for name in ZONE_LABELS)
    st.caption(f"{ready_count}/4 zones prêtes. La zone Attente suffit pour lancer le comptage.")
    if st.button("Enregistrer les zones", type="primary", disabled="waiting" not in zones):
        save_zones()


def airport_review(source: Path) -> tuple[dict, Path, Path] | None:
    if source != AIRPORT:
        return None
    folder = ROOT / "evaluation" / "aeroport"
    manifest = folder / "comptage-revu.json"
    counts = folder / "comptage-revu.csv"
    video = ROOT / "outputs" / "videos" / "aeroport-comptage-revu.mp4"
    if not all(path.is_file() for path in (manifest, counts, video)):
        return None
    review = json.loads(manifest.read_text(encoding="utf-8"))
    zones = json.loads(config_path(source).read_text(encoding="utf-8-sig"))["zones"]
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if review["source_sha256"] != digest or review["zone_attente"] != zones["waiting"]:
        return None
    return review, counts, video


def show_airport_review(source: Path, dashboard_only: bool, review: dict, counts: Path, video: Path) -> None:
    page_header(
        "Tableau de bord" if dashboard_only else "Statistiques",
        source_label(source), "Comptage revu sur la vidéo", ready=True,
    )
    data = pd.read_csv(counts, sep=";")
    duration = review["images"] / review["fps"]
    possible = data.loc[data["minimum"] != data["maximum"]]
    uncertain = sum((possible["fin_s_exclue"] - possible["début_s"]))
    minimum, maximum = data["minimum"].max(), data["maximum"].max()
    peak, runtime, frames, transitions = st.columns(4)
    peak.metric("Pic de la file", str(minimum) if minimum == maximum else f"{minimum} à {maximum}", border=True)
    runtime.metric("Durée de la vidéo", f"{duration:.1f} s".replace(".", ","), border=True)
    frames.metric("Images de la vidéo", review["images"], border=True)
    transitions.metric("Transitions incertaines", f"{uncertain:.1f} s".replace(".", ","), border=True)

    if dashboard_only:
        timeline, media = st.columns([1.8, 1])
    else:
        timeline, media = st.tabs(["Évolution de la file", "Vidéo corrigée"])
    with timeline, st.container(border=True, key="sq-panel-revue"):
        st.subheader("Évolution de la file")
        when = [*data["début_s"], duration]
        low = [*data["minimum"], data["minimum"].iloc[-1]]
        high = [*data["maximum"], data["maximum"].iloc[-1]]
        chart = go.Figure()
        chart.add_scatter(x=when, y=low, name="Minimum observé", line={"shape": "hv", "color": "#087c70"})
        chart.add_scatter(
            x=when, y=high, name="Maximum possible", line={"shape": "hv", "color": "#5686ae"},
            fill="tonexty", fillcolor="rgba(54, 116, 189, 0.19)",
        )
        chart.update_layout(height=300, margin={"t": 12, "b": 8}, xaxis_title="Temps vidéo (s)", yaxis_title="Personnes")
        chart.update_yaxes(dtick=1, rangemode="tozero")
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
        st.caption("La fourchette signale un passage dont le franchissement est partiellement masqué.")
        if not dashboard_only:
            st.dataframe(data, hide_index=True, width="stretch", column_config={
                "début_s": "Début (s)", "fin_s_exclue": "Fin (s)", "observation": "Observation",
            })
            st.download_button("Télécharger le relevé", counts.read_bytes(), counts.name, "text/csv")

    with media, st.container(border=True, key="sq-panel-video-revue"):
        st.subheader("Vidéo corrigée")
        if dashboard_only:
            first_peak = int(data.loc[data["minimum"].idxmax(), "début_s"] * review["fps"])
            st.image(read_reference_frame(video, first_peak), channels="BGR", width="stretch")
            st.button("Voir les statistiques", type="primary", on_click=go_to, args=("Statistiques",))
        else:
            st.video(video)
            st.download_button("Télécharger la vidéo corrigée", video.read_bytes(), video.name, "video/mp4")


def show_results(source: Path, dashboard_only: bool) -> None:
    review = airport_review(source)
    if review is not None:
        mode = st.sidebar.radio("Comptage de l’aéroport", ["Revu sur la vidéo", "Automatique"])
        if mode == "Revu sur la vidéo":
            show_airport_review(source, dashboard_only, *review)
            return

    result = latest_result(source)
    page_header(
        "Tableau de bord" if dashboard_only else "Statistiques",
        source_label(source),
        "Analyse disponible" if result else "En attente d’analyse",
        ready=result is not None,
    )
    if result is None:
        st.info("Lance une analyse pour afficher les résultats de cette vidéo.")
        st.button("Importer et analyser", type="primary", on_click=go_to, args=("Importer et analyser",))
        return

    history_path = result["stats"] / "historique.csv"
    history = pd.read_csv(history_path, sep=";")
    people = history["personnes_en_attente"]
    duration = float(history["temps_video_s"].iloc[-1])
    peak, average, runtime, frames = st.columns(4)
    peak.metric("Pic de la file", f"{people.max():g}", border=True)
    average.metric("Personnes en file, en moyenne", f"{people.mean():.1f}".replace(".", ","), border=True)
    runtime.metric("Durée analysée", f"{duration:.1f} s".replace(".", ","), border=True)
    frames.metric("Images analysées", f"{len(history):,}".replace(",", " "), border=True)

    if dashboard_only:
        video = result["video"]
        if video.is_file():
            timeline, preview = st.columns([1.8, 1])
            with timeline:
                show_queue_chart(history)
            with preview, st.container(border=True, key="sq-panel-preview"):
                st.subheader("Aperçu de la vidéo")
                frame_index = min(video_frame_count(video) - 1, int(people.idxmax()))
                st.image(read_reference_frame(video, frame_index), channels="BGR", width="stretch")
                peak_time = f"{history['temps_video_s'].iloc[frame_index]:.1f}".replace(".", ",")
                st.caption(f"Image au pic de la file · {peak_time} s")
                st.button("Voir les statistiques", type="primary", on_click=go_to, args=("Statistiques",))
        else:
            show_queue_chart(history)
        return

    overview_tab, media_tab, waiting_tab, events_tab, downloads_tab = st.tabs([
        "Évolution de la file", "Vidéo et carte de chaleur", "Attente par piste", "Événements", "Exports",
    ])
    with overview_tab:
        show_queue_chart(history)
    with media_tab:
        video_column, heatmap_column = st.columns([1.4, 1])
        with video_column, st.container(border=True, key="sq-panel-video"):
            st.subheader("Vidéo annotée")
            video = result["video"]
            if video.is_file():
                last = video_frame_count(video) - 1
                index = st.slider("Image de la vidéo annotée", 0, last, 0) if last else 0
                st.image(read_reference_frame(video, index), channels="BGR", width="stretch")
            else:
                st.info("La vidéo annotée est indisponible pour cette analyse.")
        with heatmap_column, st.container(border=True, key="sq-panel-heatmap"):
            st.subheader("Carte de chaleur")
            heatmap = result["stats"] / "heatmap-attente.png"
            if heatmap.is_file():
                st.image(str(heatmap), caption="Présence dans la zone d’attente", width="stretch")
            else:
                st.info("Aucune carte de chaleur pour cette analyse.")
    with waiting_tab:
        show_waiting_table(result["stats"] / "attente-par-piste.csv")
    with events_tab:
        st.subheader("Événements observés")
        if result["events"].is_file():
            events = pd.read_csv(result["events"], sep=";")
            st.dataframe(events, hide_index=True, width="stretch", column_config={
                "temps_video_s": st.column_config.NumberColumn("Temps vidéo (s)", format="%.2f"),
                "id_piste": "Piste",
                "evenement": "Événement",
                "attente_s": st.column_config.NumberColumn("Attente (s)", format="%.1f"),
            })
        else:
            st.info("Aucun journal d’événements pour cette analyse.")
    with downloads_tab:
        st.subheader("Télécharger les résultats")
        exports = (
            (result["video"], "Télécharger la vidéo annotée", "video/mp4"),
            (history_path, "Télécharger l’historique du comptage", "text/csv"),
            (result["stats"] / "historique.html", "Télécharger les graphiques interactifs", "text/html"),
        )
        for path, label, mime in exports:
            if path.is_file():
                st.download_button(label, path.read_bytes(), path.name, mime)


def show_queue_chart(history: pd.DataFrame) -> None:
    with st.container(border=True, key="sq-panel-timeline"):
        st.subheader("Évolution de la file")
        graph = px.area(history, x="temps_video_s", y="personnes_en_attente", line_shape="hv")
        graph.update_traces(
            line={"color": "#087c70", "width": 2.4}, fillcolor="rgba(8, 124, 112, .12)",
            hovertemplate="%{x:.2f} s · %{y} personne(s)<extra></extra>",
        )
        graph.update_layout(
            height=295, margin={"l": 6, "r": 12, "t": 12, "b": 8},
            font={"color": "#4a6071"}, paper_bgcolor="white", plot_bgcolor="white",
        )
        graph.update_xaxes(title="Temps vidéo (s)", showgrid=False)
        graph.update_yaxes(title="Personnes", tickformat="d", gridcolor="#e7eef2", rangemode="tozero")
        st.plotly_chart(graph, width="stretch", config={"displayModeBar": False})


def show_waiting_table(waiting_path: Path) -> None:
    st.subheader("Temps d’attente par piste")
    if waiting_path.is_file():
        waiting = pd.read_csv(waiting_path, sep=";")
        if waiting.empty:
            st.info("Aucune piste n’a été confirmée dans la zone d’attente.")
        else:
            st.caption("L’attente totale est renseignée lorsque l’arrivée et le début du service ont été observés.")
            st.dataframe(waiting, hide_index=True, column_config={
                "id_piste": "Piste",
                "attente_observee_s": st.column_config.NumberColumn("Attente observée (s)", format="%.1f"),
                "attente_totale_s": st.column_config.NumberColumn("Attente totale (s)", format="%.1f"),
                "statut": "Statut",
            })
            st.download_button(
                "Télécharger les temps d’attente", waiting_path.read_bytes(),
                waiting_path.name, "text/csv",
            )
    else:
        st.info("Relance l’analyse de cette vidéo pour obtenir les temps par piste.")



def show_evaluation() -> None:
    page_header("Évaluation", "Comparaison des trackers ByteTrack et BoT-SORT")
    report = ROOT / "evaluation" / "comparaison_trackers.csv"
    if report.is_file():
        st.subheader("Vitesse et précision du comptage")
        st.dataframe(pd.read_csv(report, sep=None, engine="python"), hide_index=True, width="stretch", column_config={
            "video": "Vidéo",
            "tracker": "Tracker",
            "images": "Images traitées",
            "temps_secondes": "Traitement (s)",
            "fps": "Images par seconde",
            "mae_comptage": "Erreur moyenne de comptage",
            "images_comparees": "Images comparées",
            "images_exclues": "Images exclues",
        })
    else:
        st.info("Les résultats de la comparaison seront affichés après les essais annotés.")


with st.sidebar:
    st.html(
        '<div class="sq-brand"><span class="sq-mark" aria-hidden="true">'
        '<i></i><i></i><i></i></span><span>SmartQueue AI</span></div>'
    )
    page = st.radio("Navigation", [
        "Tableau de bord", "Importer et analyser", "Configurer les zones",
        "Statistiques", "Évaluation",
    ], key="navigation", label_visibility="collapsed")
    st.divider()

sources = list_sources()
next_source = st.session_state.pop("next_source", None)
if next_source in sources:
    st.session_state["selected_source"] = next_source

source = st.sidebar.selectbox(
    "Vidéo",
    sources,
    index=sources.index(AIRPORT) if AIRPORT in sources else (0 if sources else None),
    format_func=source_label,
    key="selected_source",
)

try:
    if page == "Importer et analyser":
        import_and_analyze(source)
    elif page == "Évaluation":
        show_evaluation()
    elif source is None:
        page_header(page)
        st.info("Ajoute une vidéo depuis la page Importer et analyser.")
    elif page == "Configurer les zones":
        configure_zones(source)
    else:
        show_results(source, dashboard_only=page == "Tableau de bord")
except (RuntimeError, OSError, ValueError, cv2.error) as error:
    st.error(str(error))

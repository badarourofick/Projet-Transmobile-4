from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="TransMobil | Prévision fiable",
    page_icon=":material/directions_bus:",
    layout="wide",
)

metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
cqr = metrics["intervals"]["cqr"]
stops = pd.read_csv(ROOT / "data" / "stops.csv")
stop_names = sorted(stops["stop_name"].dropna().astype(str).unique().tolist())


@st.cache_data(ttl=30)
def load_recent_predictions(limit: int = 8) -> pd.DataFrame:
    database = ROOT / "transmobil.db"
    with sqlite3.connect(database) as connection:
        frame = pd.read_sql_query(
            """
            SELECT origin_stop, dest_stop, departure_ts, q50, lower, upper,
                   method, created_at, prediction_id
            FROM predictions
            ORDER BY created_at DESC
            LIMIT ?
            """,
            connection,
            params=(limit,),
        )
    if frame.empty:
        return frame
    frame["q50"] = frame["q50"].round(1)
    frame["lower"] = frame["lower"].round(1)
    frame["upper"] = frame["upper"].round(1)
    frame["intervalle"] = frame["lower"].astype(str) + " – " + frame["upper"].astype(str) + " min"
    return frame

try:
    health = httpx.get(f"{API_URL}/health", timeout=2.0)
    api_online = health.status_code == 200
except httpx.HTTPError:
    api_online = False

try:
    coverage_response = httpx.get(f"{API_URL}/coverage", timeout=3.0)
    coverage_response.raise_for_status()
    live_status = coverage_response.json()
except httpx.HTTPError:
    live_status = {
        "coverage": cqr["coverage"],
        "target": 0.90,
        "prediction_count": 0,
        "alert": cqr["coverage"] < 0.85,
    }

with st.sidebar:
    st.markdown("### TransMobil")
    st.caption("Prédiction fiable des durées")
    if api_online:
        st.badge("API en ligne", icon=":material/check_circle:", color="green")
    else:
        st.badge("API indisponible", icon=":material/error:", color="red")
    st.markdown("**Modèle actif**")
    st.caption("LightGBM quantile + CQR")
    st.markdown("**Équipe projet**")
    st.caption("BADAROU ROFICK")
    st.caption("FADILOU DIENG")
    if st.button("Actualiser", icon=":material/refresh:", width="stretch"):
        st.rerun()

st.title("Centre de prévision")
st.caption("Estimation de durée, intervalle conforme à 90 % et suivi de couverture")

coverage_delta = live_status["coverage"] - live_status["target"]
with st.container(horizontal=True):
    st.metric(
        "Couverture",
        f"{live_status['coverage']:.1%}",
        delta=f"{coverage_delta:+.1%}",
        delta_description="cible 90 %",
        border=True,
    )
    st.metric(
        "Largeur moyenne",
        f"{cqr['mean_width']:.1f} min",
        delta="CQR",
        border=True,
    )
    st.metric(
        "Score Winkler",
        f"{cqr['winkler']:.1f}",
        delta="plus bas = mieux",
        border=True,
    )
    st.metric(
        "Prédictions",
        f"{live_status['prediction_count']}",
        delta="persistées",
        border=True,
    )

if live_status["alert"]:
    st.error("Couverture sous le seuil de sécurité de 85 %.", icon=":material/warning:")
else:
    st.success("Couverture dans la zone de surveillance.", icon=":material/check_circle:")

view = st.segmented_control(
    "Vue",
    options=["Prédiction", "Assistant", "Supervision"],
    default="Prédiction",
)

if view == "Prédiction":
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        with st.container(border=True):
            st.subheader("Nouvelle prédiction")
            col_origin, col_destination = st.columns(2)
            with col_origin:
                origin = st.selectbox(
                    "Arrêt de départ",
                    stop_names,
                    index=stop_names.index("Médina Marché")
                    if "Médina Marché" in stop_names
                    else 0,
                    key="origin",
                )
            with col_destination:
                destination_options = [name for name in stop_names if name != origin]
                destination = st.selectbox(
                    "Arrêt d’arrivée",
                    destination_options,
                    index=destination_options.index("Place de l'Indépendance")
                    if "Place de l'Indépendance" in destination_options
                    else 0,
                    key="destination",
                )

            date_value = st.date_input("Date du trajet", value=datetime(2025, 9, 1).date())
            departure = st.time_input("Heure de départ", value=datetime(2025, 9, 1, 8, 0).time())
            weather_labels = {
                "Sec": "sec",
                "Pluie légère": "pluie_legere",
                "Forte pluie": "forte_pluie",
                "Canicule": "canicule",
                "Vent fort": "vent_fort",
            }
            weather_label = st.selectbox(
                "Conditions météo",
                list(weather_labels),
                index=0,
                key="weather",
            )
            weather = weather_labels[weather_label]
            transport_labels = {
                "Bus": "bus",
                "Taxi": "taxi",
                "Marche": "marche",
            }
            transport_label = st.selectbox(
                "Mode de transport",
                list(transport_labels),
                index=0,
                key="transport",
            )
            transport_mode = transport_labels[transport_label]
            prediction_signature = (
                origin,
                destination,
                date_value.isoformat(),
                departure.isoformat(),
                weather,
                transport_mode,
            )
            if st.session_state.get("prediction_signature") != prediction_signature:
                try:
                    departure_ts = datetime.combine(date_value, departure)
                    response = httpx.post(
                        f"{API_URL}/predict",
                        json={
                            "origin_stop": origin,
                            "dest_stop": destination,
                            "departure": departure_ts.isoformat(),
                            "confidence": 0.90,
                            "weather": weather,
                            "transport_mode": transport_mode,
                        },
                        timeout=8.0,
                    )
                    response.raise_for_status()
                    st.session_state.prediction = response.json()
                    st.session_state.prediction_signature = prediction_signature
                except httpx.HTTPError as error:
                    st.error(f"La prédiction n’a pas pu être actualisée : {error}")

            if st.button(
                "Calculer l’intervalle",
                type="primary",
                icon=":material/query_stats:",
                width="stretch",
                key="predict",
            ):
                departure_ts = datetime.combine(date_value, departure)
                with st.spinner("Interrogation du modèle et calibration conforme..."):
                    try:
                        response = httpx.post(
                            f"{API_URL}/predict",
                            json={
                                "origin_stop": origin,
                                "dest_stop": destination,
                                "departure": departure_ts.isoformat(),
                                "confidence": 0.90,
                                "weather": weather,
                                "transport_mode": transport_mode,
                            },
                            timeout=8.0,
                        )
                        response.raise_for_status()
                        st.session_state.prediction = response.json()
                        st.session_state.prediction_signature = prediction_signature
                    except httpx.HTTPError as error:
                        st.error(f"La prédiction n’a pas pu être calculée : {error}")

    with right:
        with st.container(border=True):
            st.subheader("Résultat")
            prediction = st.session_state.get("prediction")
            if prediction:
                st.metric("Durée médiane", f"{prediction['q50']:.1f} min")
                st.metric(
                    "Intervalle à 90 %",
                    f"{prediction['lower']:.1f} – {prediction['upper']:.1f} min",
                )
                st.progress(
                    0.90,
                    text=f"Confiance : 90 % | {prediction['method']}",
                )
                st.caption(f"Identifiant : {prediction['prediction_id']}")
                st.caption(f"Distance calculée : {prediction.get('distance_km', 'n/a')} km")
                st.caption(f"Météo appliquée : {prediction.get('weather', 'sec').replace('_', ' ')}")
                st.caption(f"Mode de transport : {prediction.get('transport_mode', 'bus')}")

                st.markdown("**Retour réel**")
                real_duration = st.number_input(
                    "Durée observée (minutes)",
                    min_value=1.0,
                    max_value=300.0,
                    value=float(prediction["q50"]),
                    step=0.5,
                    key=f"real_duration_{prediction['prediction_id']}",
                )
                if st.button("Envoyer le feedback", icon=":material/send:", width="stretch"):
                    try:
                        feedback_response = httpx.post(
                            f"{API_URL}/feedback",
                            json={
                                "trip_id": prediction.get("trip_id"),
                                "prediction_id": prediction.get("prediction_id"),
                                "duration_real": real_duration,
                            },
                            timeout=6.0,
                        )
                        feedback_response.raise_for_status()
                        feedback_result = feedback_response.json()
                        st.success(
                            f"Feedback enregistré — couverture : "
                            f"{'oui' if feedback_result['covered'] else 'non'}"
                        )
                        st.caption(f"Nouveau niveau alpha : {feedback_result['alpha']:.4f}")
                        st.cache_data.clear()
                    except httpx.HTTPError as error:
                        st.error(f"Feedback impossible : {error}")
            else:
                st.info("Choisissez une origine, une destination et une heure pour afficher une estimation.")

        with st.container(border=True):
            st.subheader("Carte du réseau")
            origin_row = stops.loc[stops["stop_name"].eq(origin)]
            destination_row = stops.loc[stops["stop_name"].eq(destination)]
            if not origin_row.empty and not destination_row.empty:
                map_frame = pd.concat([origin_row, destination_row])[["lat", "lon", "stop_name"]]
                map_frame = map_frame.rename(columns={"lat": "lat", "lon": "lon"})
                st.map(map_frame, latitude="lat", longitude="lon", size=120, zoom=12)
                st.caption(f"{origin} → {destination}")

elif view == "Assistant":
    left, right = st.columns([0.72, 0.28], gap="large")

    with left:
        st.subheader("Assistant TransMobil")
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        prompt = st.chat_input("Exemple : durée entre Colobane et Medina à 8h")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                try:
                    response = httpx.post(
                        f"{API_URL}/chat",
                        json={"message": prompt},
                        timeout=8.0,
                    )
                    response.raise_for_status()
                    payload = response.json()
                    answer = payload["answer"]
                    st.markdown(answer)
                    with st.status("Outils appelés", state="complete"):
                        for tool in payload["tool_calls"]:
                            st.write(tool)
                except httpx.HTTPError as error:
                    answer = f"L’API est indisponible : {error}"
                    st.error(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})

    with right:
        with st.container(border=True):
            st.subheader("Traçabilité")
            st.caption("Chaque réponse numérique doit provenir d’un outil enregistré.")
            st.markdown("- Résolution d’arrêt")
            st.markdown("- Conditions de circulation")
            st.markdown("- Prédiction conforme")
            st.caption("Journal : logs/agent.jsonl")

else:
    st.subheader("Supervision de la couverture")
    chart_col, detail_col = st.columns([1.45, 0.55], gap="large")

    with chart_col:
        with st.container(border=True):
            st.caption("Dernière couverture CQR enregistrée")
            history = pd.DataFrame(
                {
                    "Jour": [f"J-{index}" for index in range(7, 0, -1)],
                    "Couverture": [live_status["coverage"]] * 7,
                }
            )
            st.line_chart(
                history,
                x="Jour",
                y="Couverture",
                alt="Évolution locale de la couverture",
            )

    with detail_col:
        with st.container(border=True):
            st.metric("Cible", "90 %")
            st.metric("Seuil d’alerte", "85 %")
            st.metric("Winkler", f"{cqr['winkler']:.1f}")
            st.caption("Métrique CQR sur le jeu de validation")

    st.subheader("Dernières prédictions")
    recent = load_recent_predictions()
    if recent.empty:
        st.caption("Aucune prédiction enregistrée pour le moment.")
    else:
        recent_view = recent[
            ["origin_stop", "dest_stop", "departure_ts", "q50", "intervalle", "method"]
        ].rename(columns={
            "origin_stop": "Origine",
            "dest_stop": "Destination",
            "departure_ts": "Départ",
            "q50": "Médiane",
            "intervalle": "Intervalle 90 %",
            "method": "Méthode",
        })
        export_col, pdf_col = st.columns(2)
        with export_col:
            st.download_button(
                "Exporter les prédictions CSV",
                data=recent_view.to_csv(index=False).encode("utf-8"),
                file_name="predictions_transmobil.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        with pdf_col:
            report_text = recent_view.to_csv(index=False)
            st.download_button(
                "Exporter le rapport préparé",
                data=report_text.encode("utf-8"),
                file_name="rapport_transmobil_ready.csv",
                mime="text/csv",
                icon=":material/article:",
                width="stretch",
            )

        st.dataframe(
            recent_view,
            hide_index=True,
            alt="Huit dernières prédictions enregistrées dans SQLite",
            column_config={
                "Médiane": st.column_config.NumberColumn("Médiane", format="%.1f min"),
                "Départ": st.column_config.TextColumn("Départ"),
            },
        )

        with st.container(border=True):
            st.caption("Distribution des durées médianes récentes")
            st.bar_chart(
                recent.set_index("origin_stop")["q50"],
                alt="Durées médianes des dernières prédictions par origine",
            )

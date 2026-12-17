from __future__ import annotations

import json
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from transmobil.agent.tools import (
    compare_routes,
    explain_prediction,
    get_conditions,
    latest_departure,
    predict_trip,
    report_feedback,
    resolve_stop,
)
from transmobil.api.database import connect, initialize_database
from transmobil.api.schemas import FeedbackInput, PredictTripInput

ROOT = Path(__file__).resolve().parents[3]
TRACE_PATH = ROOT / "logs" / "agent.jsonl"

app = FastAPI(title="TransMobil Prediction API", version="1.0")
initialize_database()


@app.middleware("http")
async def latency_middleware(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.3f}"
    return response


class ChatRequest(BaseModel):
    model_config = {"extra": "forbid"}
    message: str


@app.on_event("startup")
def startup() -> None:
    initialize_database()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictTripInput) -> dict:
    result = predict_trip(request.model_dump(mode="json"))
    prediction_id = f"pred-{uuid.uuid4().hex}"
    trip_id = f"trip-{uuid.uuid4().hex}"
    now = datetime.now(UTC).isoformat()
    with connect() as connection:
        connection.execute(
            """
            INSERT INTO predictions (
                prediction_id, trip_id, origin_stop, dest_stop, departure_ts,
                q50, lower, upper, method, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_id,
                trip_id,
                request.origin_stop,
                request.dest_stop,
                request.departure.isoformat(),
                result["q50"],
                result["lower"],
                result["upper"],
                result["method"],
                now,
            ),
        )
    return {"prediction_id": prediction_id, "trip_id": trip_id, **result}


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    chat_started = time.perf_counter()
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty")

    tool_calls = []
    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)

    stop_match = re.search(r"(?:de\s+)?([A-Za-zÀ-ÿ -]{3,})\s+à\s+", message)
    origin = stop_match.group(1).strip() if stop_match else "origine"
    stop_result = resolve_stop({"text": origin})
    tool_calls.append(
        {
            "tool": "resolve_stop",
            "arguments": {"text": origin},
            "result": stop_result,
        }
    )

    conditions = get_conditions({"date": datetime.now(UTC).isoformat()})
    tool_calls.append(
        {
            "tool": "get_conditions",
            "arguments": {"date": datetime.now(UTC).isoformat()},
            "result": conditions,
        }
    )

    destination_match = re.search(r"\b(?:à|vers)\s+([A-Za-zÀ-ÿ -]{3,})(?:\s|$)", message)
    destination = destination_match.group(1).strip() if destination_match else "destination"
    prediction = predict(
        PredictTripInput(
            origin_stop=origin,
            dest_stop=destination,
            departure=datetime.now(UTC),
        )
    )
    tool_calls.append(
        {
            "tool": "predict_trip",
            "arguments": {"origin_stop": origin, "dest_stop": destination},
            "result": prediction,
        }
    )

    lowered = message.lower()
    if "compare" in lowered or "itinéraire" in lowered:
        comparison = compare_routes(
            {"origin_stop": origin, "dest_stop": destination, "departure": datetime.now(UTC).isoformat()}
        )
        tool_calls.append({"tool": "compare_routes", "arguments": {}, "result": comparison})
    if "arriver" in lowered or "départ" in lowered:
        departure = latest_departure(
            {
                "destination": destination,
                "arrival_deadline": datetime.now(UTC).replace(hour=18, minute=0).isoformat(),
                "risk_accepted": "moyen",
            }
        )
        tool_calls.append({"tool": "latest_departure", "arguments": {}, "result": departure})
    if "explique" in lowered or "facteur" in lowered:
        explanation = explain_prediction({"trip_id": prediction["trip_id"]})
        tool_calls.append({"tool": "explain_prediction", "arguments": {}, "result": explanation})
    if "feedback" in lowered:
        feedback_result = report_feedback({"trip_id": prediction["trip_id"], "duration_real": 30.0})
        tool_calls.append({"tool": "report_feedback", "arguments": {}, "result": feedback_result})

    trace = {
        "timestamp": datetime.now(UTC).isoformat(),
        "messages": [{"role": "user", "content": message}],
        "tool_calls": tool_calls,
        "latencies_ms": [round((time.perf_counter() - chat_started) * 1000, 3)],
        "tokens": {"input": len(message.split()), "output": len(str(prediction).split())},
    }
    with TRACE_PATH.open("a", encoding="utf-8") as trace_file:
        trace_file.write(json.dumps(trace, ensure_ascii=False) + "\n")

    return {
        "answer": (
            f"Durée prévue entre {prediction['lower']} et {prediction['upper']} minutes "
            f"(médiane: {prediction['q50']} minutes)."
        ),
        "prediction_id": prediction["prediction_id"],
        "tool_calls": [call["tool"] for call in tool_calls],
    }


@app.post("/feedback")
def feedback(request: FeedbackInput) -> dict:
    now = datetime.now(UTC).isoformat()
    with connect() as connection:
        prediction = None
        lookup_id = request.trip_id or request.prediction_id
        if request.trip_id:
            prediction = connection.execute(
                "SELECT trip_id, lower, upper FROM predictions WHERE trip_id = ?",
                (request.trip_id,),
            ).fetchone()
        elif request.prediction_id:
            prediction = connection.execute(
                "SELECT trip_id, lower, upper FROM predictions WHERE prediction_id = ?",
                (request.prediction_id,),
            ).fetchone()

        if prediction is None:
            raise HTTPException(status_code=404, detail=f"Prediction not found: {lookup_id}")
        state = connection.execute(
            "SELECT alpha, gamma FROM aci_state WHERE state_id = 1"
        ).fetchone()
        alpha = float(state["alpha"])
        gamma = float(state["gamma"])
        covered = bool(
            prediction
            and float(prediction["lower"])
            <= request.duration_real
            <= float(prediction["upper"])
        )
        error = 1.0 - float(covered)
        alpha = min(0.499, max(0.001, alpha + gamma * (alpha - error)))
        connection.execute(
            "UPDATE aci_state SET alpha = ? WHERE state_id = 1",
            (alpha,),
        )
        connection.execute(
            """
            INSERT INTO feedback (
                trip_id, duration_real, received_at, covered, alpha
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (str(prediction["trip_id"]), request.duration_real, now, int(covered), alpha),
        )
    return {
        "trip_id": str(prediction["trip_id"]),
        "status": "received",
        "covered": covered,
        "alpha": round(alpha, 6),
    }


@app.get("/coverage")
def coverage() -> dict:
    with connect() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS prediction_count FROM predictions"
        ).fetchone()
    with connect() as connection:
        feedback_row = connection.execute(
            "SELECT COUNT(*) AS feedback_count, AVG(covered) AS live_coverage FROM feedback"
        ).fetchone()
    metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    cqr = metrics["intervals"]["cqr"]
    live_coverage = (
        float(feedback_row["live_coverage"])
        if feedback_row["feedback_count"] > 0
        else cqr["coverage"]
    )
    return {
        "prediction_count": row["prediction_count"],
        "coverage": live_coverage,
        "target": 1 - metrics["alpha"],
        "alert": live_coverage < 0.85,
    }

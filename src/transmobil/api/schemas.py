from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ResolveStopInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=2, max_length=100)


class ConditionsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: datetime


class PredictTripInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    origin_stop: str = Field(min_length=1)
    dest_stop: str = Field(min_length=1)
    departure: datetime
    confidence: Literal[0.90] = 0.90
    weather: Literal["sec", "pluie_legere", "forte_pluie", "canicule", "vent_fort"] = "sec"
    transport_mode: Literal["bus", "taxi", "marche"] = "bus"


class CompareRoutesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    origin_stop: str = Field(min_length=1)
    dest_stop: str = Field(min_length=1)
    departure: datetime


class LatestDepartureInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    destination: str = Field(min_length=1)
    arrival_deadline: datetime
    risk_accepted: Literal["faible", "moyen", "eleve"] = "moyen"


class ExplainPredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trip_id: str = Field(min_length=1)


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trip_id: str | None = Field(default=None, min_length=1)
    prediction_id: str | None = Field(default=None, min_length=1)
    duration_real: float = Field(gt=0)

    def model_post_init(self, __context) -> None:
        if not self.trip_id and not self.prediction_id:
            raise ValueError("trip_id or prediction_id is required")

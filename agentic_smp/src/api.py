"""Cloud API for Flow 1 error detection."""
from __future__ import annotations

import hmac
import json
import math
import os
from datetime import datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from agentic_smp.src.flow1_feature_discovery.error_detector import detect_errors_from_frame
from agentic_smp.src.state import to_json

FEED_URL = os.getenv(
    "SMP_FORECAST_FEED_URL",
    "https://smp-forecast-1.onrender.com/data/forecast_data.js",
)
FEED_MAX_AGE = timedelta(hours=48)
SEOUL = ZoneInfo("Asia/Seoul")

app = FastAPI(title="Agentic SMP Flow 1 API", version="1.0.0")


class ErrorDetectionRequest(BaseModel):
    target_date: str | None = None
    region: Literal["육지"] = "육지"
    horizon: int = Field(default=1, ge=1, le=7)
    threshold_won: float = Field(default=20.0, ge=0)
    top_k: int = Field(default=5, ge=1, le=100)


def parse_forecast_feed(text: str) -> dict:
    """Parse the published `window.SMP_DATA = {...};` JavaScript feed."""
    prefix = "window.SMP_DATA = "
    if not text.startswith(prefix):
        raise ValueError("예측 데이터 피드 형식이 예상과 다릅니다.")
    raw = text[len(prefix):].strip()
    if raw.endswith(";"):
        raw = raw[:-1].rstrip()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("예측 데이터 피드의 JSON 최상위 값은 객체여야 합니다.")
    return payload


def _feed_generated_at(payload: dict) -> datetime:
    value = payload.get("generated")
    if not isinstance(value, str):
        raise ValueError("예측 데이터 피드에 generated 시각이 없습니다.")
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M")
    except ValueError as exc:
        raise ValueError("예측 데이터 피드의 generated 시각 형식이 잘못됐습니다.") from exc


def _numeric_series(values: object, field: str, target_date: str) -> list[float]:
    if not isinstance(values, list) or len(values) != 24:
        raise ValueError(f"{target_date}의 {field} 값은 24개 시간 자료여야 합니다.")
    result: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{target_date}의 {field} 값에 숫자가 아닌 항목이 있습니다.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{target_date}의 {field} 값에 유효하지 않은 숫자가 있습니다.")
        result.append(number)
    return result


def build_detection_frame(payload: dict, target_date: str | None, horizon: int) -> tuple[pd.DataFrame, str]:
    """Join the published hourly predictions and actual SMP for one target date."""
    past = payload.get("past")
    if not isinstance(past, dict):
        raise ValueError("예측 피드의 past 자료 형식이 잘못됐습니다.")
    actual_by_date = past.get("actual")
    hourly = past.get("hourly")
    if not isinstance(actual_by_date, dict) or not isinstance(hourly, dict):
        raise ValueError("예측 피드에 과거 예측 또는 실제 SMP 자료가 없습니다.")
    horizon_data = hourly.get(str(horizon))
    if not isinstance(horizon_data, dict):
        raise ValueError("예측 피드에 과거 예측 또는 실제 SMP 자료가 없습니다.")

    date = target_date or payload.get("lastPublished")
    if not isinstance(date, str):
        raise ValueError("대상일을 결정할 수 없습니다.")
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except (TypeError, ValueError) as exc:
        raise ValueError("대상일 형식이 YYYY-MM-DD가 아닙니다.") from exc

    actual = _numeric_series(actual_by_date.get(date), "실제 SMP", date)
    prediction = horizon_data.get(date)
    if not isinstance(prediction, list) or len(prediction) != 3:
        raise ValueError(f"{date}의 H={horizon} 예측 자료가 없습니다.")
    predicted = _numeric_series(prediction[0], "예측 SMP", date)
    lower = _numeric_series(prediction[1], "예측 하한", date)
    upper = _numeric_series(prediction[2], "예측 상한", date)

    dayinfo = payload.get("dayinfo")
    if not isinstance(dayinfo, dict) or not isinstance(dayinfo.get(date), dict):
        raise ValueError(f"{date}의 달력 정보가 없습니다.")
    offday = dayinfo[date].get("off")
    if not isinstance(offday, bool):
        raise ValueError(f"{date}의 휴일 여부 정보가 없습니다.")

    rows = pd.DataFrame(
        {
            "date": [date] * 24,
            "hour": list(range(1, 25)),
            "y": actual,
            "pred": predicted,
            "lo": lower,
            "hi": upper,
            "offday": [offday] * 24,
        }
    )
    return rows, date


def _require_api_token(authorization: str | None) -> None:
    expected = os.getenv("FLOW1_API_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="FLOW1_API_TOKEN 서버 설정이 필요합니다.")
    supplied = authorization or ""
    expected_header = f"Bearer {expected}"
    if not hmac.compare_digest(supplied, expected_header):
        raise HTTPException(status_code=401, detail="인증에 실패했습니다.")


def _persist_result(date: str, horizon: int, result: dict, generated_at: datetime) -> None:
    supabase_url = os.getenv("SUPABASE_URL")
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not supabase_url or not service_key:
        raise HTTPException(status_code=503, detail="Supabase 저장소 환경변수 설정이 필요합니다.")

    url = f"{supabase_url.rstrip('/')}/rest/v1/flow1_error_detections"
    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates,return=minimal",
    }
    row = {
        "target_date": date,
        "region": "육지",
        "horizon": horizon,
        "status": result["status"],
        "result": result,
        "source_generated_at": generated_at.replace(tzinfo=SEOUL).isoformat(),
    }
    try:
        response = requests.post(
            url,
            params={"on_conflict": "target_date,region,horizon"},
            headers=headers,
            json=row,
            timeout=20,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Supabase에 오차 결과를 저장하지 못했습니다.") from exc


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "feed_configured": bool(FEED_URL),
        "storage_configured": bool(os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_SERVICE_ROLE_KEY")),
        "auth_configured": bool(os.getenv("FLOW1_API_TOKEN")),
    }


@app.post("/api/flow1/detect")
def detect_errors(request: ErrorDetectionRequest, authorization: str | None = Header(default=None)) -> dict:
    _require_api_token(authorization)
    try:
        response = requests.get(FEED_URL, timeout=30)
        response.raise_for_status()
        payload = parse_forecast_feed(response.text)
        generated_at = _feed_generated_at(payload)
        now = datetime.now(SEOUL).replace(tzinfo=None)
        age = now - generated_at
        if age < timedelta(minutes=-5) or age > FEED_MAX_AGE:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "예측 피드가 최신이 아니므로 오차 판정을 중단했습니다.",
                    "source_generated_at": generated_at.strftime("%Y-%m-%d %H:%M"),
                    "age_hours": round(age.total_seconds() / 3600, 1),
                },
            )
        frame, date = build_detection_frame(payload, request.target_date, request.horizon)
        result = detect_errors_from_frame(
            frame,
            region=request.region,
            threshold_won=request.threshold_won,
            top_k=request.top_k,
        )
    except HTTPException:
        raise
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="예측 피드를 가져오지 못했습니다.") from exc
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    result_json = json.loads(to_json(result))
    _persist_result(date, request.horizon, result_json, generated_at)
    return result_json

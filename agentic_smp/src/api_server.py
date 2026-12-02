"""n8n Cloud ↔ 개발 환경(agentic_smp) 연결용 FastAPI HTTP 브릿지 서버.

로컬 개발 실행:
    uvicorn agentic_smp.src.api_server:app --host 127.0.0.1 --port 8000 --reload

인증:
    환경변수 AGENTIC_API_KEY가 설정되어 있으면 모든 /api/* 요청에
    `X-API-Key: <키>` 또는 `Authorization: Bearer <키>` 헤더를 요구한다.
    미설정 시 로컬 개발 모드로 인증 없이 동작한다.
"""
from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from agentic_smp.src.flow1_feature_discovery.data_hunter import hunt_data
from agentic_smp.src.flow1_feature_discovery.error_detector import detect_errors
from agentic_smp.src.flow1_feature_discovery.feature_synthesizer import synthesize_and_upsert
from agentic_smp.src.flow1_feature_discovery.root_cause_analyst import diagnose_root_cause
from agentic_smp.src.run_pipeline import run_flow1

load_dotenv()

app = FastAPI(
    title="Agentic SMP API Bridge",
    description="n8n Cloud 워크플로우에서 agentic_smp Python 에이전트를 호출하기 위한 HTTP 브릿지",
    version="1.0.0",
)


def verify_api_key(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    """AGENTIC_API_KEY가 설정된 경우 헤더 토큰을 검증한다."""
    expected = os.getenv("AGENTIC_API_KEY", "").strip()
    if not expected:
        return

    token = (x_api_key or "").strip()
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if token != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class DetectErrorsRequest(BaseModel):
    target_date: str | None = Field(default=None, description="대상일 (YYYY-MM-DD, 빈 문자열이면 전체 스캔)")
    region: str = Field(default="육지")
    horizon: int = Field(default=1, ge=1, le=7)
    threshold_won: float = Field(default=20.0, ge=0.0)
    top_k: int = Field(default=3, ge=1, le=30)


class DiagnoseRootCauseRequest(BaseModel):
    anomaly: dict[str, Any]


class HuntLocalRequest(BaseModel):
    root_cause: dict[str, Any] | None = None
    date: str | None = None
    region: str = "육지"
    diagnosis_summary: str = ""
    hypotheses: list[dict[str, Any]] = Field(default_factory=list)


class SynthesizeUpsertRequest(BaseModel):
    hunter_output: dict[str, Any]
    dry_run: bool = False


class RunFlow1Request(BaseModel):
    target_date: str | None = None
    threshold_won: float = Field(default=20.0, ge=0.0)
    top_k: int = Field(default=3, ge=1, le=30)
    dry_run: bool = False


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "agentic-smp-bridge",
        "auth_enabled": bool(os.getenv("AGENTIC_API_KEY", "").strip()),
    }


@app.post("/api/detect-errors", dependencies=[Depends(verify_api_key)])
def api_detect_errors(req: DetectErrorsRequest) -> dict[str, Any]:
    target_date = req.target_date.strip() if req.target_date else None
    try:
        out = detect_errors(
            target_date=target_date,
            region=req.region,
            horizon=req.horizon,
            threshold_won=req.threshold_won,
            top_k=req.top_k,
        )
        return asdict(out)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/diagnose-root-cause", dependencies=[Depends(verify_api_key)])
def api_diagnose_root_cause(req: DiagnoseRootCauseRequest) -> dict[str, Any]:
    try:
        out = diagnose_root_cause(req.anomaly)
        return asdict(out)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/hunt-local", dependencies=[Depends(verify_api_key)])
def api_hunt_local(req: HuntLocalRequest) -> dict[str, Any]:
    payload = req.root_cause if req.root_cause is not None else {
        "date": req.date,
        "region": req.region,
        "diagnosis_summary": req.diagnosis_summary,
        "hypotheses": req.hypotheses,
    }
    if not payload or not payload.get("date"):
        raise HTTPException(status_code=400, detail="root_cause.date 필드가 필요합니다.")
    try:
        out = hunt_data(payload)
        return asdict(out)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/synthesize-upsert", dependencies=[Depends(verify_api_key)])
def api_synthesize_upsert(req: SynthesizeUpsertRequest) -> dict[str, Any]:
    if not req.hunter_output or not req.hunter_output.get("date"):
        raise HTTPException(status_code=400, detail="hunter_output.date 필드가 필요합니다.")
    try:
        out = synthesize_and_upsert(req.hunter_output, dry_run=req.dry_run)
        return asdict(out)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/run-flow1", dependencies=[Depends(verify_api_key)])
def api_run_flow1(req: RunFlow1Request) -> dict[str, Any]:
    target_date = req.target_date.strip() if req.target_date else None
    try:
        return run_flow1(
            target_date=target_date,
            threshold_won=req.threshold_won,
            top_k=req.top_k,
            dry_run=req.dry_run,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

"""Flow 1 (예측 오차 기반 자율 피처 보완) 에이전트 간 공유 JSON 입출력 스키마.

팀원 4명이 각자 1개 에이전트(Python + n8n Sub-workflow)를 독립 개발할 때
반드시 이 파일의 필드명과 타입을 맞춰야 n8n에서 바로 연결된다.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Agent 1: 오차 감지 에이전트 (error_detector.py)
# ---------------------------------------------------------------------------
@dataclass
class AnomalyRecord:
    date: str                     # 대상일 (YYYY-MM-DD)
    region: str                   # "육지" | "제주"
    mae: float                    # 일평균 절대오차 (원/kWh)
    max_abs_error: float          # 일 최대 절대오차 (원/kWh)
    peak_error_hours: list[int]   # 임계치 초과 시간대 (1~24시)
    direction: str                # "over_predict"(실제<예측, 급락 등) | "under_predict"(실제>예측, 급등 등)
    outside_80_hours: int         # 80% 예측 범위 이탈 시간 수
    offday: bool                  # 휴무일 여부
    summary: str                  # 오차 요약 한 줄


@dataclass
class ErrorDetectionOutput:
    status: str                   # "anomaly_found" | "normal"
    threshold_won: float          # 적용된 오차 임계치 (원/kWh)
    anomalies: list[AnomalyRecord] = field(default_factory=list)
    checked_dates: int = 0


# ---------------------------------------------------------------------------
# Agent 2: 결측·원인 진단 에이전트 (root_cause_analyst.py)
# ---------------------------------------------------------------------------
@dataclass
class MissingFactorHypothesis:
    factor_name: str              # 예: "nuclear_outage", "curtailment", "merit_order_shift", "lng_spot_shock"
    reason: str                   # 기존 변수로 설명되지 않는 이유
    search_keywords: list[str]    # Agent 3가 뉴스/API 검색에 쓸 키워드
    target_sources: list[str]     # 예: ["local_nuclear_csv", "local_curtailment_csv", "local_varcost_csv", "naver_news"]
    priority: int = 1             # 1(높음) ~ 3(낮음)


@dataclass
class RootCauseOutput:
    date: str
    region: str
    diagnosis_summary: str
    hypotheses: list[MissingFactorHypothesis] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent 3: 외부 데이터·기사 수집 에이전트 (data_hunter.py)
# ---------------------------------------------------------------------------
@dataclass
class CollectedEvidence:
    source: str                   # 예: "local_nuclear_csv" | "local_varcost_csv" | "local_curtailment_csv" | "news_api"
    factor_name: str
    date: str
    numeric_values: dict[str, float] = field(default_factory=dict)
    text_snippets: list[str] = field(default_factory=list)
    published_at: str = ""        # 정보 공개 시점 (ISO 날짜/시각)


@dataclass
class DataHunterOutput:
    date: str
    region: str
    evidences: list[CollectedEvidence] = field(default_factory=list)
    missing_sources: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent 4: 피처 엔지니어링 & DB 업데이트 에이전트 (feature_synthesizer.py)
# ---------------------------------------------------------------------------
@dataclass
class SynthesizedFeatureRow:
    date: str
    region: str
    nuclear_outage_units: float = 0.0   # 정비 중인 원전 호기 수
    merit_order_lng_coal_gap: float = 0.0  # LNG - 유연탄 변동비 격차 (원/kWh)
    curtailment_hours: float = 0.0      # 태양광 출력제어 발생 시간 수
    event_risk_score: float = 0.0       # 뉴스/비정형 이벤트 리스크 점수 (-1.0 ~ +1.0)
    diagnosis_tag: str = ""             # 주요 원인 태그


@dataclass
class FeatureSynthesizerOutput:
    status: str                   # "updated" | "skipped"
    db_path: str
    upserted_rows: int
    feature_row: SynthesizedFeatureRow | None = None
    retrain_triggered: bool = False


# ---------------------------------------------------------------------------
# 공용 직렬화 헬퍼 (n8n Execute Command / HTTP Request 연동용)
# ---------------------------------------------------------------------------
def to_json(obj: Any) -> str:
    """dataclass 또는 dict를 UTF-8 JSON 문자열로 변환한다."""
    payload = asdict(obj) if hasattr(obj, "__dataclass_fields__") else obj
    return json.dumps(payload, ensure_ascii=False, indent=2)

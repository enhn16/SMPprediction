"""공용 data/ 폴더와 기존 모델 산출물, 미사용 raw 데이터를 연결하는 통합 로더.

기존 common.config의 RAW_DIR / PROCESSED_DIR을 그대로 공유한다.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from common.config import PROCESSED_DIR, RAW_DIR, ROOT

AGENTIC_DATA_DIR = PROCESSED_DIR / "agentic_smp"
REPORTS_DIR = AGENTIC_DATA_DIR / "reports"
DYNAMIC_FEATURE_DB = AGENTIC_DATA_DIR / "dynamic_features.parquet"
DYNAMIC_FEATURE_CSV = AGENTIC_DATA_DIR / "dynamic_features.csv"
ERROR_LOG_CSV = AGENTIC_DATA_DIR / "error_diagnosis_log.csv"

K3_BACKTEST_CSV = PROCESSED_DIR / "smp_forecast_app" / "wz3" / "WZ3_K3_backtest_hourly.csv"
K3_OPS_CSV = PROCESSED_DIR / "smp_forecast_app" / "ops" / "hourly_log_k3.csv"

# 기존 14종 규칙에서 제외되어 data/raw/에 보관 중인 추가 데이터 파일
RAW_NUCLEAR_OUTAGE = RAW_DIR / "한국수력원자력(주)_원전 호기별 계획예방정비 현황_20260609.csv"
RAW_VARCOST_SUMMARY = RAW_DIR / "변동비_연료별_월별요약_202203-202611.csv"
RAW_SOLAR_CURTAILMENT_26H1 = RAW_DIR / "육지 태양광 출력제어횟수_26년상반기.csv"


def _read_csv_kr(path: Path) -> pd.DataFrame:
    """UTF-8-SIG / CP949 / EUC-KR 인코딩을 자동 감지해 CSV를 읽는다."""
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"CSV 인코딩을 판별할 수 없습니다: {path}")


def load_k3_predictions(horizon: int = 1) -> pd.DataFrame:
    """기존 육지 일주일 K3 백테스트 예측 + 실제 SMP(y) 테이블을 불러온다.

    반환 컬럼: [base_date, H, date, hour, y, pred, lo, hi, offday, stage]
    """
    df = pd.read_csv(K3_BACKTEST_CSV, parse_dates=["base_date", "date"])
    if horizon is not None:
        df = df[df["H"] == horizon].copy()
    return df.sort_values(["date", "hour"]).reset_index(drop=True)


def load_nuclear_outage_raw() -> pd.DataFrame:
    """data/raw/ 원전 호기별 계획예방정비 현황 로드.

    원본 컬럼: ['연도', '호기', '차수', '시작일', '종료일', '총일수']
    """
    if not RAW_NUCLEAR_OUTAGE.exists():
        return pd.DataFrame(columns=["연도", "호기", "차수", "시작일", "종료일", "총일수"])
    df = _read_csv_kr(RAW_NUCLEAR_OUTAGE)
    df["시작일"] = pd.to_datetime(df["시작일"], errors="coerce")
    df["종료일"] = pd.to_datetime(df["종료일"], errors="coerce")
    return df


def load_varcost_summary_raw() -> pd.DataFrame:
    """data/raw/ 변동비 연료별 월별 요약 로드.

    원본 컬럼: ['연월', '연료구분', '발전기수', '최대출력합_MW', '변동비_최소', '변동비_중앙값', '변동비_최대', '변동비_출력가중평균']
    """
    if not RAW_VARCOST_SUMMARY.exists():
        return pd.DataFrame()
    return _read_csv_kr(RAW_VARCOST_SUMMARY)


def load_solar_curtailment_raw() -> pd.DataFrame:
    """data/raw/ 육지 태양광 출력제어횟수(26년 상반기) 로드.

    원본 컬럼: ['일자', '제어지역', '누적 시행회차', '1시', ..., '24시']
    """
    if not RAW_SOLAR_CURTAILMENT_26H1.exists():
        return pd.DataFrame()
    df = _read_csv_kr(RAW_SOLAR_CURTAILMENT_26H1)
    df["일자"] = pd.to_datetime(df["일자"], errors="coerce")
    return df


def load_dynamic_feature_db() -> pd.DataFrame:
    """Flow 1이 축적한 동적 피처 DB(CSV 우선, Parquet 폴백)를 불러온다."""
    cols = [
        "date",
        "region",
        "nuclear_outage_units",
        "merit_order_lng_coal_gap",
        "curtailment_hours",
        "event_risk_score",
        "diagnosis_tag",
    ]
    if DYNAMIC_FEATURE_CSV.exists():
        return pd.read_csv(DYNAMIC_FEATURE_CSV, encoding="utf-8-sig")
    if DYNAMIC_FEATURE_DB.exists():
        try:
            return pd.read_parquet(DYNAMIC_FEATURE_DB)
        except ImportError:
            pass
    return pd.DataFrame(columns=cols)


def save_dynamic_feature_db(df: pd.DataFrame) -> Path:
    """동적 피처 DB를 CSV로 저장하고, parquet 엔진이 있으면 Parquet도 함께 갱신한다."""
    ensure_dirs()
    df.to_csv(DYNAMIC_FEATURE_CSV, index=False, encoding="utf-8-sig")
    try:
        df.to_parquet(DYNAMIC_FEATURE_DB, index=False)
    except ImportError:
        pass
    return DYNAMIC_FEATURE_CSV


def ensure_dirs() -> None:
    AGENTIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

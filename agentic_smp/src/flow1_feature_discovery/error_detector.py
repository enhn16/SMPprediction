"""[Agent 1] 오차 감지 에이전트 (담당: 팀원 1).

역할:
  기존 K3 예측치(pred)와 실제 공표 SMP(y)를 비교해
  임계치(threshold_won) 이상 오차가 발생한 날짜·시간대를 탐지하고 JSON으로 반환한다.

n8n 연동 실행 예시:
  python -m agentic_smp.src.flow1_feature_discovery.error_detector --threshold 20 --top-k 5
  python -m agentic_smp.src.flow1_feature_discovery.error_detector --date 2026-04-05 --threshold 15
"""
from __future__ import annotations

import argparse
import math

import pandas as pd

from agentic_smp.src.data_hub import load_k3_predictions
from agentic_smp.src.state import AnomalyRecord, ErrorDetectionOutput, to_json


def detect_errors_from_frame(
    df: pd.DataFrame,
    region: str = "육지",
    threshold_won: float = 20.0,
    top_k: int = 5,
    target_date: str | None = None,
) -> ErrorDetectionOutput:
    """예측과 실제 SMP 행을 받아 오차를 탐지한다."""
    if region != "육지":
        raise ValueError("현재 K3 오차 감지는 육지 데이터만 지원합니다.")
    if not math.isfinite(threshold_won) or threshold_won < 0:
        raise ValueError("threshold_won은 0 이상의 유한한 숫자여야 합니다.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k는 1 이상의 정수여야 합니다.")

    required = {"date", "hour", "y", "pred", "lo", "hi", "offday"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"오차 감지 입력에 필수 컬럼이 없습니다: {', '.join(sorted(missing))}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.dropna(subset=["y", "pred"]).copy()

    if target_date:
        df = df[df["date"] == pd.Timestamp(target_date)]

    if df.empty:
        raise ValueError("요청한 조건에서 비교 가능한 SMP 예측·실적 데이터가 없습니다.")

    df["err"] = df["y"] - df["pred"]          # 양수: 실제 > 예측(급등 놓침), 음수: 실제 < 예측(급락 놓침)
    df["abs_err"] = df["err"].abs()
    valid_interval = df["lo"].notna() & df["hi"].notna() & (df["lo"] <= df["hi"])
    df["outside_80"] = valid_interval & ((df["y"] < df["lo"]) | (df["y"] > df["hi"]))

    anomalies: list[AnomalyRecord] = []
    grouped = df.groupby("date", sort=True)

    for dt, g in grouped:
        mae = float(g["abs_err"].mean())
        max_abs = float(g["abs_err"].max())
        peak_hours = g.loc[g["abs_err"] >= threshold_won, "hour"].astype(int).tolist()
        outside_cnt = int(g["outside_80"].sum())

        # TODO(팀원 1): MAPE, 급락(<30원) 특화 조건, 연속 이탈 조건 등 탐지 규칙 고도화
        if mae >= threshold_won or len(peak_hours) >= 3:
            mean_signed = float(g["err"].mean())
            direction = "over_predict" if mean_signed < 0 else "under_predict"
            offday = bool(g["offday"].iloc[0])
            anomalies.append(
                AnomalyRecord(
                    date=dt.strftime("%Y-%m-%d"),
                    region=region,
                    mae=round(mae, 2),
                    max_abs_error=round(max_abs, 2),
                    peak_error_hours=peak_hours,
                    direction=direction,
                    outside_80_hours=outside_cnt,
                    offday=offday,
                    summary=(
                        f"{dt:%Y-%m-%d}({'휴무일' if offday else '평일'}) "
                        f"일 MAE {mae:.1f}원, 최대오차 {max_abs:.1f}원 "
                        f"({direction}, 80% 범위 이탈 {outside_cnt}시간)"
                    ),
                )
            )

    anomalies.sort(key=lambda x: x.mae, reverse=True)
    anomalies = anomalies[:top_k]

    return ErrorDetectionOutput(
        status="anomaly_found" if anomalies else "normal",
        threshold_won=threshold_won,
        anomalies=anomalies,
        checked_dates=int(df["date"].nunique()),
    )


def detect_errors(
    target_date: str | None = None,
    region: str = "육지",
    horizon: int = 1,
    threshold_won: float = 20.0,
    top_k: int = 5,
) -> ErrorDetectionOutput:
    """기존 K3 백테스트 예측 vs 실제 SMP 오차를 탐지한다."""
    if not isinstance(horizon, int) or isinstance(horizon, bool) or not 1 <= horizon <= 7:
        raise ValueError("horizon은 1~7 사이의 정수여야 합니다.")
    if region != "육지":
        raise ValueError("현재 K3 백테스트 로더는 육지 데이터만 지원합니다.")
    df = load_k3_predictions(horizon=horizon)
    return detect_errors_from_frame(
        df=df,
        region=region,
        threshold_won=threshold_won,
        top_k=top_k,
        target_date=target_date,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Flow 1 - Agent 1: 오차 감지 에이전트")
    parser.add_argument("--date", type=str, default=None, help="특정 대상일 (YYYY-MM-DD, 생략 시 전체 스캔)")
    parser.add_argument("--region", type=str, default="육지", choices=["육지"])
    parser.add_argument("--horizon", type=int, default=1, help="예측 지평 H (1~7)")
    parser.add_argument("--threshold", type=float, default=20.0, help="오차 임계치 (원/kWh)")
    parser.add_argument("--top-k", type=int, default=5, help="상위 오차 날짜 반환 개수")
    args = parser.parse_args()

    result = detect_errors(
        target_date=args.date,
        region=args.region,
        horizon=args.horizon,
        threshold_won=args.threshold,
        top_k=args.top_k,
    )
    print(to_json(result))


if __name__ == "__main__":
    main()

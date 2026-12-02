"""[Agent 3] 외부 데이터·기사 수집 에이전트 (담당: 팀원 3).

역할:
  Agent 2(결측·원인 진단)의 RootCauseOutput을 받아,
  1) data/raw/ 내 미사용 보강 데이터(원전 예방정비, 변동비 요약, 태양광 출력제어)에서 해당 날짜 수치를 추출하고,
  2) 외부 공공 API / 에너지 뉴스 헤드라인을 수집해 DataHunterOutput JSON으로 반환한다.
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from agentic_smp.src.data_hub import (
    load_nuclear_outage_raw,
    load_solar_curtailment_raw,
    load_varcost_summary_raw,
)
from agentic_smp.src.state import CollectedEvidence, DataHunterOutput, to_json


def _collect_nuclear_outage(date_str: str) -> CollectedEvidence:
    """해당 날짜에 계획예방정비 중인 원전 호기 수와 목록을 data/raw/에서 조회한다."""
    df = load_nuclear_outage_raw()
    dt = pd.Timestamp(date_str)
    if df.empty:
        return CollectedEvidence(source="local_nuclear_csv", factor_name="nuclear_outage", date=date_str)

    active = df[(df["시작일"] <= dt) & (df["종료일"] >= dt)]
    units = active["호기"].astype(str).tolist()
    return CollectedEvidence(
        source="local_nuclear_csv",
        factor_name="nuclear_outage",
        date=date_str,
        numeric_values={"nuclear_outage_units": float(len(units))},
        text_snippets=[f"정비 중 원전({len(units)}기): {', '.join(units)}"] if units else ["정비 중 원전 기록 없음"],
        published_at=date_str,
    )


def _collect_varcost_summary(date_str: str) -> CollectedEvidence:
    """해당 연월의 LNG·유연탄 출력가중평균 변동비와 격차를 data/raw/에서 조회한다."""
    df = load_varcost_summary_raw()
    ym = date_str[:7]  # YYYY-MM
    if df.empty:
        return CollectedEvidence(source="local_varcost_csv", factor_name="merit_order_shift", date=date_str)

    ym_col = df["연월"].astype(str).str.slice(0, 7)
    sub = df[ym_col == ym]
    if sub.empty:
        return CollectedEvidence(source="local_varcost_csv", factor_name="merit_order_shift", date=date_str)

    vals: dict[str, float] = {}
    for _, row in sub.iterrows():
        fuel = str(row["연료구분"]).strip()
        vals[f"varcost_{fuel}"] = round(float(row["변동비_출력가중평균"]), 2)

    lng = next((v for k, v in vals.items() if "LNG" in k.upper()), 0.0)
    coal = next((v for k, v in vals.items() if "유연탄" in k or "석탄" in k), 0.0)
    vals["merit_order_lng_coal_gap"] = round(lng - coal, 2)

    return CollectedEvidence(
        source="local_varcost_csv",
        factor_name="merit_order_shift",
        date=date_str,
        numeric_values=vals,
        text_snippets=[f"{ym} 연료별 변동비 요약 확보 (LNG-석탄 격차: {vals['merit_order_lng_coal_gap']}원/kWh)"],
        published_at=f"{ym}-01",
    )


def _collect_solar_curtailment(date_str: str) -> CollectedEvidence:
    """해당 날짜의 육지 태양광 출력제어 발생 시간 수를 data/raw/에서 조회한다."""
    df = load_solar_curtailment_raw()
    dt = pd.Timestamp(date_str)
    if df.empty:
        return CollectedEvidence(source="local_curtailment_csv", factor_name="solar_curtailment", date=date_str)

    sub = df[df["일자"] == dt]
    hour_cols = [c for c in df.columns if c.endswith("시")]
    if sub.empty or not hour_cols:
        return CollectedEvidence(
            source="local_curtailment_csv",
            factor_name="solar_curtailment",
            date=date_str,
            numeric_values={"curtailment_hours": 0.0},
            text_snippets=["해당 날짜 출력제어 이력 없음"],
            published_at=date_str,
        )

    active_hours = int((sub[hour_cols].apply(pd.to_numeric, errors="coerce").fillna(0) > 0).any(axis=0).sum())
    regions = sub["제어지역"].dropna().astype(str).unique().tolist()
    return CollectedEvidence(
        source="local_curtailment_csv",
        factor_name="solar_curtailment",
        date=date_str,
        numeric_values={"curtailment_hours": float(active_hours)},
        text_snippets=[f"육지 태양광 출력제어 {active_hours}시간 발생 (지역: {', '.join(regions)})"],
        published_at=date_str,
    )


def hunt_data(root_cause: dict) -> DataHunterOutput:
    """진단 결과(RootCauseOutput)의 target_sources에 따라 근거 데이터를 수집한다."""
    date_str = root_cause["date"]
    region = root_cause.get("region", "육지")
    evidences: list[CollectedEvidence] = []
    missing_sources: list[str] = []

    seen_sources: set[str] = set()
    for hyp in root_cause.get("hypotheses", []):
        for src in hyp.get("target_sources", []):
            if src in seen_sources:
                continue
            seen_sources.add(src)

            if src in ("local_nuclear_csv", "local_nuclear_outage_csv"):
                evidences.append(_collect_nuclear_outage(date_str))
            elif src in ("local_varcost_csv", "local_fuel_cost_csv"):
                evidences.append(_collect_varcost_summary(date_str))
            elif src == "local_curtailment_csv":
                evidences.append(_collect_solar_curtailment(date_str))
            elif src == "news_api":
                # TODO(팀원 3): 네이버 뉴스 API / 전력거래소 공지 / 한국은행 ECOS API 수집 연동
                missing_sources.append("news_api (n8n HTTP Request 노드 또는 크롤러 연동 예정)")
            else:
                missing_sources.append(src)

    return DataHunterOutput(
        date=date_str,
        region=region,
        evidences=evidences,
        missing_sources=missing_sources,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Flow 1 - Agent 3: 외부 데이터·기사 수집 에이전트")
    parser.add_argument("--input-json", type=str, default=None, help="Agent 2의 RootCauseOutput JSON 문자열 (생략 시 stdin)")
    args = parser.parse_args()

    raw = args.input_json if args.input_json else sys.stdin.read()
    root_cause = json.loads(raw)
    result = hunt_data(root_cause)
    print(to_json(result))


if __name__ == "__main__":
    main()

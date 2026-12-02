"""[Agent 4] 피처 엔지니어링 & DB 업데이트 에이전트 (담당: 팀원 4).

역할:
  Agent 3(외부 데이터·기사 수집)의 DataHunterOutput을 받아
  시계열 정렬 및 파생 피처(nuclear_outage_units, merit_order_lng_coal_gap, curtailment_hours, event_risk_score)로
  가공한 뒤 공용 DB(data/processed/agentic_smp/dynamic_features.parquet)에 Upsert 적재한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

import pandas as pd

from agentic_smp.src.data_hub import (
    DYNAMIC_FEATURE_CSV,
    ensure_dirs,
    load_dynamic_feature_db,
    save_dynamic_feature_db,
)
from agentic_smp.src.state import (
    FeatureSynthesizerOutput,
    SynthesizedFeatureRow,
    to_json,
)


def synthesize_and_upsert(hunter_output: dict, dry_run: bool = False) -> FeatureSynthesizerOutput:
    """수집된 근거(evidences)를 1개의 정형 피처 행으로 합성해 Parquet DB에 저장한다."""
    date_str = hunter_output["date"]
    region = hunter_output.get("region", "육지")

    nuclear_units = 0.0
    lng_coal_gap = 0.0
    curtailment_hours = 0.0
    event_risk_score = float(hunter_output.get("event_risk_score", 0.0) or 0.0)
    tags: list[str] = []

    for ev in hunter_output.get("evidences", []):
        nums = ev.get("numeric_values", {})
        if "nuclear_outage_units" in nums:
            nuclear_units = float(nums["nuclear_outage_units"])
            if nuclear_units > 0:
                tags.append("nuclear_outage")
        if "merit_order_lng_coal_gap" in nums:
            lng_coal_gap = float(nums["merit_order_lng_coal_gap"])
            tags.append("merit_order")
        if "curtailment_hours" in nums:
            curtailment_hours = float(nums["curtailment_hours"])
            if curtailment_hours > 0:
                tags.append("solar_curtailment")
        if "event_risk_score" in nums:
            event_risk_score = float(nums["event_risk_score"])

    if event_risk_score != 0.0:
        tags.append("event_risk")

    row = SynthesizedFeatureRow(
        date=date_str,
        region=region,
        nuclear_outage_units=nuclear_units,
        merit_order_lng_coal_gap=lng_coal_gap,
        curtailment_hours=curtailment_hours,
        event_risk_score=event_risk_score,
        diagnosis_tag=",".join(sorted(set(tags))),
    )

    if dry_run:
        return FeatureSynthesizerOutput(
            status="skipped",
            db_path=str(DYNAMIC_FEATURE_CSV),
            upserted_rows=0,
            feature_row=row,
            retrain_triggered=False,
        )

    ensure_dirs()
    old = load_dynamic_feature_db()
    new_df = pd.DataFrame([asdict(row)])

    # 동일 (date, region) 키는 최신 값으로 덮어쓰기 (Idempotent Upsert)
    if len(old):
        combined = pd.concat([old, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "region"], keep="last")
    else:
        combined = new_df

    combined = combined.sort_values(["region", "date"]).reset_index(drop=True)
    saved_path = save_dynamic_feature_db(combined)

    # TODO(팀원 4): 신규 피처가 반영된 LightGBM 잔차 보정 모델 재학습 & Before/After MAE 비교 함수 연동
    return FeatureSynthesizerOutput(
        status="updated",
        db_path=str(saved_path),
        upserted_rows=1,
        feature_row=row,
        retrain_triggered=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Flow 1 - Agent 4: 피처 엔지니어링 & DB 업데이트 에이전트")
    parser.add_argument("--input-json", type=str, default=None, help="Agent 3의 DataHunterOutput JSON 문자열 (생략 시 stdin)")
    parser.add_argument("--dry-run", action="store_true", help="DB 파일에 쓰지 않고 결과 JSON만 확인")
    args = parser.parse_args()

    raw = args.input_json if args.input_json else sys.stdin.read()
    hunter_output = json.loads(raw)
    result = synthesize_and_upsert(hunter_output, dry_run=args.dry_run)
    print(to_json(result))


if __name__ == "__main__":
    main()

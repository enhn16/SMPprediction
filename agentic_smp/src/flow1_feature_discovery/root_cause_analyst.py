"""[Agent 2] 결측·원인 진단 에이전트 (담당: 팀원 2).

역할:
  Agent 1(오차 감지)이 넘겨준 AnomalyRecord를 받아,
  기존 입력 변수만으로 설명되지 않는 잔차 원인을 진단하고
  Agent 3(데이터 수집)가 찾을 외부 변수·키워드 목록(RootCauseOutput)을 생성한다.

참고:
  실제 LLM 추론은 n8n의 AI Agent 노드(+ Structured Output Parser)에서 수행하거나,
  이 스크립트를 전처리/룰 기반 폴백(Fallback) 진단기로 사용할 수 있다.
"""
from __future__ import annotations

import argparse
import json
import sys

from agentic_smp.src.state import MissingFactorHypothesis, RootCauseOutput, to_json


def diagnose_root_cause(anomaly: dict) -> RootCauseOutput:
    """오차 패턴을 바탕으로 초기 원인 가설 및 탐색 키워드를 생성한다.

    TODO(팀원 2):
      - 해당 날짜의 기존 14종 피처(기온, 일사량, 주간수요전망, 월별 연료비)를 로드해 프롬프트 컨텍스트로 결합
      - n8n AI Agent 노드가 이 컨텍스트를 받아 JSON 스키마(RootCauseOutput)로 진단하도록 연결
    """
    date = anomaly["date"]
    region = anomaly.get("region", "육지")
    direction = anomaly.get("direction", "over_predict")
    offday = bool(anomaly.get("offday", False))
    peak_hours = anomaly.get("peak_error_hours", [])

    hypotheses: list[MissingFactorHypothesis] = []

    # 1) 과대 예측(실제 SMP가 예측보다 크게 낮음) + 한낮(11~15시) 오차 → 재생에너지 과잉·출력제어 의심
    if direction == "over_predict" and any(11 <= h <= 15 for h in peak_hours):
        hypotheses.append(
            MissingFactorHypothesis(
                factor_name="solar_curtailment",
                reason="한낮(11~15시) 실제 SMP가 예측보다 급락하여 경부하 및 태양광 출력제어 가능성이 높음",
                search_keywords=[f"{date[:7]} 태양광 출력제어", "경부하기 전력수급 대책", "SMP 급락"],
                target_sources=["local_curtailment_csv", "news_api"],
                priority=1,
            )
        )

    # 2) 과소 예측(실제 SMP가 예측보다 크게 높음) → 원전 정비·연료비 계단·폭염/한파 수급 악화 의심
    if direction == "under_predict":
        hypotheses.append(
            MissingFactorHypothesis(
                factor_name="nuclear_outage",
                reason="기저발전(원전) 계획예방정비 돌입으로 고비용 LNG 발전기가 가격결정발전기가 되었을 가능성",
                search_keywords=[f"{date[:7]} 원전 계획예방정비", "전력수급 예비력", "SMP 급등"],
                target_sources=["local_nuclear_csv", "news_api"],
                priority=1,
            )
        )

    # 3) 공통 구조 요인: 발전기 변동비 순위(직도입 LNG vs 가스공사 LNG 계단) 점검
    hypotheses.append(
        MissingFactorHypothesis(
            factor_name="merit_order_shift",
            reason="월별 연료원 변동비 급전순위(LNG-석탄 격차) 변화가 기존 모델에 미반영되었을 가능성",
            search_keywords=[f"{date[:7]} LNG 현물 가격", "발전용 천연가스 요금", "변동비"],
            target_sources=["local_varcost_csv", "news_api"],
            priority=2,
        )
    )

    summary = (
        f"{date} {region}({'휴무일' if offday else '평일'}) {direction} 오차에 대해 "
        f"{len(hypotheses)}개의 미반영 변수 가설을 도출함."
    )
    return RootCauseOutput(
        date=date,
        region=region,
        diagnosis_summary=summary,
        hypotheses=hypotheses,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Flow 1 - Agent 2: 결측·원인 진단 에이전트")
    parser.add_argument("--input-json", type=str, default=None, help="Agent 1의 AnomalyRecord JSON 문자열 (생략 시 stdin)")
    args = parser.parse_args()

    raw = args.input_json if args.input_json else sys.stdin.read()
    payload = json.loads(raw)

    # ErrorDetectionOutput 전체가 들어오면 첫 번째 anomaly를 자동 선택
    if "anomalies" in payload and payload["anomalies"]:
        anomaly = payload["anomalies"][0]
    else:
        anomaly = payload

    result = diagnose_root_cause(anomaly)
    print(to_json(result))


if __name__ == "__main__":
    main()

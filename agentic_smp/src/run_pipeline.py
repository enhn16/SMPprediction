"""Flow 1 통합 실행기 및 n8n 연동용 CLI 엔트리포인트.

사용 예시:
  1) Flow 1 전체 로컬 관통 테스트 (Agent 1 → 2 → 3 → 4):
     python -m agentic_smp.src.run_pipeline --date 2026-04-05 --dry-run

  2) 전체 백테스트 구간에서 상위 오차 날짜 1건 자동 탐색 후 Flow 1 실행:
     python -m agentic_smp.src.run_pipeline --threshold 20 --dry-run
"""
from __future__ import annotations

import argparse
from dataclasses import asdict

from agentic_smp.src.flow1_feature_discovery.data_hunter import hunt_data
from agentic_smp.src.flow1_feature_discovery.error_detector import detect_errors
from agentic_smp.src.flow1_feature_discovery.feature_synthesizer import synthesize_and_upsert
from agentic_smp.src.flow1_feature_discovery.root_cause_analyst import diagnose_root_cause
from agentic_smp.src.state import to_json


def run_flow1(
    target_date: str | None = None,
    threshold_won: float = 20.0,
    top_k: int = 3,
    dry_run: bool = False,
) -> dict:
    """Flow 1의 4개 에이전트를 순차 연결해 실행하고 단계별 결과를 반환한다."""
    step1 = detect_errors(target_date=target_date, threshold_won=threshold_won, top_k=top_k)
    if step1.status != "anomaly_found" or not step1.anomalies:
        return {"flow": "flow1", "step1_error_detector": asdict(step1), "stopped_reason": "임계치 초과 오차 없음"}

    results = []
    for anomaly in step1.anomalies:
        step2 = diagnose_root_cause(asdict(anomaly))
        step3 = hunt_data(asdict(step2))
        step4 = synthesize_and_upsert(asdict(step3), dry_run=dry_run)
        results.append(
            {
                "date": anomaly.date,
                "step2_root_cause": asdict(step2),
                "step3_data_hunter": asdict(step3),
                "step4_feature_synthesizer": asdict(step4),
            }
        )

    return {
        "flow": "flow1",
        "step1_error_detector": asdict(step1),
        "processed_anomalies": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic SMP Flow 1 통합 실행기")
    parser.add_argument("--date", type=str, default=None, help="대상일 (YYYY-MM-DD, 생략 시 전체에서 상위 오차 탐색)")
    parser.add_argument("--threshold", type=float, default=20.0, help="오차 임계치 (원/kWh)")
    parser.add_argument("--top-k", type=int, default=1, help="처리할 상위 오차 날짜 개수")
    parser.add_argument("--dry-run", action="store_true", help="DB 파일에 저장하지 않고 시뮬레이션만 실행")
    args = parser.parse_args()

    out = run_flow1(
        target_date=args.date,
        threshold_won=args.threshold,
        top_k=args.top_k,
        dry_run=args.dry_run,
    )
    print(to_json(out))


if __name__ == "__main__":
    main()

# Execution & Autonomy Rules

1. **Strict Adherence to Commands:** Execute ONLY the tasks explicitly requested by the user in the current prompt. Do not anticipate next steps, modify unrelated files, or proactively start unrequested tasks.
2. **Stop Upon Completion:** Once the explicitly requested task is complete, report the result and STOP. Do not auto-generate follow-up questions asking "What should we do next?" or attempt to continue the workflow independently.
3. **Propose and Wait (No Auto-Execution):** If you identify a better, more efficient, or safer approach to the user's request, you must FIRST explain your suggestion and ask for permission. 
4. **Explicit Approval Required:** You must wait for the user's explicit approval (e.g., "Yes", "Go ahead") before executing any suggested alternatives or proceeding beyond the initial strict command.

---

# Project Overview & File Structure (`agentic_smp`)

기존 프로젝트(`common/`, `data/`, `drop_classifier/`, `smp_forecast_app/`, `surge_classifier/`, `extended_backtest/`)의 코드와 `data/` 폴더를 공유하면서, 멀티 AI 에이전트 심화 파이프라인을 독립된 폴더(`agentic_smp/`)로 분리해 운영한다.

```text
c:\developer\SMP\
├─ AGENTS.md                                  # 에이전트 작업/자율성 규칙 및 전체 구조 안내
├─ common/                                    # [공유] config.py, loaders.py, calendar.py
├─ data/                                      # [공유] 원본(raw/) 및 정제(processed/) 데이터
│  ├─ raw/
│  └─ processed/
│     └─ agentic_smp/                         # 심화 프로젝트 전용 가공 데이터 및 리포트 저장소
│        └─ reports/                          # 일별 브리핑(Flow 2) 및 의사결정 추천(Flow 3) 산출물
└─ agentic_smp/                               # [신규] 멀티 AI 에이전트 심화 프로젝트
   ├─ AGENTS.md                               # 동일 규칙 문서
   ├─ docs/                                   # 계획 및 실험 기록 문서
   ├─ outputs/
   │  ├─ figures/                             # 비교 시각화 결과
   │  └─ tables/                              # 성능 비교 성적표
   ├─ src/
   │  ├─ __init__.py
   │  ├─ state.py                             # 에이전트 간 공유 상태 스키마
   │  ├─ data_hub.py                          # 공용 data/ 및 기존 모델 산출물 연결 로더
   │  ├─ run_pipeline.py                      # 통합 파이프라인 실행 엔트리포인트
   │  ├─ tools/                               # 외부 API·뉴스 수집 및 시뮬레이션 도구
   │  │  └─ __init__.py
   │  ├─ flow1_feature_discovery/             # 1. 예측 오차 기반 자율 피처 보완 루프
   │  │  ├─ __init__.py
   │  │  ├─ error_detector.py                 # 오차 감지 에이전트
   │  │  ├─ root_cause_analyst.py             # 결측·원인 진단 에이전트
   │  │  ├─ data_hunter.py                    # 외부 데이터·기사 수집 에이전트
   │  │  └─ feature_synthesizer.py            # 피처 엔지니어링 & DB 업데이트 에이전트
   │  ├─ flow2_scenario_briefing/             # 2. 멀티모달 SMP 변동 해설 및 시나리오 브리핑
   │  │  ├─ __init__.py
   │  │  ├─ quant_interpreter.py              # 정량 분석 에이전트 (SHAP·수급 추이)
   │  │  ├─ policy_researcher.py              # 시장·정책 리서치 에이전트
   │  │  ├─ scenario_runner.py                # 시나리오 시뮬레이터 에이전트 (±10% 민감도)
   │  │  └─ briefing_writer.py                # 브리핑 리포터 에이전트
   │  ├─ flow3_decision_action/               # 3. 발전사업자·수요기업 맞춤형 의사결정 추천
   │  │  ├─ __init__.py
   │  │  ├─ pattern_analyzer.py               # 가격 패턴 분석 에이전트
   │  │  ├─ market_env_checker.py             # 시장 환경 체크 에이전트
   │  │  └─ strategy_optimizer.py             # 전략 최적화 에이전트 (ESS·입찰·부하이동)
   │  └─ flow4_dynamic_ensemble/              # 4. 다중 예측 모델 경합 및 동적 앙상블 조율
   │     ├─ __init__.py
   │     ├─ regime_detector.py                # 레짐(국면) 판별 에이전트
   │     ├─ model_tracker.py                  # 모델별 예측 및 최근 정확도 수집 에이전트
   │     └─ meta_ensembler.py                 # 동적 앙상블 에이전트
   └─ web/                                    # 심화 프로젝트 웹 UI
```

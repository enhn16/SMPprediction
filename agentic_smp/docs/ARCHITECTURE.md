# Agentic SMP 심화 프로젝트 — 멀티 AI 에이전트 & n8n 아키텍처 공유 문서

## 1. 프로젝트 개요 및 설계 방향
기존 SMP 예측 프로젝트(`common/`, `data/`, `smp_forecast_app/`, `drop_classifier/`, `surge_classifier/`)의 데이터와 베이스 모델들을 그대로 활용하면서, **n8n을 워크플로우 오케스트레이터(Orchestrator)**로 사용하고 **Python(`agentic_smp/`)을 데이터·모델 연산 엔진(Execution Worker)**으로 결합한 멀티 AI 에이전트 파이프라인입니다.

* **핵심 분리 원칙**:
  * **기존 폴더 (`common/`, `data/`, 기존 모델)**: 수정 없이 공유하여 사용 (베이스라인 예측치·실적·SHAP 값 제공 및 `data/raw/` 내 미사용 원전정비·변동비순위·출력제어 데이터 활용).
  * **신규 폴더 (`agentic_smp/` & `data/processed/agentic_smp/`)**: 에이전트별 Python 스크립트 및 동적 생성 피처·브리핑·의사결정 리포트 전용 저장소.
  * **n8n 역할**: 스케줄 트리거(`15:25`, `21:30`), AI Agent 노드(LLM 추론·뉴스/정책 검색·라우팅), 조건부 분기(IF/Switch), Python 스크립트 호출(`Execute Command` 또는 FastAPI `HTTP Request`), 웹/알림 배포 자동화.

---

## 2. 전체 파이프라인 흐름도 (n8n 워크플로우 기준)

```mermaid
flowchart TB
    %% 15:25 워크플로우
    subgraph WF1["[n8n Workflow A] 매일 15:25 예측·브리핑·의사결정 파이프라인"]
        T1(("Schedule Trigger<br/>매일 15:25")) --> D0["Python: data_hub.py<br/>기존 14종 + 동적 피처(Flow 1) + 베이스 모델 예측 로드"]

        subgraph F4["Flow 4. 다중 예측 모델 경합 및 동적 앙상블 조율"]
            D0 --> A4_1["[레짐 판별 에이전트]<br/>regime_detector.py + n8n AI Agent<br/>(평상시 / 경부하기 / 연료비 급등기 분류)"]
            D0 --> A4_2["[모델 성적 추적 에이전트]<br/>model_tracker.py<br/>(Chronos-2·LightGBM·LSTM 최근 7일 MAE 집계)"]
            A4_1 & A4_2 --> A4_3["[동적 앙상블 에이전트]<br/>meta_ensembler.py<br/>(국면별 최적 가중치 조율 및 최종 예측 산출)"]
        end

        subgraph F2["Flow 2. 멀티모달 SMP 변동 해설 및 시나리오 브리핑"]
            A4_3 --> A2_1["[정량 분석 에이전트]<br/>quant_interpreter.py<br/>(SHAP 기여도 + 수급·유가 추이 해석)"]
            A4_3 --> A2_2["[시장·정책 리서치 에이전트]<br/>policy_researcher.py + n8n Web Search<br/>(전력거래소 공지, 상한제, 배출권, 에너지 뉴스)"]
            A4_3 --> A2_3["[시나리오 시뮬레이터 에이전트]<br/>scenario_runner.py<br/>(유가·기온·일사량 ±10% 변동 민감도 계산)"]
            A2_1 & A2_2 & A2_3 --> A2_4["[브리핑 리포터 에이전트]<br/>briefing_writer.py + n8n AI Agent<br/>(웹 대시보드용 일일 리포트 카드 생성)"]
        end

        subgraph F3["Flow 3. 발전사업자·수요기업 맞춤형 의사결정(DSS) 추천"]
            A4_3 --> A3_1["[가격 패턴 분석 에이전트]<br/>pattern_analyzer.py<br/>(최저/최고 시간대, 피크-경부하 스프레드 추출)"]
            A4_3 --> A3_2["[시장 환경 체크 에이전트]<br/>market_env_checker.py<br/>(일사·풍속, 출력제어 확률, REC 동향 체크)"]
            A3_1 & A3_2 --> A3_3["[전략 최적화 에이전트]<br/>strategy_optimizer.py + n8n AI Agent<br/>(ESS 충·방전 스케줄 / 발전 입찰 / 부하 이동 가이드)"]
        end

        A2_4 & A3_3 --> OUT1["산출물 저장 & 웹 배포<br/>data/processed/agentic_smp/reports/YYYY-MM-DD.json"]
    end

    %% 21:30 워크플로우
    subgraph WF2["[n8n Workflow B] 매일 21:30 예측 오차 기반 '자율 피처 보완' 루프 (Flow 1)"]
        T2(("Schedule Trigger<br/>매일 21:30 공표 후")) --> A1_1["[오차 감지 에이전트]<br/>error_detector.py<br/>(예측 vs 실제 SMP 비교, 임계치 초과·범위 이탈 포착)"]
        A1_1 --> IF1{"IF 노드:<br/>임계치 이상 오차 발생?"}
        IF1 -->|No| END1(("정상 종료<br/>성적 로그 기록"))
        IF1 -->|Yes| A1_2["[결측·원인 진단 에이전트]<br/>root_cause_analyst.py + n8n AI Agent<br/>(기존 변수로 설명 안 되는 원인·부족 변수 도출)"]
        A1_2 --> A1_3["[외부 데이터·기사 수집 에이전트]<br/>data_hunter.py + n8n HTTP/Crawler<br/>(원전 예방정비, 송전제약, LNG 현물, 폭염/한파 특보 수집)"]
        A1_3 --> A1_4["[피처 엔지니어링 & DB 업데이트 에이전트]<br/>feature_synthesizer.py<br/>(event_risk_score, nuclear_outage_mw 가공 및 DB 적재)"]
    end

    A1_4 ==>|다음 날 15:25 예측에 신규 피처 공급| D0
```

---

## 3. 4대 플로우별 에이전트 역할 및 n8n ↔ Python 매핑 표

### Flow 1. 예측 오차 기반 '자율 피처 보완' 파이프라인 (`flow1_feature_discovery/`)
* **목적**: 예측이 크게 빗나간 날 스스로 원인을 진단하고 외부 데이터·미사용 원본 데이터를 가공해 피처 DB를 보완하는 폐쇄 루프(Closed-loop).
* **실행 시점**: 매일 21:30(내일 SMP 공표 직후) 또는 과거 백테스트 오차 구간 스캔 시.

| 순서 | 에이전트명 | Python 파일 | n8n 노드 구성 | 주요 입력 → 출력 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **오차 감지 에이전트** | `error_detector.py` | `Execute Command` → `IF` | 예측치 vs 실제 SMP의 MAE/MAPE/범위 이탈 계산 → 임계치 초과 시간대·날짜 리스트 |
| 2 | **결측·원인 진단 에이전트** | `root_cause_analyst.py` | `AI Agent` (LLM) | 오차 구간의 기존 변수(기온·수요·유가) 확인 → 설명 불가 원인 가설 및 필요 변수 키워드 도출 |
| 3 | **외부 데이터·기사 수집 에이전트** | `data_hunter.py` | `HTTP Request` / `Tool` | 진단 키워드 기반 공공 API, 에너지 뉴스, `data/raw/` 내 원전정비·변동비·출력제어 데이터 수집 |
| 4 | **피처 엔지니어링 & DB 업데이트** | `feature_synthesizer.py` | `Execute Command` | 수집된 수치·텍스트를 `nuclear_outage_mw`, `event_risk_score` 등으로 시계열 정렬·가공 후 `data/processed/agentic_smp/` 적재 |

---

### Flow 4. 다중 예측 모델 경합 및 동적 앙상블 조율 (`flow4_dynamic_ensemble/`)
* **목적**: 단일 고정 모델 대신 통계/트리(LightGBM), 딥러닝(LSTM), 시계열 기초모델(Chronos-2)의 가중치를 현재 시장 국면(Regime)과 최근 성적에 맞춰 동적으로 조율.
* **실행 시점**: 매일 15:25 (1차 예측 시점).

| 순서 | 에이전트명 | Python 파일 | n8n 노드 구성 | 주요 입력 → 출력 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **레짐(국면) 판별 에이전트** | `regime_detector.py` | `AI Agent` + `Switch` | 최근 수급·연료비 계단·Flow 1의 이벤트 피처 → 현재 시장 국면(`평상시` / `경부하기` / `연료비 급등기`) 판별 |
| 2 | **모델별 예측 수집 에이전트** | `model_tracker.py` | `Execute Command` | 각 베이스 모델(Chronos-2, LightGBM, LSTM)의 당일 예측치 및 최근 7일 정확도(MAE) 집계 |
| 3 | **동적 앙상블 에이전트** | `meta_ensembler.py` | `Code` / `Execute Command` | 현재 국면에 강한 모델에 높은 가중치를 부여해 최종 시간대별 예측값 및 상·하한 범위 산출 |

---

### Flow 2. 멀티모달 SMP 변동 해설 및 시나리오 브리핑 (`flow2_scenario_briefing/`)
* **목적**: 웹 화면의 예측 그래프 옆에 **"왜 이렇게 예측했는지"**와 **"주요 변수(유가·기온·원전) $\pm 10\%$ 변화 시 어떻게 달라지는지"**를 브리핑 카드로 제공.
* **실행 시점**: Flow 4 완료 직후 (Flow 3과 병렬 실행).

| 순서 | 에이전트명 | Python 파일 | n8n 노드 구성 | 주요 입력 → 출력 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **정량 분석 에이전트** | `quant_interpreter.py` | `Execute Command` | 모델 SHAP 기여도(`R5_reason_육지.csv`) 및 최근 SMP·유가·수급 추이 정량 요약 |
| 2 | **시장·정책 리서치 에이전트** | `policy_researcher.py` | `AI Agent` (Search Tool) | 최신 에너지 기사, 전력거래소 공지, 제도 이슈(SMP 상한제, 배출권, RPS 개편 등) 검색·요약 |
| 3 | **시나리오 시뮬레이터 에이전트** | `scenario_runner.py` | `Execute Command` | 유가·기온·일사량·원전 가동률 등 핵심 변수가 $\pm 10\%$ 변할 때의 예측치 민감도(What-if) 계산 |
| 4 | **브리핑 리포터 에이전트** | `briefing_writer.py` | `AI Agent` (Structured Output) | 위 3개 결과를 통합하여 웹 대시보드 출력용 일일 브리핑 JSON 카드 생성 |

---

### Flow 3. 발전사업자·수요기업 맞춤형 의사결정(액션) 추천 (`flow3_decision_action/`)
* **목적**: 단순 가격 예측을 넘어 발전소·ESS 운영사·전력 다소비 기업이 **"오늘 어떤 액션을 취해야 하는지"** 최적화 가이드 제공.
* **실행 시점**: Flow 4 완료 직후 (Flow 2와 병렬 실행).

| 순서 | 에이전트명 | Python 파일 | n8n 노드 구성 | 주요 입력 → 출력 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **가격 패턴 분석 에이전트** | `pattern_analyzer.py` | `Execute Command` | 168시간 SMP 예측 곡선에서 최저가/최고가 시간대, 일중 최대 스프레드, 급락(0원)·급등 구간 추출 |
| 2 | **시장 환경 체크 에이전트** | `market_env_checker.py` | `Execute Command` | 당일 기상(일사량·풍속), 재생에너지 잉여 및 출력제어 가능성, REC 현물 동향 취합 |
| 3 | **전략 최적화 에이전트** | `strategy_optimizer.py` | `AI Agent` (Structured Output) | ① ESS 충·방전 최적 스케줄 및 기대 수익, ② 발전사 입찰 전략, ③ 수요기업 피크 시간대 부하 이동 가이드 생성 |

---

## 4. 폴더 및 파일 구조 (팀원 작업 분담 기준)

팀원들이 각자 맡은 플로우(Flow 1~4)를 독립적으로 개발한 뒤 n8n에서 노드로 연결할 수 있도록 모듈이 분리되어 있습니다.

```text
c:\developer\SMP\
├─ common/                                    # [공유] 기존 로더·달력·설정
├─ data/                                      # [공유] 기존 원본(raw/) 및 정제(processed/) 데이터
│  └─ processed/
│     └─ agentic_smp/                         # [신규] 에이전트 산출 데이터 및 JSON 리포트 저장소
│        └─ reports/
└─ agentic_smp/                               # [신규] 멀티 AI 에이전트 심화 프로젝트
   ├─ AGENTS.md                               # 작업 규칙 및 구조 안내
   ├─ docs/
   │  └─ ARCHITECTURE.md                      # 팀 공유용 아키텍처 & n8n 연동 문서 (본 문서)
   ├─ outputs/
   │  ├─ figures/                             # 기존 모델 vs 멀티 에이전트 비교 그래프
   │  └─ tables/                              # 성능 개선 성적표 (Ablation Study)
   ├─ src/
   │  ├─ state.py                             # 에이전트 간 입출력 JSON/Dict 스키마 정의
   │  ├─ data_hub.py                          # 공용 data/ 및 기존 예측치·SHAP 통합 로더
   │  ├─ run_pipeline.py                      # CLI / FastAPI 엔트리포인트 (n8n에서 호출)
   │  ├─ tools/                               # 크롤러·API·시뮬레이터 공용 도구
   │  ├─ flow1_feature_discovery/             # [담당 1] 자율 피처 보완 에이전트 (4개 모듈)
   │  ├─ flow2_scenario_briefing/             # [담당 2] 해설 및 시나리오 브리핑 에이전트 (4개 모듈)
   │  ├─ flow3_decision_action/               # [담당 3] 맞춤형 의사결정 추천 에이전트 (3개 모듈)
   │  └─ flow4_dynamic_ensemble/              # [담당 4] 레짐 판별 및 동적 앙상블 에이전트 (3개 모듈)
   └─ web/                                    # 브리핑 카드·시나리오·액션 추천이 통합된 웹 UI
```

---

## 5. n8n 연동 방식 (권장 표준)

팀원 간 개발 환경을 통일하기 위해 모든 Python 에이전트 스크립트는 **표준 JSON 입출력 규약([state.py](file:///c:/developer/SMP/agentic_smp/src/state.py))**을 따릅니다.

1. **방식 A — n8n `Execute Command` 노드 (로컬 실행 시 가장 간편)**:
   * n8n 노드에서 `python -m agentic_smp.src.flow1_feature_discovery.error_detector --date 2026-11-18` 형태로 호출하고, `stdout`으로 출력된 JSON을 다음 n8n `AI Agent` 노드가 받아 추론합니다.
2. **방식 B — `run_pipeline.py`를 FastAPI 서버로 띄워 n8n `HTTP Request` 노드로 호출 (클라우드/도커 n8n 사용 시 권장)**:
   * `POST /api/flow1/detect-error`, `POST /api/flow4/ensemble`, `POST /api/flow2/simulate` 엔드포인트를 열어두면 n8n에서 Webhook/HTTP Request 노드로 깔끔하게 연결됩니다.

### Flow 1 클라우드 연결 (초기 단계)
* n8n Cloud의 Schedule Trigger가 매일 21:30 `Asia/Seoul`에 Render의 `POST /api/flow1/detect`를 호출합니다. n8n Cloud에서는 로컬 `Execute Command`를 사용하지 않습니다.
* Render API는 공개 웹 데이터 `https://smp-forecast-1.onrender.com/data/forecast_data.js`에서 육지 K3 시간별 예측·공표 SMP를 읽고, 최신 게시 시각이 48시간보다 오래됐으면 정상/이상 판정을 만들지 않고 HTTP 409로 중단합니다.
* 예측을 만드는 기존 운영 작업은 로컬에 남아 있습니다. 따라서 이 단계에서는 운영 PC가 만든 웹 데이터가 갱신되어야 클라우드 Flow 1이 최신 입력을 받습니다.
* 탐지 결과는 Supabase의 `flow1_error_detections`에 `(target_date, region, horizon)` 키로 upsert합니다. 테이블 스키마는 `agentic_smp/sql/flow1_schema.sql`을 사용하며, API와 n8n의 토큰은 각각 Render 환경변수와 n8n Credentials에 저장합니다.
* 현재 K3 웹 피드와 백테스트 로더는 육지 입력만 지원하므로 API도 제주 요청을 거부합니다.
* 기존 운영 워크플로우를 갱신하거나 게시하기 전에 API의 데이터 최신성과 저장 결과를 검증합니다. 오래된 피드에서는 탐지를 실행하지 않습니다.

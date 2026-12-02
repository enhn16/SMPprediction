# Flow 1 — n8n 4인 분담 구축 가이드 (초기 구조)

4명이 **에이전트 1개 = n8n Sub-workflow 1개 + Python 모듈 1개**로 나눠 개발한 뒤, **Master Workflow**에서 `Execute Workflow` 노드로 하나로 이어 붙이는 구조입니다.

---

## 1. n8n 워크플로우 5개 구성 (Master 1 + Sub-workflow 4)

| 구분 | 워크플로우 이름 (n8n) | 담당 | 태그 (Tags) | 대응 Python 파일 |
| :--- | :--- | :---: | :--- | :--- |
| **Master** | `Run SMP Flow1 Feature Discovery` | 공통 | `smp-flow1`, `orchestrator` | `run_pipeline.py` (로컬 검증용) |
| **Sub 1** | `Detect SMP Forecast Errors` | 팀원 1 | `subworkflow`, `smp-flow1`, `agent-1` | `flow1_feature_discovery/error_detector.py` |
| **Sub 2** | `Diagnose SMP Error Root Cause` | 팀원 2 | `subworkflow`, `smp-flow1`, `agent-2` | `flow1_feature_discovery/root_cause_analyst.py` |
| **Sub 3** | `Collect External SMP Evidence` | 팀원 3 | `subworkflow`, `smp-flow1`, `agent-3` | `flow1_feature_discovery/data_hunter.py` |
| **Sub 4** | `Synthesize and Upsert SMP Features` | 팀원 4 | `subworkflow`, `smp-flow1`, `agent-4` | `flow1_feature_discovery/feature_synthesizer.py` |

---

## 2. Master Workflow 흐름 (n8n 캔버스 배치)

```text
[Manual / Schedule Trigger (매일 21:30)]
  │
  ▼
[Execute Workflow: Sub 1 — Detect SMP Forecast Errors]
  │  (입력: date, threshold_won=20, top_k=3)
  ▼
[IF 노드: $json.status === 'anomaly_found']
  ├── False ──▶ (종료: 정상 로그)
  └── True  ──▶ [Split Out: anomalies 배열 분리]
                  │
                  ▼  (n8n 기본 per-item 순회 또는 mode: 'each')
                [Execute Workflow: Sub 2 — Diagnose SMP Error Root Cause]
                  │
                  ▼
                [Execute Workflow: Sub 3 — Collect External SMP Evidence]
                  │
                  ▼
                [Execute Workflow: Sub 4 — Synthesize and Upsert SMP Features]
```

> **n8n 설계 체크포인트**
> - 모든 Sub-workflow의 시작 노드(`Execute Workflow Trigger`)는 **passthrough 대신 `Define Below` 모드**로 아래 3절의 입력 필드를 명시적으로 선언합니다.
> - 모든 Sub-workflow의 마지막 노드는 **`Edit Fields (Set)` 노드 (`Return <AgentName>`)**로 감싸 반환 JSON 계약을 고정합니다.
> - LLM을 사용하는 노드(`AI Agent` 또는 `Basic LLM Chain`)에는 반드시 **`Structured Output Parser` (`schemaType: manual`, `autoFix: true`)**를 붙여 다음 단계가 JSON 파싱 에러로 깨지지 않게 합니다.

---

## 3. 팀원별 Sub-workflow 입출력 계약 (`state.py` 기준)

### 팀원 1 — Sub 1: `Detect SMP Forecast Errors`
* **Trigger (`Define Below`) 입력**:
  * `target_date` (`string`, 빈 문자열이면 전체 백테스트 스캔)
  * `threshold_won` (`number`, 기본값 `20`)
  * `top_k` (`number`, 기본값 `3`)
* **내부 구성**: `Execute Command` (`python -m agentic_smp.src.flow1_feature_discovery.error_detector ...`) → `Return Error Detection`
* **반환 JSON**:
  ```json
  {
    "status": "anomaly_found",
    "threshold_won": 20.0,
    "checked_dates": 291,
    "anomalies": [
      {
        "date": "2026-04-05",
        "region": "육지",
        "mae": 34.2,
        "max_abs_error": 88.5,
        "peak_error_hours": [12, 13, 14],
        "direction": "over_predict",
        "outside_80_hours": 5,
        "offday": true,
        "summary": "2026-04-05(휴무일) 일 MAE 34.2원..."
      }
    ]
  }
  ```

### 팀원 2 — Sub 2: `Diagnose SMP Error Root Cause`
* **Trigger (`Define Below`) 입력**:
  * `anomaly` (`object`, Sub 1의 `anomalies` 원소 1개)
* **내부 구성**:
  1. `Execute Command` (선택: 해당 날짜의 기존 14종 피처 요약 로드)
  2. `AI Agent` (또는 `Basic LLM Chain`) + `Structured Output Parser (manual schema, autoFix: true)`
  3. `Return Root Cause`
* **반환 JSON**:
  ```json
  {
    "date": "2026-04-05",
    "region": "육지",
    "diagnosis_summary": "휴무일 한낮 태양광 과잉 및 출력제어 미반영 의심",
    "hypotheses": [
      {
        "factor_name": "solar_curtailment",
        "reason": "한낮(11~15시) 실제 SMP가 예측보다 급락",
        "search_keywords": ["2026-04 태양광 출력제어", "경부하기 SMP 급락"],
        "target_sources": ["local_curtailment_csv", "news_api"],
        "priority": 1
      }
    ]
  }
  ```

### 팀원 3 — Sub 3: `Collect External SMP Evidence`
* **Trigger (`Define Below`) 입력**:
  * `root_cause` (`object`, Sub 2 반환 객체)
* **내부 구성**:
  1. `Execute Command` (`data_hunter.py`로 `data/raw/` 내 원전정비·변동비·출력제어 수치 즉시 추출)
  2. `HTTP Request` (네이버 뉴스 API / 한국은행 ECOS / 기상청 특보 등 실시간 외부 수집 — 인증키는 반드시 **n8n Credential**로 관리)
  3. `Merge` → `Return Collected Evidence`
* **반환 JSON**:
  ```json
  {
    "date": "2026-04-05",
    "region": "육지",
    "evidences": [
      {
        "source": "local_curtailment_csv",
        "factor_name": "solar_curtailment",
        "date": "2026-04-05",
        "numeric_values": { "curtailment_hours": 3.0 },
        "text_snippets": ["육지 태양광 출력제어 3시간 발생"],
        "published_at": "2026-04-05"
      }
    ],
    "missing_sources": []
  }
  ```

### 팀원 4 — Sub 4: `Synthesize and Upsert SMP Features`
* **Trigger (`Define Below`) 입력**:
  * `hunter_output` (`object`, Sub 3 반환 객체)
  * `dry_run` (`boolean`, 테스트 시 `true`)
* **내부 구성**:
  1. (선택) `AI Agent` / `Information Extractor`: 수집된 뉴스 `text_snippets`를 `-1.0 ~ +1.0` 사이의 `event_risk_score` 수치로 점수화
  2. `Execute Command` (`feature_synthesizer.py`로 `data/processed/agentic_smp/dynamic_features.parquet` Upsert 적재)
  3. `Return Feature Update`
* **반환 JSON**:
  ```json
  {
    "status": "updated",
    "db_path": "c:\\developer\\SMP\\data\\processed\\agentic_smp\\dynamic_features.parquet",
    "upserted_rows": 1,
    "feature_row": {
      "date": "2026-04-05",
      "region": "육지",
      "nuclear_outage_units": 0.0,
      "merit_order_lng_coal_gap": 42.1,
      "curtailment_hours": 3.0,
      "event_risk_score": -0.6,
      "diagnosis_tag": "merit_order,solar_curtailment"
    },
    "retrain_triggered": false
  }
  ```

---

## 4. 로컬 통합 동작 확인 명령어

각자 n8n에 붙이기 전, 로컬에서 파이프라인 4단계가 JSON 규약대로 관통하는지 아래 명령어로 바로 확인할 수 있습니다.

```bash
python -m agentic_smp.src.run_pipeline --threshold 20 --top-k 1 --dry-run
```

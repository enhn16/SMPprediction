"""클라우드 환경(GitHub Actions / n8n 트리거)용 경량 공공데이터 자동 수집기.

기존 로컬 운영 스크립트(smp_forecast_app/src/ops.py)에서 무거운 ML 모델 추론을 분리하고,
공공 API·오픈데이터 수집 단계만 독립 실행할 수 있도록 구성했다.

사용 예시:
    python -m agentic_smp.src.cloud_collect --mode daily
    python -m agentic_smp.src.cloud_collect --mode actuals
    python -m agentic_smp.src.cloud_collect --mode all --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from common.config import PROCESSED_DIR, ROOT

KST = timezone(timedelta(hours=9))
DEFAULT_SUMMARY_PATH = PROCESSED_DIR / "agentic_smp" / "last_cloud_collection.json"


def build_jobs(
    mode: str,
    target_date: datetime,
    include_outlook: bool = False,
) -> list[dict[str, Any]]:
    """실행 모드(daily / actuals / all)에 따라 공공데이터 수집 작업 목록을 생성한다."""
    today = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
    d_minus_14_ym = (today - timedelta(days=14)).strftime("%Y%m")
    d_minus_14_ymd = (today - timedelta(days=14)).strftime("%Y%m%d")
    today_ym = today.strftime("%Y%m")
    d_minus_5 = (today - timedelta(days=5)).strftime("%Y-%m-%d")
    d_plus_1 = (today + timedelta(days=1)).strftime("%Y-%m-%d")
    d_plus_3 = (today + timedelta(days=3)).strftime("%Y-%m-%d")
    d_plus_8 = (today + timedelta(days=8)).strftime("%Y-%m-%d")

    daily_jobs: list[dict[str, Any]] = [
        {"name": "smp_forecast_recent", "cmd": ["common.collect.smp_forecast", "--recent", "5"], "timeout": 300},
        {"name": "kma_regional_land", "cmd": ["common.collect.kma_regional_fcst", d_minus_14_ym, today_ym], "timeout": 300},
        {"name": "mid_fcst", "cmd": ["common.collect.mid_fcst"], "timeout": 300},
        {"name": "openmeteo_land", "cmd": ["common.collect.openmeteo_prevruns", d_minus_5, d_plus_1], "timeout": 300},
        {"name": "surge_openmeteo", "cmd": ["surge_classifier.src.collect_extra", "openmeteo"], "timeout": 300},
        {"name": "kogas_gas_tariff", "cmd": ["common.collect.kogas_gas_tariff"], "timeout": 300},
        {"name": "kpx_sukub", "cmd": ["common.collect.kpx_sukub"], "timeout": 300},
        {"name": "kpx_jeju_sukub", "cmd": ["common.collect.kpx_jeju_sukub", d_minus_14_ymd], "timeout": 300},
        {"name": "kma_regional_jeju", "cmd": ["common.collect.kma_regional_fcst", d_minus_14_ym, today_ym, "jeju"], "timeout": 300},
        {"name": "openmeteo_jeju", "cmd": ["common.collect.openmeteo_prevruns", d_minus_5, d_plus_3, "jeju"], "timeout": 300},
        {"name": "openmeteo_jeju_ext", "cmd": ["common.collect.openmeteo_prevruns", d_minus_5, d_plus_8, "jeju_ext"], "timeout": 300},
        {"name": "holidays", "cmd": ["common.collect.holidays", str(today.year), str(today.year + 1)], "timeout": 180},
    ]

    if today.day <= 10:
        daily_jobs.append({"name": "epsis_fuel_cost", "cmd": ["common.collect.epsis_fuel_cost", "202301"], "timeout": 300})
        daily_jobs.append({"name": "epsis_capacity", "cmd": ["common.collect.epsis_capacity"], "timeout": 300})

    # kpx_weekly_outlook은 Windows 내장 OCR(ocr.ps1)을 사용하므로 기본은 Windows에서만 실행
    if include_outlook or platform.system() == "Windows":
        daily_jobs.append({"name": "kpx_weekly_outlook", "cmd": ["common.collect.kpx_weekly_outlook"], "timeout": 300})

    actuals_jobs: list[dict[str, Any]] = [
        {"name": "smp_forecast_actuals", "cmd": ["common.collect.smp_forecast", "--recent", "3"], "timeout": 300},
        {"name": "kpx_sukub", "cmd": ["common.collect.kpx_sukub"], "timeout": 300},
        {"name": "kpx_pv_region", "cmd": ["common.collect.kpx_pv_region"], "timeout": 900},
    ]

    if mode == "daily":
        return daily_jobs
    if mode == "actuals":
        return actuals_jobs
    if mode == "all":
        seen: set[str] = set()
        merged: list[dict[str, Any]] = []
        for job in daily_jobs + actuals_jobs:
            key = " ".join(job["cmd"])
            if key not in seen:
                seen.add(key)
                merged.append(job)
        return merged
    raise ValueError(f"지원하지 않는 모드입니다: {mode} (daily | actuals | all)")


def run_collection(
    mode: str = "daily",
    target_date: str | None = None,
    dry_run: bool = False,
    include_outlook: bool = False,
    summary_out: Path | None = DEFAULT_SUMMARY_PATH,
) -> dict[str, Any]:
    """수집 작업 목록을 순차 실행하고 결과 요약 JSON을 반환한다."""
    now_kst = datetime.now(KST)
    if target_date:
        dt = datetime.strptime(target_date, "%Y-%m-%d").replace(tzinfo=KST)
    else:
        dt = now_kst

    jobs = build_jobs(mode=mode, target_date=dt, include_outlook=include_outlook)
    started_at = now_kst.isoformat(timespec="seconds")
    results: list[dict[str, Any]] = []

    for job in jobs:
        if dry_run:
            results.append(
                {
                    "name": job["name"],
                    "cmd": " ".join(job["cmd"]),
                    "status": "dry_run",
                    "returncode": 0,
                    "duration_sec": 0.0,
                    "tail": "",
                }
            )
            continue

        t0 = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, "-W", "ignore", "-m", *job["cmd"]],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=job["timeout"],
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            lines = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
            tail = " | ".join(lines[-2:]) if lines else ""
            status = "ok" if proc.returncode == 0 else "failed"
            rc = proc.returncode
        except Exception as exc:  # noqa: BLE001
            status = "error"
            rc = -1
            tail = str(exc)

        results.append(
            {
                "name": job["name"],
                "cmd": " ".join(job["cmd"]),
                "status": status,
                "returncode": rc,
                "duration_sec": round(time.time() - t0, 2),
                "tail": tail[:400],
            }
        )

    ok_count = sum(1 for r in results if r["status"] in ("ok", "dry_run"))
    fail_count = len(results) - ok_count

    summary = {
        "mode": mode,
        "target_date": dt.strftime("%Y-%m-%d"),
        "started_at_kst": started_at,
        "finished_at_kst": datetime.now(KST).isoformat(timespec="seconds"),
        "platform": platform.system(),
        "dry_run": dry_run,
        "total_jobs": len(results),
        "ok_count": ok_count,
        "fail_count": fail_count,
        "status": "dry_run" if dry_run else ("ok" if fail_count == 0 else ("partial" if ok_count > 0 else "failed")),
        "jobs": results,
    }

    if summary_out and not dry_run:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="클라우드 SMP 공공데이터 자동 수집기")
    parser.add_argument("--mode", choices=("daily", "actuals", "all"), default="daily")
    parser.add_argument("--date", type=str, default=None, help="기준일 (YYYY-MM-DD, 기본 KST 오늘)")
    parser.add_argument("--dry-run", action="store_true", help="실제 API 호출 없이 실행 예정 목록만 출력")
    parser.add_argument("--include-outlook", action="store_true", help="Linux에서도 kpx_weekly_outlook 포함 실행")
    parser.add_argument("--summary-out", type=str, default=str(DEFAULT_SUMMARY_PATH))
    args = parser.parse_args()

    out = run_collection(
        mode=args.mode,
        target_date=args.date,
        dry_run=args.dry_run,
        include_outlook=args.include_outlook,
        summary_out=Path(args.summary_out) if args.summary_out else None,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if out["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()

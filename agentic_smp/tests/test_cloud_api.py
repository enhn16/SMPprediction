from __future__ import annotations

import unittest

import pandas as pd

from agentic_smp.src.api import build_detection_frame, parse_forecast_feed
from agentic_smp.src.flow1_feature_discovery.error_detector import detect_errors_from_frame


class CloudApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.date = "2026-11-10"
        self.payload = {
            "lastPublished": self.date,
            "dayinfo": {self.date: {"off": True}},
            "past": {
                "actual": {self.date: [0.0] * 24},
                "hourly": {
                    "1": {
                        self.date: [
                            [30.0] * 24,
                            [10.0] * 24,
                            [40.0] * 24,
                        ]
                    }
                },
            },
        }

    def test_parse_published_javascript_assignment(self) -> None:
        payload = parse_forecast_feed('window.SMP_DATA = {"lastPublished":"2026-11-10"};')
        self.assertEqual(payload["lastPublished"], self.date)

    def test_build_frame_and_detect_anomaly(self) -> None:
        frame, date = build_detection_frame(self.payload, None, 1)

        result = detect_errors_from_frame(frame, threshold_won=20, top_k=3)

        self.assertEqual(date, self.date)
        self.assertEqual(result.status, "anomaly_found")
        self.assertEqual(result.checked_dates, 1)
        self.assertEqual(result.anomalies[0].peak_error_hours, list(range(1, 25)))
        self.assertTrue(result.anomalies[0].offday)

    def test_rejects_missing_prediction_or_incomplete_hours(self) -> None:
        self.payload["past"]["hourly"]["1"].pop(self.date)
        with self.assertRaisesRegex(ValueError, "예측 자료가 없습니다"):
            build_detection_frame(self.payload, None, 1)

        self.payload["past"]["hourly"]["1"][self.date] = [[30.0] * 23, [10.0] * 24, [40.0] * 24]
        with self.assertRaisesRegex(ValueError, "24개 시간 자료"):
            build_detection_frame(self.payload, None, 1)

    def test_rejects_non_land_and_missing_input_data(self) -> None:
        frame, _ = build_detection_frame(self.payload, None, 1)
        with self.assertRaisesRegex(ValueError, "육지 데이터만"):
            detect_errors_from_frame(frame, region="제주")
        with self.assertRaisesRegex(ValueError, "비교 가능한"):
            detect_errors_from_frame(pd.DataFrame(columns=frame.columns))


if __name__ == "__main__":
    unittest.main()


import json
import logging
import threading
import time

from collections import deque
from pathlib import Path

import numpy as np
from prometheus_client import Gauge


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = PROJECT_ROOT / "configs" / "drift_baseline.json"

WINDOW_SIZE = 500
MIN_SAMPLES = 100
PSI_THRESHOLD = 0.2
EPSILON = 1e-6

logger = logging.getLogger(__name__)

DATA_DRIFT_PSI = Gauge(
    "data_drift_psi",
    "Population Stability Index for text features",
    ["feature"],
)

DATA_DRIFT_DETECTED = Gauge(
    "data_drift_detected",
    "Whether significant data drift is detected (1=yes, 0=no)",
)

DATA_DRIFT_WINDOW_SAMPLES = Gauge(
    "data_drift_window_samples",
    "Number of recent observations used for drift detection",
)

DATA_DRIFT_LAST_CHECK = Gauge(
    "data_drift_last_check_timestamp_seconds",
    "Unix timestamp of the latest drift check",
)


def extract_features(text):
    text = str(text)
    length = len(text)

    return {
        "char_length": float(length),
        "word_count": float(len(text.split())),
        "digit_ratio": (
            sum(ch.isdigit() for ch in text) / length
            if length else 0.0
        ),
        "non_ascii_ratio": (
            sum(ord(ch) > 127 for ch in text) / length
            if length else 0.0
        ),
    }


def calculate_psi(expected, actual):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    expected = np.clip(expected, EPSILON, None)
    actual = np.clip(actual, EPSILON, None)

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    return float(
        np.sum(
            (actual - expected)
            * np.log(actual / expected)
        )
    )


class DriftDetector:

    def __init__(self, baseline_path=BASELINE_PATH):
        with open(baseline_path, "r", encoding="utf-8") as file:
            self.baseline = json.load(file)

        self.features = self.baseline["features"]
        self.window = deque(maxlen=WINDOW_SIZE)
        self.lock = threading.Lock()

        DATA_DRIFT_DETECTED.set(0)
        DATA_DRIFT_WINDOW_SAMPLES.set(0)

        logger.info(
            "Drift detector initialized with %s reference samples",
            self.baseline["sample_count"],
        )

    def observe(self, text):
        feature_values = extract_features(text)

        with self.lock:
            self.window.append(feature_values)

            sample_count = len(self.window)
            DATA_DRIFT_WINDOW_SAMPLES.set(sample_count)

            if sample_count < MIN_SAMPLES:
                return None

            results = {}

            for feature_name, reference in self.features.items():
                edges = np.asarray(reference["edges"], dtype=float)
                expected = np.asarray(
                    reference["proportions"],
                    dtype=float,
                )

                values = np.asarray(
                    [item[feature_name] for item in self.window],
                    dtype=float,
                )

                actual_counts, _ = np.histogram(values, bins=edges)
                actual = actual_counts / actual_counts.sum()

                psi = calculate_psi(expected, actual)
                results[feature_name] = psi

                DATA_DRIFT_PSI.labels(
                    feature=feature_name
                ).set(psi)

            detected = any(
                psi >= PSI_THRESHOLD
                for psi in results.values()
            )

            DATA_DRIFT_DETECTED.set(1 if detected else 0)
            DATA_DRIFT_LAST_CHECK.set(time.time())

            if detected:
                logger.warning("Data drift detected: %s", results)
            else:
                logger.info("Data drift check: %s", results)

            return {
                "detected": detected,
                "psi": results,
                "sample_count": sample_count,
            }


DRIFT_DETECTOR = DriftDetector()

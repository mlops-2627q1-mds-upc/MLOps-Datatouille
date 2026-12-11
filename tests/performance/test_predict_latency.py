"""
Latency test of POST /predict against REQ-NF-10.

REQ-NF-10: the 95th percentile of 1,000 requests, sent 10 at a time, must be at most 500 ms.
Only  /predict without summary=true is measured.

The load test needs LATENCY_TEST_URL to point to a running API (local or deployed), and is
skipped without it. Each request stores a row in the API's database, so the API must use a
throwaway database, never the production one. The helper tests always run.

Optional variables: LATENCY_REQUESTS (default 1000), LATENCY_CONCURRENCY (default 10)
and LATENCY_WARMUP (default 20). Each run appends a record to -->
reports/latency/latency_runs.jsonl.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import platform
import time

import httpx
import pytest

from src.config import REPORTS_DIR

logger = logging.getLogger(__name__)

THRESHOLD_MS = 500.0
TEXT = "Hi team, the project meeting has been moved to Monday at 10. Please bring the report."
LATENCY_RUNS_FILE = REPORTS_DIR / "latency" / "latency_runs.jsonl"

LATENCY_TEST_URL = os.getenv("LATENCY_TEST_URL")
REQUESTS = int(os.getenv("LATENCY_REQUESTS", "1000"))
CONCURRENCY = int(os.getenv("LATENCY_CONCURRENCY", "10"))
WARMUP = int(os.getenv("LATENCY_WARMUP", "20"))


def percentile(sorted_values: list[float], pct: float) -> float:
    """
    Return the nearest-rank percentile of already sorted values.

    Args:
        sorted_values: Values sorted in ascending order.
        pct: Percentile between 0 (excluded) and 100.

    Returns:
        The smallest value with at least ``pct`` percent of the values at or below it.

    Raises:
        ValueError: If there are no values or ``pct`` is out of range.
    """
    if not sorted_values:
        raise ValueError("No values to compute a percentile from")
    if not 0 < pct <= 100:
        raise ValueError(f"Percentile must be in (0, 100], got {pct}")
    rank = math.ceil(pct / 100 * len(sorted_values))
    return sorted_values[rank - 1]


def build_record(
    times_ms: list[float], url: str, concurrency: int, failures: int
) -> dict[str, object]:
    """
    Build the summary record of one latency run.

    Args:
        times_ms: Durations of the successful requests, in milliseconds.
        url: Base URL of the tested API.
        concurrency: Number of simultaneous requests.
        failures: Number of failed requests.

    Returns:
        The record with percentiles, verdict and environment.
    """
    ordered = sorted(times_ms)
    p95 = percentile(ordered, 95)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "url": url,
        "requests": len(ordered) + failures,
        "failures": failures,
        "concurrency": concurrency,
        "p50_ms": round(percentile(ordered, 50), 1),
        "p95_ms": round(p95, 1),
        "max_ms": round(ordered[-1], 1),
        "threshold_ms": THRESHOLD_MS,
        "passed": failures == 0 and p95 <= THRESHOLD_MS,
        "environment": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
    }


def append_record(record: dict[str, object], path: Path) -> None:
    """
    Append a record as one JSON line to a file, creating its folder if needed.

    Args:
        record: Record to store.
        path: JSON Lines file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def send_request(client: httpx.Client, endpoint: str) -> float | None:
    """
    Send one prediction request and time it.

    Args:
        client: HTTP client, shared between threads.
        endpoint: Full URL of ``/predict``.

    Returns:
        The duration in milliseconds, or ``None`` if the request failed.
    """
    start = time.perf_counter()
    try:
        response = client.post(endpoint, json={"texts": [TEXT]})
        response.raise_for_status()
    except httpx.HTTPError as error:
        logger.warning("Request failed: %s", error)
        return None
    return (time.perf_counter() - start) * 1000


def test_percentile_nearest_rank() -> None:
    """Test of the nearest-rank percentile on 1..100."""
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 95) == 95.0
    assert percentile(values, 50) == 50.0
    assert percentile(values, 100) == 100.0


def test_percentile_rejects_empty_and_out_of_range() -> None:
    """Test of the errors on empty values and invalid percentiles."""
    with pytest.raises(ValueError):
        percentile([], 95)
    with pytest.raises(ValueError):
        percentile([1.0], 0)


def test_build_record_verdict() -> None:
    """Test of the verdict: pass under the threshold, fail over it or with failures."""
    fast = [100.0] * 100
    slow = [100.0] * 90 + [600.0] * 10
    assert build_record(fast, "http://api", 10, failures=0)["passed"] is True
    assert build_record(slow, "http://api", 10, failures=0)["passed"] is False
    assert build_record(fast, "http://api", 10, failures=1)["passed"] is False


def test_append_record_writes_json_lines(tmp_path: Path) -> None:
    """Test of the records appended as one JSON object per line."""
    path = tmp_path / "latency" / "runs.jsonl"
    append_record({"p95_ms": 1.0}, path)
    append_record({"p95_ms": 2.0}, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["p95_ms"] for line in lines] == [1.0, 2.0]


@pytest.mark.skipif(not LATENCY_TEST_URL, reason="LATENCY_TEST_URL is not set")
def test_predict_p95_latency() -> None:
    """Test of REQ-NF-10: p95 of POST /predict at most 500 ms under concurrent load."""
    assert LATENCY_TEST_URL is not None
    url = LATENCY_TEST_URL.rstrip("/")
    endpoint = f"{url}/predict"

    with httpx.Client(timeout=30.0) as client:
        client.get(f"{url}/health").raise_for_status()
        for _ in range(WARMUP):
            send_request(client, endpoint)

        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            results = list(pool.map(lambda _: send_request(client, endpoint), range(REQUESTS)))

    times = [t for t in results if t is not None]
    failures = len(results) - len(times)
    assert times, "All requests failed"

    record = build_record(times, url, CONCURRENCY, failures)
    append_record(record, LATENCY_RUNS_FILE)
    logger.info("Latency run: %s", json.dumps(record))

    assert failures == 0, f"{failures} of {REQUESTS} requests failed"
    assert record["p95_ms"] <= THRESHOLD_MS, record  # type: ignore[operator]

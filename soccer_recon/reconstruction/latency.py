"""Measure wall time, including concurrent windows and gaps between Chat commands."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

_LOG_LOCK = Lock()


@contextmanager
def timed(work_dir, stage):
    """Record an interval without changing the prediction or its frozen manifest."""
    start = time.time()
    tick = time.perf_counter()
    completed = False
    try:
        yield
        completed = True
    finally:
        elapsed = time.perf_counter() - tick
        event = dict(stage=stage, start=start, elapsed_s=round(elapsed, 4), completed=completed)
        root = Path(work_dir)
        if root.is_dir():
            with _LOG_LOCK, (root / "latency.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, separators=(",", ":")) + "\n")


def summarize(events):
    """Compute the union of measured intervals, counting overlapping work just once."""
    if not events:
        raise ValueError("No intervals to summarize")
    elapsed, failed = {}, []
    ordered = sorted(events, key=lambda row: row["start"])
    start = last = ordered[0]["start"]
    idle = 0.0
    for row in ordered:
        stage, duration, when = row["stage"], row["elapsed_s"], row["start"]
        idle += max(0, when - last)
        last = max(last, when + duration)
        elapsed[stage] = round(elapsed.get(stage, 0) + duration, 4)
        if not row["completed"]:
            failed.append(stage)
    return {
        "wall_s": round(last - start, 3),
        "measured_union_s": round(last - start - idle, 3),
        "unmeasured_gaps_s": round(idle, 3),
        "stage_s_including_overlap": elapsed,
        "failed_intervals": failed,
    }


def api_floor(calls):
    """Slowest single call per dependent stage, assuming unlimited parallelism within a stage."""
    maxima = {}
    for call in calls:
        stage = call.get("request", call["stage"]).split("/")[0]
        if stage.startswith("plan_chunk_"):
            stage = "plan"
        maxima[stage] = max(maxima.get(stage, 0), call.get("elapsed_s") or 0)
    return {"longest_calls_s": maxima, "model_lower_bound_s": round(sum(maxima.values()), 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path, help="Initial and reviewed folders of one run")
    args = parser.parse_args()
    events = []
    report = {}
    for path in args.directories:
        log = path / "latency.jsonl"
        if log.exists():
            events.extend(json.loads(line) for line in log.read_text().splitlines() if line.strip())
        usage = path / "api_usage.json"
        if usage.exists():
            calls = json.loads(usage.read_text()).get("api_calls", [])
            if calls:
                report.update(api_floor(calls))
    if events:
        report.update(summarize(events))
    if not report:
        parser.error("No latency.jsonl or API call timings found")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

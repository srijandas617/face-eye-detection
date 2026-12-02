"""Evaluate worker flags against manually labelled clips.

Run the worker with VIDEO_UPLOAD_DIR pointing at eval/clips, then run:
    python tools/evaluate.py eval/labels.json

The reported per-frame duration is client-observed HTTP request wall time
divided by the sampled-frame count estimated from the worker response.
"""

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

WORKER = "http://127.0.0.1:8000"
MATCH_TOLERANCE_MS = 1000
REQUEST_TIMEOUT_SECONDS = 600


def _interval_distance(flag, event):
    flag_start = flag["startMs"]
    flag_end = flag["endMs"]
    event_start = event["startMs"]
    event_end = event["endMs"]
    if flag_start < event_end and event_start < flag_end:
        return 0
    if flag_end <= event_start:
        return event_start - flag_end
    return flag_start - event_end


def _flag_matches_event(flag, event, tolerance_ms):
    if flag["type"] != event["type"]:
        return False

    overlaps = flag["startMs"] < event["endMs"] and event["startMs"] < flag["endMs"]
    start_is_near_event = (
        event["startMs"] - tolerance_ms
        <= flag["startMs"]
        <= event["endMs"] + tolerance_ms
    )
    return overlaps or start_is_near_event


def match_flags_to_events(flags, events, tolerance_ms=MATCH_TOLERANCE_MS):
    """Return one-to-one (flag_index, event_index) pairs with maximum cardinality.

    A pair is eligible when the intervals overlap, or when the flag starts
    within the event interval extended by the configured timing tolerance.
    """
    if tolerance_ms < 0:
        raise ValueError("tolerance_ms must be non-negative.")

    candidates = {}
    for flag_index, flag in enumerate(flags):
        matching_events = [
            event_index
            for event_index, event in enumerate(events)
            if _flag_matches_event(flag, event, tolerance_ms)
        ]
        candidates[flag_index] = sorted(
            matching_events,
            key=lambda event_index: (
                _interval_distance(flags[flag_index], events[event_index]),
                event_index,
            ),
        )

    event_to_flag = {}

    def assign(flag_index, visited_events):
        for event_index in candidates[flag_index]:
            if event_index in visited_events:
                continue
            visited_events.add(event_index)
            previous_flag = event_to_flag.get(event_index)
            if previous_flag is None or assign(previous_flag, visited_events):
                event_to_flag[event_index] = flag_index
                return True
        return False

    for flag_index in sorted(
        candidates,
        key=lambda index: (len(candidates[index]), index),
    ):
        assign(flag_index, set())

    return sorted(
        ((flag_index, event_index) for event_index, flag_index in event_to_flag.items()),
        key=lambda pair: pair[0],
    )


def analyze(filename, calibration=None):
    body = {"filename": filename}
    if calibration is not None:
        body["calibration"] = calibration
    request = urllib.request.Request(
        f"{WORKER}/analyze",
        data=json.dumps(body, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started_at = time.perf_counter()
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        result = json.loads(response.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - started_at) * 1000
    return result, elapsed_ms


def _validate_labels(data):
    if not isinstance(data, dict) or not isinstance(data.get("clips"), list):
        raise ValueError('Labels must be an object containing a "clips" array.')

    for clip_index, clip in enumerate(data["clips"]):
        if not isinstance(clip, dict):
            raise ValueError(f"Clip entry {clip_index} must be an object.")
        filename = clip.get("file")
        if not isinstance(filename, str) or not filename or Path(filename).name != filename:
            raise ValueError(f"Clip entry {clip_index} must have a filename without a directory path.")
        tags = clip.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(tag, str) and tag for tag in tags):
            raise ValueError(f"Clip {filename!r} must have a tags array of non-empty strings.")
        events = clip.get("events", [])
        if not isinstance(events, list):
            raise ValueError(f"Clip {filename!r} must have an events array.")
        for event_index, event in enumerate(events):
            if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                raise ValueError(f"Event {event_index} in {filename!r} must have a string type.")
            start_ms = event.get("startMs")
            end_ms = event.get("endMs")
            if (
                isinstance(start_ms, bool)
                or isinstance(end_ms, bool)
                or not isinstance(start_ms, int)
                or not isinstance(end_ms, int)
                or start_ms < 0
                or end_ms <= start_ms
            ):
                raise ValueError(
                    f"Event {event_index} in {filename!r} needs integer startMs/endMs "
                    "with 0 <= startMs < endMs."
                )


def _mean_signal_value(signals, key):
    values = []
    for signal in signals:
        value = signal.get("value", {}).get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            values.append(value)
    return sum(values) / len(values) if values else None


def _estimate_sampled_frames(result):
    interval_ms = result.get("sampleIntervalMs")
    analyzed_until_ms = result.get("analyzedUntilMs")
    if (
        isinstance(interval_ms, (int, float))
        and interval_ms > 0
        and isinstance(analyzed_until_ms, (int, float))
        and analyzed_until_ms >= 0
    ):
        return max(1, round(analyzed_until_ms / interval_ms) + 1), True
    signals = result.get("signals", [])
    return (len(signals), True) if isinstance(signals, list) else (0, True)


def _new_counts():
    return {"tp": 0, "fp": 0, "fn": 0}


def _metric_rows(counts):
    rows = {}
    for key, value in sorted(counts.items()):
        tp, fp, fn = value["tp"], value["fp"], value["fn"]
        rows[key] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        }
    return rows


def _evaluate_clips(clips):
    overall_counts = defaultdict(_new_counts)
    tag_counts = defaultdict(lambda: defaultdict(_new_counts))
    clip_results = []
    honest_minutes = 0.0
    honest_false_flags = 0

    for clip in clips:
        result, request_wall_ms = analyze(clip["file"], clip.get("calibration"))
        flags = result.get("flags", [])
        events = clip.get("events", [])
        matches = match_flags_to_events(flags, events)
        matched_flag_indices = {flag_index for flag_index, _ in matches}
        matched_event_indices = {event_index for _, event_index in matches}
        flag_types = {flag.get("type") for flag in flags if isinstance(flag.get("type"), str)}
        event_types = {event["type"] for event in events}
        tags = sorted(set(clip.get("tags", []))) or ["untagged"]

        per_clip_counts = {}
        for flag_type in sorted(flag_types | event_types):
            tp = sum(1 for flag_index, event_index in matches
                     if flags[flag_index]["type"] == flag_type and events[event_index]["type"] == flag_type)
            fp = sum(1 for index, flag in enumerate(flags)
                     if flag.get("type") == flag_type and index not in matched_flag_indices)
            fn = sum(1 for index, event in enumerate(events)
                     if event["type"] == flag_type and index not in matched_event_indices)
            per_clip_counts[flag_type] = {"tp": tp, "fp": fp, "fn": fn}
            for counter in (overall_counts[flag_type], *(tag_counts[tag][flag_type] for tag in tags)):
                counter["tp"] += tp
                counter["fp"] += fp
                counter["fn"] += fn

        duration_ms = result.get("durationMs", 0)
        if isinstance(duration_ms, (int, float)) and duration_ms > 0:
            duration_minutes = duration_ms / 60_000
            if "honest" in tags:
                honest_minutes += duration_minutes
                honest_false_flags += sum(
                    1 for index in range(len(flags)) if index not in matched_flag_indices
                )

        signals = result.get("signals", [])
        if not isinstance(signals, list):
            signals = []
        sampled_frame_estimate, estimate_is_approximate = _estimate_sampled_frames(result)
        per_frame_ms = (
            request_wall_ms / sampled_frame_estimate
            if sampled_frame_estimate > 0
            else None
        )
        gaze_conflict_signal_count = sum(
            1
            for signal in signals
            if signal.get("value", {}).get("gaze_agreement") == "conflict"
        )
        means = {
            key: _mean_signal_value(signals, key)
            for key in ("face_count", "landmark_face_count", "detector_face_count", "haar_face_count")
        }
        clip_summary = {
            "file": clip["file"],
            "tags": tags,
            "flagCount": len(flags),
            "analyzedUntilMs": result.get("analyzedUntilMs"),
            "durationMs": duration_ms,
            "sampledFrameCountEstimate": sampled_frame_estimate,
            "sampledFrameCountIsApproximate": estimate_is_approximate,
            "workerRequestWallMs": round(request_wall_ms, 2),
            "requestWallMsPerSampledFrame": round(per_frame_ms, 2) if per_frame_ms is not None else None,
            "meanFaceCounts": means,
            "gazeConflictSignalCount": gaze_conflict_signal_count,
            "metricsByType": per_clip_counts,
        }
        clip_results.append(clip_summary)
        _print_clip_summary(clip_summary)

    honest_rate = honest_false_flags / honest_minutes if honest_minutes else None
    return {
        "matchToleranceMs": MATCH_TOLERANCE_MS,
        "clipsEvaluated": len(clip_results),
        "overallByType": _metric_rows(overall_counts),
        "byTagAndType": {
            tag: _metric_rows(counts)
            for tag, counts in sorted(tag_counts.items())
        },
        "honestFalseFlags": honest_false_flags,
        "honestMinutes": round(honest_minutes, 4),
        "honestFlagsPerMinute": honest_rate,
        "clips": clip_results,
    }


def _format_metric(value):
    return "n/a" if value is None else f"{value:.2f}"


def _print_table(title, rows):
    print(f"\n{title}")
    print(f"{'Type':<26} {'TP':>5} {'FP':>5} {'FN':>5} {'Precision':>10} {'Recall':>8}")
    for flag_type, counts in rows.items():
        print(
            f"{flag_type:<26} {counts['tp']:>5} {counts['fp']:>5} {counts['fn']:>5} "
            f"{_format_metric(counts['precision']):>10} {_format_metric(counts['recall']):>8}"
        )


def _print_clip_summary(summary):
    means = summary["meanFaceCounts"]

    def show_mean(value):
        return "n/a" if value is None else f"{value:.2f}"

    per_frame = summary["requestWallMsPerSampledFrame"]
    print(
        f"{summary['file']}: {summary['flagCount']} flags, "
        f"analyzedUntil={summary['analyzedUntilMs']} ms, "
        f"mean face counts (face/landmark/YuNet/Haar)="
        f"{show_mean(means['face_count'])}/{show_mean(means['landmark_face_count'])}/"
        f"{show_mean(means['detector_face_count'])}/{show_mean(means['haar_face_count'])}, "
        f"gaze conflict signals={summary['gazeConflictSignalCount']}, "
        f"request wall time/sample={show_mean(per_frame)} ms "
        "(estimated sampled-frame count)"
    )


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate analysis-worker flags against labelled clips."
    )
    parser.add_argument(
        "labels",
        nargs="?",
        default="eval/labels.json",
        help="labels JSON path (default: eval/labels.json)",
    )
    parser.add_argument(
        "--out",
        help="write the complete evaluation report as JSON to this path",
    )
    parser.add_argument(
        "--tag",
        action="append",
        dest="tags",
        help="evaluate clips with this tag; repeat to select multiple tags",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    labels_path = Path(args.labels)
    try:
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        _validate_labels(labels)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Could not read labels: {error}", file=sys.stderr)
        return 2

    selected_tags = set(args.tags or [])
    clips = [
        clip
        for clip in labels["clips"]
        if not selected_tags or selected_tags.intersection(clip.get("tags", []))
    ]
    if not clips:
        print("No clips match the selected labels and tag filter.", file=sys.stderr)
        return 2

    try:
        report = _evaluate_clips(clips)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1

    _print_table("Overall by flag type", report["overallByType"])
    for tag, rows in report["byTagAndType"].items():
        _print_table(f"By clip tag: {tag}", rows)
    honest_rate = report["honestFlagsPerMinute"]
    print(
        "\nHonest baseline: "
        f"{report['honestFalseFlags']} false flags in {report['honestMinutes']:.2f} minutes; "
        f"{_format_metric(honest_rate)} flags/minute"
    )

    if args.out:
        output_path = Path(args.out)
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        except OSError as error:
            print(f"Could not write results: {error}", file=sys.stderr)
            return 1
        print(f"\nWrote JSON results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

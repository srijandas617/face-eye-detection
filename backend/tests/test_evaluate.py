import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tools.evaluate import _evaluate_clips, _print_clip_summary, match_flags_to_events


class MatchFlagsToEventsTests(unittest.TestCase):
    def test_matches_overlapping_events_of_the_same_type(self):
        flags = [{"type": "gaze_left", "startMs": 3000, "endMs": 5000}]
        events = [{"type": "gaze_left", "startMs": 3500, "endMs": 6000}]

        self.assertEqual(match_flags_to_events(flags, events), [(0, 0)])

    def test_accepts_flag_start_within_tolerance_of_event(self):
        flags = [
            {"type": "gaze_left", "startMs": 8000, "endMs": 8500},
            {"type": "gaze_left", "startMs": 8001, "endMs": 8500},
        ]
        events = [{"type": "gaze_left", "startMs": 3000, "endMs": 7000}]

        self.assertEqual(match_flags_to_events(flags[:1], events), [(0, 0)])
        self.assertEqual(match_flags_to_events(flags[1:], events), [])

    def test_only_matches_flags_to_the_same_event_type(self):
        flags = [{"type": "gaze_right", "startMs": 3000, "endMs": 5000}]
        events = [{"type": "gaze_left", "startMs": 3000, "endMs": 5000}]

        self.assertEqual(match_flags_to_events(flags, events), [])

    def test_matching_is_one_to_one(self):
        flags = [
            {"type": "no_face_visible", "startMs": 1000, "endMs": 3000},
            {"type": "no_face_visible", "startMs": 1500, "endMs": 3500},
        ]
        events = [{"type": "no_face_visible", "startMs": 1200, "endMs": 2500}]

        self.assertEqual(match_flags_to_events(flags, events), [(0, 0)])

    def test_finds_maximum_one_to_one_matching_for_ambiguous_candidates(self):
        flags = [
            {"type": "gaze_up", "startMs": 2000, "endMs": 2500},
            {"type": "gaze_up", "startMs": 1000, "endMs": 1500},
        ]
        events = [
            {"type": "gaze_up", "startMs": 1000, "endMs": 2000},
            {"type": "gaze_up", "startMs": 3000, "endMs": 4000},
        ]

        matches = match_flags_to_events(flags, events)

        self.assertEqual(len(matches), 2)
        self.assertEqual(len({flag_index for flag_index, _ in matches}), 2)
        self.assertEqual(len({event_index for _, event_index in matches}), 2)

    def test_rejects_negative_tolerance(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            match_flags_to_events([], [], tolerance_ms=-1)


class FaceCountSummaryTests(unittest.TestCase):
    def test_summary_includes_yunet_and_haar_face_counts(self):
        worker_result = {
            "durationMs": 1000,
            "signals": [
                {
                    "value": {
                        "face_count": 2,
                        "landmark_face_count": 1,
                        "detector_face_count": 1,
                        "haar_face_count": 2,
                    }
                }
            ],
            "flags": [],
        }

        with (
            patch("tools.evaluate.analyze", return_value=(worker_result, 100.0)),
            patch("tools.evaluate._print_clip_summary"),
        ):
            result = _evaluate_clips([{"file": "clip.webm", "tags": [], "events": []}])

        self.assertEqual(
            result["clips"][0]["meanFaceCounts"],
            {
                "face_count": 2.0,
                "landmark_face_count": 1.0,
                "detector_face_count": 1.0,
                "haar_face_count": 2.0,
            },
        )
        output = io.StringIO()
        with redirect_stdout(output):
            _print_clip_summary(result["clips"][0])
        self.assertIn("mean face counts (face/landmark/YuNet/Haar)=2.00/1.00/1.00/2.00", output.getvalue())


if __name__ == "__main__":
    unittest.main()

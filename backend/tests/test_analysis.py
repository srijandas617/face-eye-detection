import asyncio
import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from analysis.app import (
    CalibrationPoint,
    EYE_LOOK_KEYS,
    GazeCalibration,
    LIVE_CALIBRATIONS,
    LIVE_TRACKERS,
    MediaPipeObjectDetector,
    PARTIAL_FACE_MIN_SCORE,
    PersistentFlagTracker,
    SAMPLE_INTERVAL_MS,
    THRESHOLDS,
    YUNET_MODEL,
    YuNetDetector,
    analyze_frame,
    _build_flags,
    _blendshape_zone,
    classify_face_state,
    _eye_look_from_blendshapes,
    _eye_glare_ratio,
    _eye_width_px,
    _gaze_diagnostic_record,
    _face_frame_visibility,
    _fit_gaze_calibration,
    _frame_analysis_signal,
    fuse_gaze_zones,
    _gaze_zone,
    _mapped_gaze,
    _screen_zone,
    finalize_live_session,
    gaze_sample,
)


def frame_signal(
    timestamp_ms,
    *,
    brightness=120,
    sharpness=100,
    face_count=1,
    landmark_face_count=None,
    face_state=None,
    person_count=1,
    profile_face_count=0,
    face_out_of_frame=False,
    half_face_visible=False,
    face_near_edge=False,
    face_detection_usable=True,
    detected_objects=None,
    head_yaw=0,
    head_pitch=0,
    head_roll=0,
    gaze_zone="center",
    gaze_calibrated=False,
    gaze_off_screen=False,
    looking_away=False,
    eyes_closed=False,
):
    landmark_face_count = face_count if landmark_face_count is None else landmark_face_count
    if face_state is None:
        if landmark_face_count == 0:
            face_state = "no_face" if face_count == 0 and face_detection_usable else "unknown"
        elif max(face_count, landmark_face_count) > 1:
            face_state = "multiple_faces"
        elif face_out_of_frame or half_face_visible:
            face_state = "partial_face"
        else:
            face_state = "ok"
    return {
        "timestampMs": timestamp_ms,
        "value": {
            "brightness": brightness,
            "sharpness": sharpness,
            "face_count": face_count,
            "landmark_face_count": landmark_face_count,
            "face_state": face_state,
            "person_count": person_count,
            "profile_face_count": profile_face_count,
            "face_out_of_frame": face_out_of_frame,
            "half_face_visible": half_face_visible,
            "face_near_edge": face_near_edge,
            "face_detection_usable": face_detection_usable,
            "detected_objects": detected_objects or [],
            "head_yaw": head_yaw,
            "head_pitch": head_pitch,
            "head_roll": head_roll,
            "gaze_zone": gaze_zone,
            "gaze_calibrated": gaze_calibrated,
            "gaze_off_screen": gaze_off_screen,
            "looking_away": looking_away,
            "eyes_closed": eyes_closed,
        },
    }


def category(name, score):
    return SimpleNamespace(category_name=name, display_name=name, score=score)


class BlendshapeZoneTests(unittest.TestCase):
    def test_blendshape_zone_maps_four_directions(self):
        cases = (
            ("up", {"eyeLookUpLeft": 0.8, "eyeLookUpRight": 0.7}),
            ("down", {"eyeLookDownLeft": 0.8, "eyeLookDownRight": 0.7}),
            ("left", {"eyeLookOutLeft": 0.8, "eyeLookInRight": 0.7}),
            ("right", {"eyeLookInLeft": 0.8, "eyeLookOutRight": 0.7}),
        )
        for expected, direction_scores in cases:
            with self.subTest(direction=expected):
                shapes = [
                    category(key, direction_scores.get(key, 0.0))
                    for key in EYE_LOOK_KEYS
                ]
                self.assertEqual(
                    _blendshape_zone(_eye_look_from_blendshapes(shapes)),
                    expected,
                )

    def test_blendshape_zone_below_threshold_is_center(self):
        shapes = [
            category(key, 0.29 if key in ("eyeLookUpLeft", "eyeLookUpRight") else 0.0)
            for key in EYE_LOOK_KEYS
        ]

        self.assertEqual(
            _blendshape_zone(_eye_look_from_blendshapes(shapes), threshold=0.3),
            "center",
        )

    def test_missing_blendshape_keys_are_unknown(self):
        eye_look = _eye_look_from_blendshapes([category("jawOpen", 0.9)])

        self.assertIsNone(eye_look)
        self.assertEqual(_blendshape_zone(eye_look), "unknown")

    def test_frame_signal_exposes_blendshape_diagnostics(self):
        shapes = [
            category(key, 0.7 if key == "eyeLookOutLeft" else 0.6 if key == "eyeLookInRight" else 0.0)
            for key in EYE_LOOK_KEYS
        ]
        landmark_result = SimpleNamespace(
            face_landmarks=[object()],
            facial_transformation_matrixes=[],
            face_blendshapes=[shapes],
        )
        detectors = SimpleNamespace(detect=Mock(return_value=([], [])))

        with (
            patch("analysis.app.FACE_DETECTOR.detect", return_value=[]),
            patch("analysis.app.LANDMARK_DETECTOR.detect", return_value=landmark_result),
            patch("analysis.app.OBJECT_DETECTOR.detect", return_value=([], 0)),
            patch("analysis.app._face_frame_visibility", return_value=(False, False)),
            patch("analysis.app._eye_glare_ratio", return_value=0.12345),
            patch("analysis.app._eye_width_px", return_value=27.86),
            patch(
                "analysis.app._face_landmark_features",
                return_value={
                    "head_pose": None,
                    "gaze_features": None,
                    "eye_aspect_ratio": None,
                },
            ),
        ):
            signal = _frame_analysis_signal(
                np.zeros((64, 64, 3), dtype=np.uint8),
                0,
                detectors,
            )

        self.assertEqual(signal["value"]["blend_zone"], "left")
        self.assertEqual(signal["value"]["eye_look_scores"]["eyeLookOutLeft"], 0.7)
        self.assertEqual(signal["value"]["eye_look_scores"]["eyeLookInRight"], 0.6)
        self.assertEqual(signal["value"]["eye_glare_ratio"], 0.123)
        self.assertEqual(signal["value"]["eye_width_px"], 27.9)
        self.assertEqual(signal["value"]["gaze_zone"], "left")
        self.assertEqual(signal["value"]["gaze_agreement"], "single_source")
        self.assertEqual(
            signal["value"]["gaze_sources"],
            {"iris": "unknown", "blend": "left", "deep": None},
        )
        self.assertFalse(signal["value"]["gaze_conflict"])


class EyeQualityTests(unittest.TestCase):
    @staticmethod
    def _landmarks():
        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
        for index, x, y in (
            (33, 0.2, 0.4),
            (133, 0.4, 0.4),
            (159, 0.3, 0.35),
            (145, 0.3, 0.45),
            (362, 0.6, 0.4),
            (263, 0.8, 0.4),
            (386, 0.7, 0.35),
            (374, 0.7, 0.45),
        ):
            landmarks[index] = SimpleNamespace(x=x, y=y)
        return landmarks

    def test_saturated_eye_region_has_high_glare_ratio(self):
        gray = np.full((100, 100), 128, dtype=np.uint8)
        gray[29:51, 16:44] = 255

        ratio = _eye_glare_ratio(gray, self._landmarks(), 100, 100)

        self.assertGreaterEqual(ratio, 0.9)

    def test_normal_eye_region_has_low_glare_ratio(self):
        gray = np.full((100, 100), 128, dtype=np.uint8)

        ratio = _eye_glare_ratio(gray, self._landmarks(), 100, 100)

        self.assertLessEqual(ratio, 0.1)

    def test_eye_width_is_the_smaller_corner_span_in_pixels(self):
        width = _eye_width_px(self._landmarks(), 100, 100)

        self.assertAlmostEqual(width, 20.0)


class FaceStateTests(unittest.TestCase):
    def setUp(self):
        self.box = {"box": (10, 10, 40, 40), "score": 0.9}

    def test_no_face_requires_usable_frame(self):
        self.assertEqual(classify_face_state(0, [], False, False, True), "no_face")
        self.assertEqual(classify_face_state(0, [], False, False, False), "unknown")

    def test_detector_only_face_requires_usable_frame_and_minimum_score(self):
        low_score_box = {"box": (10, 10, 40, 40), "score": PARTIAL_FACE_MIN_SCORE - 0.01}

        self.assertEqual(classify_face_state(0, [self.box], False, False, True), "partial_face")
        self.assertEqual(classify_face_state(0, [self.box], False, False, False), "unknown")
        self.assertEqual(classify_face_state(0, [low_score_box], False, False, True), "unknown")
        self.assertEqual(
            classify_face_state(0, [{"box": self.box["box"], "score": None}], False, False, True),
            "unknown",
        )

    def test_landmark_face_states(self):
        self.assertEqual(classify_face_state(1, [self.box], False, False, True), "ok")
        self.assertEqual(classify_face_state(1, [self.box], True, False, True), "partial_face")
        self.assertEqual(classify_face_state(1, [self.box], False, True, True), "partial_face")

    def test_multiple_faces_from_detector_or_landmarks(self):
        second_box = {"box": (60, 10, 40, 40), "score": 0.91}

        self.assertEqual(
            classify_face_state(0, [self.box, second_box], False, False, True),
            "multiple_faces",
        )
        self.assertEqual(classify_face_state(2, [], False, False, True), "multiple_faces")
        self.assertEqual(
            classify_face_state(1, [self.box, second_box], False, False, True),
            "multiple_faces",
        )


class YuNetDetectorTests(unittest.TestCase):
    @unittest.skipUnless(YUNET_MODEL.is_file(), "YuNet model not installed")
    def test_model_runs_on_empty_frame(self):
        faces = YuNetDetector().detect(np.zeros((320, 320, 3), dtype=np.uint8))

        self.assertEqual(faces, [])


class PersonCountTests(unittest.TestCase):
    def test_object_detector_returns_person_count_separately(self):
        detections = [
            SimpleNamespace(categories=[category("person", 0.9)]),
            SimpleNamespace(categories=[category("person", 0.8)]),
            SimpleNamespace(categories=[category("cell phone", 0.876)]),
            SimpleNamespace(categories=[]),
        ]
        object_detector = MediaPipeObjectDetector.__new__(MediaPipeObjectDetector)
        object_detector.detector = SimpleNamespace(detect=Mock(return_value=SimpleNamespace(detections=detections)))
        object_detector.lock = threading.Lock()

        objects, person_count = object_detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))

        self.assertEqual(person_count, 2)
        self.assertEqual(objects, [{"label": "cell phone", "confidence": 0.876}])


class FaceDetectorSignalTests(unittest.TestCase):
    def test_signal_uses_configured_source_and_reports_both_counts(self):
        frame = np.indices((64, 64)).sum(axis=0).astype(np.uint8) % 2 * 255
        frame = np.repeat(frame[:, :, None], 3, axis=2)
        haar_boxes = [(10, 10, 20, 20), (35, 10, 20, 20)]
        yunet_faces = [{"box": (10, 10, 20, 20), "score": 0.9}]
        landmark_result = SimpleNamespace(
            face_landmarks=[],
            facial_transformation_matrixes=[],
            face_blendshapes=[],
        )
        haar_detector = SimpleNamespace(detect=Mock(return_value=(haar_boxes, [])))

        signals = {}
        for source in ("yunet", "legacy"):
            with (
                patch("analysis.app.FACE_DETECTOR.detect", return_value=yunet_faces),
                patch("analysis.app.LANDMARK_DETECTOR.detect", return_value=landmark_result),
                patch("analysis.app.OBJECT_DETECTOR.detect", return_value=([], 2)),
                patch("analysis.app.FACE_STATE_SOURCE", source),
            ):
                signals[source] = _frame_analysis_signal(frame, 0, haar_detector)

        for signal in signals.values():
            self.assertEqual(signal["value"]["detector_face_count"], 1)
            self.assertEqual(signal["value"]["haar_face_count"], 2)
            self.assertEqual(signal["value"]["face_count"], 1)
            self.assertEqual(signal["value"]["person_count"], 2)
            self.assertEqual(signal["value"]["gaze_agreement"], "gated")
            self.assertFalse(signal["value"]["gaze_conflict"])
            self.assertEqual(
                signal["value"]["gaze_sources"],
                {"iris": "unknown", "blend": "unknown", "deep": None},
            )
        self.assertEqual(signals["yunet"]["value"]["face_state"], "partial_face")
        self.assertEqual(signals["legacy"]["value"]["face_state"], "unknown")


class GazeSampleTests(unittest.TestCase):
    class FakeRequest:
        async def body(self):
            return b"jpeg"

    def test_gaze_sample_returns_eye_aspect_ratio(self):
        landmark_result = SimpleNamespace(
            face_landmarks=[object()],
            facial_transformation_matrixes=[],
        )
        features = {
            "gaze_features": [0.4, 0.6],
            "head_pose": [1.0, 2.0, 3.0],
            "eye_aspect_ratio": 0.27,
        }
        with (
            patch("analysis.app._decode_frame", return_value=np.zeros((32, 32, 3), dtype=np.uint8)),
            patch("analysis.app.LANDMARK_DETECTOR.detect", return_value=landmark_result),
            patch("analysis.app._face_landmark_features", return_value=features),
        ):
            result = asyncio.run(gaze_sample(self.FakeRequest()))

        self.assertEqual(result["eyeAspectRatio"], 0.27)

    def test_gaze_sample_without_face_returns_null_eye_aspect_ratio(self):
        landmark_result = SimpleNamespace(
            face_landmarks=[],
            facial_transformation_matrixes=[],
        )
        with (
            patch("analysis.app._decode_frame", return_value=np.zeros((32, 32, 3), dtype=np.uint8)),
            patch("analysis.app.LANDMARK_DETECTOR.detect", return_value=landmark_result),
        ):
            result = asyncio.run(gaze_sample(self.FakeRequest()))

        self.assertIsNone(result["eyeAspectRatio"])


class GazeFusionTests(unittest.TestCase):
    def test_fusion_agreement_conflict_neutral_single_source_and_none(self):
        self.assertEqual(
            fuse_gaze_zones({"screen": "left", "blend": "left", "deep": "up"}),
            ("left", "agreement"),
        )
        self.assertEqual(
            fuse_gaze_zones({"screen": "center", "blend": "left"}),
            ("left", "single_source"),
        )
        self.assertEqual(
            fuse_gaze_zones({"iris": "center", "blend": "up"}),
            ("up", "single_source"),
        )
        self.assertEqual(
            fuse_gaze_zones({"iris": "down", "blend": "up"}),
            ("uncertain", "conflict"),
        )
        self.assertEqual(
            fuse_gaze_zones({"iris": "center", "blend": "center"}),
            ("center", "neutral"),
        )
        self.assertEqual(
            fuse_gaze_zones({"screen": None, "blend": "up"}),
            ("up", "single_source"),
        )
        self.assertEqual(
            fuse_gaze_zones({"screen": None, "blend": "unknown"}),
            ("unknown", "none"),
        )

    def _analyze_signal(
        self,
        head_pose,
        gaze_features,
        blendshapes,
        calibration=None,
        eye_aspect_ratio=None,
    ):
        landmark_result = SimpleNamespace(
            face_landmarks=[object()],
            facial_transformation_matrixes=[],
            face_blendshapes=[blendshapes],
        )
        detectors = SimpleNamespace(detect=Mock(return_value=([], [])))
        features = {
            "head_pose": head_pose,
            "gaze_features": gaze_features,
            "eye_aspect_ratio": eye_aspect_ratio,
        }

        with (
            patch("analysis.app.FACE_DETECTOR.detect", return_value=[]),
            patch("analysis.app.LANDMARK_DETECTOR.detect", return_value=landmark_result),
            patch("analysis.app.OBJECT_DETECTOR.detect", return_value=([], 0)),
            patch("analysis.app.FACE_STATE_SOURCE", "yunet"),
            patch("analysis.app._face_frame_visibility", return_value=(False, False)),
            patch("analysis.app._face_landmark_features", return_value=features),
            patch("analysis.app._eye_glare_ratio", return_value=0.0),
            patch("analysis.app._eye_width_px", return_value=30.0),
        ):
            return _frame_analysis_signal(
                np.full((64, 64, 3), 120, dtype=np.uint8),
                0,
                detectors,
                calibration,
            )

    def test_uncalibrated_gaze_is_not_gated_by_head_pose(self):
        signal = self._analyze_signal(
            [35.0, 30.0, 0.0],
            [0.9, 0.5],
            [],
        )

        self.assertEqual(signal["value"]["gaze_zone"], "left")
        self.assertEqual(signal["value"]["gaze_agreement"], "single_source")
        self.assertFalse(signal["value"]["gaze_calibrated"])
        self.assertTrue(signal["value"]["looking_away"])

    def test_calibrated_neutral_iris_does_not_veto_blendshape_direction(self):
        shapes = [
            category(
                key,
                0.7 if key == "eyeLookOutLeft" else 0.6 if key == "eyeLookInRight" else 0.0,
            )
            for key in EYE_LOOK_KEYS
        ]
        calibration = {
            "coefficients": [[1, 0], [0, 1], [0, 0]],
            "headPoseBaseline": [0, 0, 0],
            "earBaseline": 0.3,
            "version": 1,
        }
        signal = self._analyze_signal(
            [0.0, 0.0, 0.0],
            [0.5, 0.5],
            shapes,
            calibration,
        )

        self.assertEqual(signal["value"]["gaze_zone"], "left")
        self.assertEqual(signal["value"]["gaze_agreement"], "single_source")
        self.assertFalse(signal["value"]["gaze_conflict"])
        self.assertEqual(
            signal["value"]["gaze_sources"],
            {"iris": "center", "blend": "left", "deep": None},
        )
        self.assertEqual(signal["value"]["screen_gaze_zone"], "center")

    def test_calibrated_up_and_down_are_not_vetoed_by_neutral_blendshape(self):
        calibration = {
            "coefficients": [[1, 0], [0, 1], [0, 0]],
            "headPoseBaseline": [0, 0, 0],
            "version": 1,
        }

        for direction, vertical in (("up", 0.35), ("down", 0.65)):
            with self.subTest(direction=direction):
                neutral_shapes = [category(key, 0.0) for key in EYE_LOOK_KEYS]
                eye_aspect_ratio = 0.16 if direction == "down" else 0.25
                signal = self._analyze_signal(
                    [0.0, 0.0, 0.0],
                    [0.5, vertical],
                    neutral_shapes,
                    calibration,
                    eye_aspect_ratio=eye_aspect_ratio,
                )
                self.assertEqual(signal["value"]["gaze_sources"]["blend"], "center")
                self.assertEqual(signal["value"]["gaze_zone"], direction)
                self.assertEqual(signal["value"]["gaze_agreement"], "single_source")
                repeated_signals = [
                    {
                        **signal,
                        "timestampMs": timestamp,
                        "value": dict(signal["value"]),
                    }
                    for timestamp in range(0, 2400, SAMPLE_INTERVAL_MS)
                ]
                flag_types = {flag["type"] for flag in _build_flags(repeated_signals)}
                self.assertIn(f"gaze_{direction}", flag_types)

    def test_calibrated_on_screen_up_and_down_gaze_flags(self):
        calibration = {
            "coefficients": [[1, 0], [0, 1], [0, 0]],
            "headPoseBaseline": [0, 0, 0],
            "version": 1,
        }
        cases = (
            ("up", 0.35, ("eyeLookUpLeft", "eyeLookUpRight")),
            ("down", 0.65, ("eyeLookDownLeft", "eyeLookDownRight")),
        )

        for direction, vertical, active_keys in cases:
            with self.subTest(direction=direction):
                shapes = [
                    category(key, 0.35 if key in active_keys else 0.0)
                    for key in EYE_LOOK_KEYS
                ]
                signal = self._analyze_signal(
                    [0.0, 0.0, 0.0],
                    [0.5, vertical],
                    shapes,
                    calibration,
                    eye_aspect_ratio=0.19,
                )

                self.assertEqual(signal["value"]["screen_gaze_zone"], "center")
                self.assertEqual(signal["value"]["gaze_zone"], direction)
                self.assertEqual(signal["value"]["gaze_agreement"], "agreement")
                self.assertFalse(signal["value"]["eyes_closed"])
                self.assertTrue(signal["value"]["gaze_quality_ok"])
                repeated_signals = [
                    {
                        **signal,
                        "timestampMs": timestamp,
                        "value": dict(signal["value"]),
                    }
                    for timestamp in range(0, 2400, SAMPLE_INTERVAL_MS)
                ]
                flag_types = {flag["type"] for flag in _build_flags(repeated_signals)}
                self.assertIn(f"gaze_{direction}", flag_types)

    def test_calibrated_off_screen_detection_uses_screen_fusion(self):
        shapes = [
            category(
                key,
                0.6 if key in ("eyeLookOutLeft", "eyeLookInRight") else 0.0,
            )
            for key in EYE_LOOK_KEYS
        ]
        calibration = {
            "coefficients": [[0, 0], [0, 0], [-0.2, 0.5]],
            "headPoseBaseline": [0, 0, 0],
            "version": 1,
        }

        signal = self._analyze_signal(
            [0.0, 0.0, 0.0],
            [0.5, 0.5],
            shapes,
            calibration,
        )

        self.assertEqual(signal["value"]["gaze_zone"], "left")
        self.assertEqual(signal["value"]["off_screen_zone"], "left")
        self.assertTrue(signal["value"]["gaze_off_screen"])

    def test_calibrated_gaze_is_gated_for_non_forward_head(self):
        calibration = {
            "coefficients": [[1, 0], [0, 1], [0, 0]],
            "headPoseBaseline": [0, 0, 0],
            "version": 1,
        }
        signal = self._analyze_signal(
            [35.0, 0.0, 0.0],
            [0.5, 0.5],
            [],
            calibration,
        )

        self.assertEqual(signal["value"]["gaze_zone"], "unknown")
        self.assertEqual(signal["value"]["gaze_agreement"], "gated")
        self.assertFalse(signal["value"]["gaze_conflict"])


class GazeDiagnosticsTests(unittest.TestCase):
    def test_diagnostic_record_explains_eye_and_fusion_gates(self):
        signal = {
            "timestampMs": 1200,
            "value": {
                "eye_aspect_ratio": 0.18,
                "eyes_closed": True,
                "gaze_quality_ok": False,
                "eye_glare_ratio": 0.07,
                "eye_width_px": 32.0,
                "head_yaw": 0.0,
                "head_pitch": 0.0,
                "gaze_horizontal": 0.5,
                "gaze_vertical": 0.2,
                "gaze_sources": {"iris": "center", "blend": "up", "deep": None},
                "gaze_agreement": "conflict",
                "gaze_zone": "unknown",
            },
        }

        record = _gaze_diagnostic_record(signal, {"earBaseline": 0.3})

        self.assertAlmostEqual(record["closedThreshold"], 0.12)
        self.assertTrue(record["headForward"])
        self.assertEqual(
            record["blockers"],
            ["eyes_closed", "fusion_conflict", "gaze_quality", "gaze_zone_unavailable"],
        )


class EarBaselineTests(unittest.TestCase):
    @staticmethod
    def _points(eye_aspect_ratios):
        points = []
        index = 0
        for y in (0.1, 0.5, 0.9):
            for x in (0.1, 0.5, 0.9):
                points.append(
                    CalibrationPoint(
                        screenX=x,
                        screenY=y,
                        gazeFeatures=[(x - 0.1) / 0.8, (y - 0.1) / 0.8],
                        headPose=[0.0, 0.0, 0.0],
                        eyeAspectRatio=eye_aspect_ratios[index],
                    )
                )
                index += 1
        return points

    def test_fit_stores_median_ear_baseline_with_at_least_five_values(self):
        points = self._points([0.20, 0.22, 0.24, 0.26, 0.28, None, None, None, None])
        with patch.dict(os.environ):
            os.environ.pop("CALIBRATION_USE_HEAD_POSE", None)
            calibration = _fit_gaze_calibration(points)

        self.assertAlmostEqual(calibration["earBaseline"], 0.24)
        self.assertAlmostEqual(
            GazeCalibration.model_validate(calibration).ear_baseline,
            0.24,
        )

    def test_fit_leaves_ear_baseline_empty_with_fewer_than_five_values(self):
        points = self._points([0.20, 0.22, 0.24, 0.26, None, None, None, None, None])
        with patch.dict(os.environ):
            os.environ.pop("CALIBRATION_USE_HEAD_POSE", None)
            calibration = _fit_gaze_calibration(points)

        self.assertIsNone(calibration["earBaseline"])
        legacy = GazeCalibration.model_validate(
            {
                "coefficients": [[1, 0], [0, 1], [0, 0]],
                "headPoseBaseline": [0, 0, 0],
            }
        )
        self.assertEqual(legacy.version, 1)
        self.assertIsNone(legacy.ear_baseline)

    def test_legacy_and_personalized_calibrations_use_compatible_thresholds(self):
        frame = np.indices((64, 64)).sum(axis=0).astype(np.uint8) % 2 * 255
        frame = np.repeat(frame[:, :, None], 3, axis=2)
        landmark_result = SimpleNamespace(
            face_landmarks=[object()],
            facial_transformation_matrixes=[],
            face_blendshapes=[],
        )
        features = {
            "head_pose": [0.0, 0.0, 0.0],
            "gaze_features": [0.5, 0.5],
            "eye_aspect_ratio": 0.16,
        }
        haar_detector = SimpleNamespace(detect=Mock(return_value=([], [])))

        def eyes_closed(calibration, eye_ratio):
            frame_features = {**features, "eye_aspect_ratio": eye_ratio}
            with (
                patch("analysis.app.FACE_DETECTOR.detect", return_value=[]),
                patch("analysis.app.LANDMARK_DETECTOR.detect", return_value=landmark_result),
                patch("analysis.app.OBJECT_DETECTOR.detect", return_value=([], 1)),
                patch("analysis.app._face_frame_visibility", return_value=(False, False)),
                patch("analysis.app._face_landmark_features", return_value=frame_features),
                patch("analysis.app._eye_glare_ratio", return_value=0.0),
                patch("analysis.app._eye_width_px", return_value=30.0),
            ):
                return _frame_analysis_signal(frame, 0, haar_detector, calibration)["value"]["eyes_closed"]

        legacy_calibration = {
            "coefficients": [[1, 0], [0, 1], [0, 0]],
            "headPoseBaseline": [0, 0, 0],
            "version": 1,
        }
        calibrated = {**legacy_calibration, "earBaseline": 0.3}

        self.assertFalse(eyes_closed(legacy_calibration, 0.16))
        self.assertTrue(eyes_closed(calibrated, 0.11))
        self.assertFalse(eyes_closed(calibrated, 0.16))
        self.assertFalse(eyes_closed(calibrated, 0.19))


class VideoFlagTests(unittest.TestCase):
    def test_sustained_absent_face_creates_one_review_flag(self):
        signals = [
            frame_signal(timestamp, face_count=0)
            for timestamp in range(0, 5500, SAMPLE_INTERVAL_MS)
        ]

        flags = _build_flags(signals)

        no_face_flags = [flag for flag in flags if flag["type"] == "no_face_visible"]
        self.assertEqual(len(no_face_flags), 1)
        self.assertEqual(no_face_flags[0]["startMs"], 0)
        self.assertEqual(no_face_flags[0]["durationMs"], 5600)

    def test_short_or_low_quality_face_absence_is_not_flagged(self):
        short_duration_ms = max(
            0,
            THRESHOLDS.rules["no_face_visible"].duration_ms - SAMPLE_INTERVAL_MS,
        )
        short_absence = [
            frame_signal(timestamp, face_count=0)
            for timestamp in range(0, short_duration_ms, SAMPLE_INTERVAL_MS)
        ]
        poor_quality_absence = [
            frame_signal(timestamp, face_count=0, face_detection_usable=False)
            for timestamp in range(0, 6500, SAMPLE_INTERVAL_MS)
        ]

        self.assertNotIn("no_face_visible", {flag["type"] for flag in _build_flags(short_absence)})
        self.assertNotIn("no_face_visible", {flag["type"] for flag in _build_flags(poor_quality_absence)})

    def test_four_seconds_of_usable_face_absence_is_flagged(self):
        signals = [
            frame_signal(timestamp, face_count=0)
            for timestamp in range(0, 4000, SAMPLE_INTERVAL_MS)
        ]

        flags = _build_flags(signals)

        no_face_flags = [flag for flag in flags if flag["type"] == "no_face_visible"]
        self.assertEqual(len(no_face_flags), 1)
        self.assertEqual(no_face_flags[0]["durationMs"], 4000)

    def test_unknown_detector_only_face_does_not_create_no_face_flag(self):
        signals = [
            frame_signal(
                timestamp,
                face_count=1,
                landmark_face_count=0,
                face_state="unknown",
            )
            for timestamp in range(0, 5500, SAMPLE_INTERVAL_MS)
        ]

        self.assertNotIn("no_face_visible", {flag["type"] for flag in _build_flags(signals)})

    def test_face_frame_geometry_detects_out_of_frame_and_half_visible(self):
        face_inside = [
            SimpleNamespace(x=x, y=y)
            for x, y in ((0.2, 0.1), (0.8, 0.1), (0.8, 0.9), (0.2, 0.9))
        ]
        face_partly_outside = [
            SimpleNamespace(x=x, y=y)
            for x, y in ((-0.05, 0.1), (0.8, 0.1), (0.8, 0.9), (-0.05, 0.9))
        ]
        half_face_outside = [
            SimpleNamespace(x=x, y=y)
            for x, y in ((-0.5, 0.1), (0.5, 0.1), (0.5, 0.9), (-0.5, 0.9))
        ]

        self.assertEqual(_face_frame_visibility(face_inside), (False, False))
        self.assertEqual(_face_frame_visibility(face_partly_outside), (True, False))
        self.assertEqual(_face_frame_visibility(half_face_outside), (True, True))

    def test_face_frame_visibility_ignores_small_landmark_overshoot(self):
        small_overshoot = [
            SimpleNamespace(x=x, y=y)
            for x, y in ((-0.005, 0.1), (0.8, 0.1), (0.8, 0.9), (-0.005, 0.9))
        ]
        non_finite_landmark = small_overshoot + [SimpleNamespace(x=float("nan"), y=0.5)]

        self.assertEqual(_face_frame_visibility(small_overshoot), (False, False))
        self.assertEqual(_face_frame_visibility(non_finite_landmark), (False, False))

    def test_face_frame_visibility_flags_substantial_cropping(self):
        substantially_cropped = [
            SimpleNamespace(x=x, y=y)
            for x, y in ((-0.36, 0.1), (0.64, 0.1), (0.64, 0.9), (-0.36, 0.9))
        ]
        mostly_visible = [
            SimpleNamespace(x=x, y=y)
            for x, y in ((-0.34, 0.1), (0.66, 0.1), (0.66, 0.9), (-0.34, 0.9))
        ]

        self.assertEqual(_face_frame_visibility(substantially_cropped), (True, True))
        self.assertEqual(_face_frame_visibility(mostly_visible), (True, False))

    def test_sustained_face_cropping_creates_review_flags(self):
        signals = [
            frame_signal(
                timestamp,
                face_state="partial_face",
                face_out_of_frame=True,
                half_face_visible=True,
            )
            for timestamp in range(0, 1000, SAMPLE_INTERVAL_MS)
        ]

        flag_types = {flag["type"] for flag in _build_flags(signals)}

        self.assertIn("partial_face_visible", flag_types)
        self.assertNotIn("face_out_of_frame", flag_types)
        self.assertNotIn("half_face_visible", flag_types)

    def test_partial_face_flag_tolerates_one_sample_gap(self):
        brief_partial_face = [
            frame_signal(timestamp, face_state="partial_face")
            for timestamp in range(0, 600, SAMPLE_INTERVAL_MS)
        ]
        partial_face_with_gap = [
            frame_signal(0, face_state="partial_face"),
            frame_signal(SAMPLE_INTERVAL_MS, face_state="partial_face"),
            frame_signal(SAMPLE_INTERVAL_MS * 2, face_state="ok"),
            frame_signal(SAMPLE_INTERVAL_MS * 3, face_state="partial_face"),
            frame_signal(SAMPLE_INTERVAL_MS * 4, face_state="partial_face"),
        ]

        self.assertNotIn("partial_face_visible", {flag["type"] for flag in _build_flags(brief_partial_face)})
        self.assertIn("partial_face_visible", {flag["type"] for flag in _build_flags(partial_face_with_gap)})

    def test_sustained_multiple_faces_creates_review_flag(self):
        signals = [
            frame_signal(timestamp, face_state="multiple_faces")
            for timestamp in range(0, 2000, SAMPLE_INTERVAL_MS)
        ]

        flags = _build_flags(signals)

        self.assertIn("multiple_faces", {flag["type"] for flag in flags})

    def test_short_multiple_face_detection_is_not_flagged(self):
        signals = [
            frame_signal(0, face_state="multiple_faces"),
            frame_signal(SAMPLE_INTERVAL_MS, face_state="multiple_faces"),
        ]

        self.assertNotIn("multiple_faces", {flag["type"] for flag in _build_flags(signals)})

    def test_unknown_face_state_ignores_multiple_raw_face_counts(self):
        signals = [
            frame_signal(
                timestamp,
                face_count=2,
                landmark_face_count=1,
                face_state="unknown",
            )
            for timestamp in range(0, 2500, SAMPLE_INTERVAL_MS)
        ]

        self.assertNotIn("multiple_faces", {flag["type"] for flag in _build_flags(signals)})

    def test_second_person_suspected_is_low_severity(self):
        signals = [
            frame_signal(timestamp, face_state="ok", person_count=2)
            for timestamp in range(0, 2000, SAMPLE_INTERVAL_MS)
        ]
        multiple_face_signals = [
            frame_signal(timestamp, face_state="multiple_faces", person_count=2)
            for timestamp in range(0, 2500, SAMPLE_INTERVAL_MS)
        ]

        flags = [flag for flag in _build_flags(signals) if flag["type"] == "second_person_suspected"]

        self.assertEqual(len(flags), 1)
        self.assertEqual(flags[0]["severity"], "low")
        self.assertNotIn(
            "second_person_suspected",
            {flag["type"] for flag in _build_flags(multiple_face_signals)},
        )

    def test_persistent_object_detection_creates_flag_with_category_evidence(self):
        signals = [
            frame_signal(
                timestamp,
                detected_objects=[{"label": "cell phone", "confidence": 0.87}],
            )
            for timestamp in range(0, 1000, SAMPLE_INTERVAL_MS)
        ]

        flags = _build_flags(signals)
        object_flags = [flag for flag in flags if flag["type"] == "object_detected"]
        self.assertEqual(len(object_flags), 1)
        self.assertEqual(
            object_flags[0]["evidence"]["detectedObjects"],
            [{"label": "cell phone", "confidence": 0.87}],
        )

    def test_short_object_detection_does_not_create_flag(self):
        signals = [
            frame_signal(
                0,
                detected_objects=[{"label": "book", "confidence": 0.91}],
            )
        ]

        self.assertNotIn("object_detected", {flag["type"] for flag in _build_flags(signals)})

    def test_quality_and_framing_are_not_review_flags(self):
        signals = [
            frame_signal(
                timestamp,
                brightness=5,
                sharpness=2,
                face_near_edge=True,
                profile_face_count=1,
                face_detection_usable=False,
            )
            for timestamp in range(0, 4000, SAMPLE_INTERVAL_MS)
        ]

        flag_types = {flag["type"] for flag in _build_flags(signals)}

        self.assertFalse(
            {"low_light", "possible_blur", "camera_may_be_blocked", "face_near_frame_edge", "side_facing_view"}
            & flag_types
        )

    def test_detection_gap_does_not_accumulate_duration(self):
        signals = [
            frame_signal(0, face_count=0),
            frame_signal(500, face_count=0),
            frame_signal(5000, face_count=0),
            frame_signal(5500, face_count=0),
            frame_signal(6000, face_count=0),
        ]

        self.assertNotIn("no_face_visible", {flag["type"] for flag in _build_flags(signals)})

    def test_sustained_head_turn_sets_directional_and_combined_flags(self):
        signals = [
            frame_signal(timestamp, head_yaw=-25, looking_away=True)
            for timestamp in range(0, 4000, SAMPLE_INTERVAL_MS)
        ]

        flag_types = {flag["type"] for flag in _build_flags(signals)}

        self.assertIn("head_turned_left", flag_types)
        self.assertIn("looking_away", flag_types)

    def test_sustained_gaze_and_closed_eyes_are_reported(self):
        signals = [
            frame_signal(timestamp, gaze_zone="down", eyes_closed=True)
            for timestamp in range(0, 3000, SAMPLE_INTERVAL_MS)
        ]

        flag_types = {flag["type"] for flag in _build_flags(signals)}

        self.assertIn("gaze_down", flag_types)
        self.assertIn("eyes_closed", flag_types)


    def test_calibrated_off_screen_gaze_requires_forward_head(self):
        signals = [
            frame_signal(timestamp, gaze_off_screen=True, looking_away=True)
            for timestamp in range(0, 4000, SAMPLE_INTERVAL_MS)
        ]

        flag_types = {flag["type"] for flag in _build_flags(signals)}

        self.assertIn("eyes_off_screen", flag_types)
        self.assertIn("looking_away", flag_types)

    def test_pitch_and_roll_generate_pose_flags(self):
        signals = [
            frame_signal(timestamp, head_pitch=-30, head_roll=24)
            for timestamp in range(0, 3500, SAMPLE_INTERVAL_MS)
        ]

        flag_types = {flag["type"] for flag in _build_flags(signals)}

        self.assertIn("head_looked_up", flag_types)
        self.assertIn("head_tilt", flag_types)

    def test_repeated_large_pose_changes_are_counted(self):
        yaw_values = [0, 20, 0, 20, 0] + [0] * 10
        signals = [
            frame_signal(index * SAMPLE_INTERVAL_MS, head_yaw=yaw)
            for index, yaw in enumerate(yaw_values)
        ]

        self.assertIn("frequent_head_movement", {flag["type"] for flag in _build_flags(signals)})

    def test_nine_point_calibration_maps_eye_features_to_screen_coordinates(self):
        points = [
            CalibrationPoint(
                screenX=x,
                screenY=y,
                gazeFeatures=[(x - 0.1) / 0.8, (y - 0.1) / 0.8],
                headPose=[1.0, 2.0, 3.0],
            )
            for y in (0.1, 0.5, 0.9)
            for x in (0.1, 0.5, 0.9)
        ]

        with patch.dict(os.environ):
            os.environ.pop("CALIBRATION_USE_HEAD_POSE", None)
            calibration = _fit_gaze_calibration(points)

        mapped = _mapped_gaze([0.5, 0.5], [1.0, 2.0, 3.0], calibration)

        self.assertAlmostEqual(mapped[0], 0.5)
        self.assertAlmostEqual(mapped[1], 0.5)
        self.assertEqual(calibration["version"], 1)
        self.assertEqual((len(calibration["coefficients"]), len(calibration["coefficients"][0])), (3, 2))
        self.assertEqual(calibration["headPoseBaseline"], [1.0, 2.0, 3.0])

    def test_version_one_calibration_maps_without_raw_head_pose(self):
        calibration = GazeCalibration(
            coefficients=[[1, 0], [0, 1], [0, 0]],
            headPoseBaseline=[0, 0, 0],
        )

        mapped = _mapped_gaze(
            [0.2, 0.7],
            None,
            calibration.model_dump(by_alias=True),
        )

        self.assertEqual(calibration.version, 1)
        self.assertEqual(mapped, [0.2, 0.7])

    def test_head_pose_calibration_maps_synthetic_linear_example(self):
        yaw_values = [0, 6, -3, 2, -8, 5, -2, 9, -5]
        pitch_values = [4, -2, 8, -6, 1, -9, 3, -4, 5]
        points = []
        for index, (y, x) in enumerate(
            ( (y, x) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9) )
        ):
            points.append(
                CalibrationPoint(
                    screenX=x,
                    screenY=y,
                    gazeFeatures=[(x - 0.1) / 0.8, (y - 0.1) / 0.8],
                    headPose=[yaw_values[index], pitch_values[index], 0.0],
                )
            )

        with patch.dict(os.environ, {"CALIBRATION_USE_HEAD_POSE": "1"}):
            calibration = _fit_gaze_calibration(points)

        mapped = _mapped_gaze(
            points[4].gaze_features,
            points[4].head_pose,
            calibration,
        )

        self.assertEqual(calibration["version"], 2)
        self.assertEqual((len(calibration["coefficients"]), len(calibration["coefficients"][0])), (5, 2))
        self.assertAlmostEqual(mapped[0], points[4].screen_x, delta=0.1)
        self.assertAlmostEqual(mapped[1], points[4].screen_y, delta=0.1)

    def test_gaze_zone_uses_centered_eye_features(self):
        self.assertEqual(_gaze_zone(0.5, 0.5), "center")
        self.assertEqual(_gaze_zone(0.9, 0.5), "left")
        self.assertEqual(_gaze_zone(0.1, 0.5), "right")
        self.assertEqual(_gaze_zone(0.5, 0.9), "down")

    def test_screen_zone_keeps_on_screen_corners_centered(self):
        for x, y in ((0.0, 0.0), (0.1, 0.1), (0.9, 0.9), (1.0, 1.0)):
            with self.subTest(x=x, y=y):
                self.assertEqual(_screen_zone(x, y), "center")

    def test_screen_zone_reports_four_off_screen_directions(self):
        self.assertEqual(_screen_zone(-0.2, 0.5), "left")
        self.assertEqual(_screen_zone(1.2, 0.5), "right")
        self.assertEqual(_screen_zone(0.5, -0.2), "up")
        self.assertEqual(_screen_zone(0.5, 1.2), "down")

    def test_gaze_flag_evidence_marks_calibration_state(self):
        signals = [
            frame_signal(timestamp, gaze_zone="left", gaze_calibrated=True)
            for timestamp in range(0, 2200, SAMPLE_INTERVAL_MS)
        ]

        flags = _build_flags(signals)
        gaze_flag = next(flag for flag in flags if flag["type"] == "gaze_left")

        self.assertTrue(gaze_flag["evidence"]["gazeCalibrated"])

    def test_blink_rate_and_perclos_are_reported_after_enough_samples(self):
        closed_times = {1000, 1200, 3000, 3200}
        signals = [
            frame_signal(timestamp, eyes_closed=timestamp in closed_times)
            for timestamp in range(0, 12_000, SAMPLE_INTERVAL_MS)
        ]
        tracker = PersistentFlagTracker()
        for signal in signals:
            tracker.observe(signal)

        value = signals[-1]["value"]

        self.assertAlmostEqual(value["blink_rate_per_minute"], 10.2, places=1)
        self.assertAlmostEqual(value["perclos_60s"], 4 / 60, places=3)

    def test_calibration_rejects_an_incomplete_grid(self):
        points = [
            CalibrationPoint(
                screenX=0.5,
                screenY=0.5,
                gazeFeatures=[0.5, 0.5],
                headPose=[0.0, 0.0, 0.0],
            )
            for _ in range(9)
        ]

        with self.assertRaisesRegex(ValueError, "3-by-3 screen grid"):
            _fit_gaze_calibration(points)


class TrackerGapTests(unittest.TestCase):
    def test_single_dropout_does_not_reset_run(self):
        tracker = PersistentFlagTracker()
        flags = []
        for index in range(14):
            zone = "center" if index == 5 else "left"
            _, flags = tracker.observe(
                frame_signal(
                    index * SAMPLE_INTERVAL_MS,
                    face_state="ok",
                    gaze_zone=zone,
                    person_count=1,
                )
            )

        self.assertTrue(any(flag["type"] == "gaze_left" for flag in flags))


class LiveSessionTests(unittest.TestCase):
    def test_finalize_live_session_clears_tracker_and_calibration(self):
        session_id = "test-live-finalization"
        LIVE_TRACKERS[session_id] = object()
        LIVE_CALIBRATIONS[session_id] = {"coefficients": []}

        result = asyncio.run(finalize_live_session(session_id))

        self.assertEqual(result, {"liveSessionFinalized": True})
        self.assertNotIn(session_id, LIVE_TRACKERS)
        self.assertNotIn(session_id, LIVE_CALIBRATIONS)

    def test_concurrent_frames_for_one_session_are_processed_in_order(self):
        session_id = "test-concurrent-frame-order"
        timestamps = [index * SAMPLE_INTERVAL_MS for index in range(6)]
        observed_timestamps = []
        observed_lock = threading.Lock()

        class FakeRequest:
            def __init__(self, timestamp_ms):
                self.timestamp_ms = timestamp_ms

            async def body(self):
                return str(self.timestamp_ms).encode("ascii")

        def fake_analyze_frame(_frame, timestamp_ms, _detectors, _calibration):
            sample_index = timestamp_ms // SAMPLE_INTERVAL_MS
            time.sleep((len(timestamps) - sample_index - 1) * 0.01)
            with observed_lock:
                observed_timestamps.append(timestamp_ms)
            return frame_signal(timestamp_ms)

        async def send_concurrently():
            return await asyncio.gather(
                *(
                    analyze_frame(
                        session_id,
                        FakeRequest(timestamp_ms),
                        timestamp_ms=timestamp_ms,
                    )
                    for timestamp_ms in timestamps
                ),
                return_exceptions=True,
            )

        with (
            patch("analysis.app._decode_frame", side_effect=lambda body: int(body)),
            patch("analysis.app._frame_analysis_signal", side_effect=fake_analyze_frame),
        ):
            responses = asyncio.run(send_concurrently())

        try:
            self.assertTrue(all(isinstance(response, dict) for response in responses), responses)
            self.assertEqual(observed_timestamps, timestamps)
        finally:
            asyncio.run(finalize_live_session(session_id))


if __name__ == "__main__":
    unittest.main()

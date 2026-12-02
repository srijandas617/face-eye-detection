import asyncio
import logging
import os
from collections import Counter, deque
from math import hypot, isfinite
from pathlib import Path
from threading import Lock

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .threshold_config import load_thresholds


THRESHOLDS = load_thresholds()
FACE_THRESHOLDS = THRESHOLDS.face
FRAME_QUALITY_THRESHOLDS = THRESHOLDS.frame_quality
GAZE_THRESHOLDS = THRESHOLDS.gaze
EYE_QUALITY_THRESHOLDS = THRESHOLDS.eye_quality
CALIBRATION_THRESHOLDS = THRESHOLDS.calibration
OBJECT_THRESHOLDS = THRESHOLDS.objects
RUNTIME_THRESHOLDS = THRESHOLDS.runtime
TEMPORAL_THRESHOLDS = THRESHOLDS.temporal
UPLOAD_DIR = Path(
    os.environ.get(
        "VIDEO_UPLOAD_DIR",
        Path(__file__).resolve().parents[2] / "storage" / "uploads",
    )
).resolve()
FACE_LANDMARKER_MODEL = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
OBJECT_DETECTOR_MODEL = Path(__file__).resolve().parent / "models" / "efficientdet_lite0.tflite"
YUNET_MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet.onnx"
YUNET_SCORE = FACE_THRESHOLDS.yunet_score_threshold
MIN_FACE_AREA_RATIO = FACE_THRESHOLDS.min_face_area_ratio
PARTIAL_FACE_MIN_SCORE = FACE_THRESHOLDS.partial_face_min_score
FACE_STATE_SOURCE = os.environ.get("FACE_STATE_SOURCE", "legacy").strip().lower()
if FACE_STATE_SOURCE not in {"legacy", "yunet"}:
    raise ValueError("FACE_STATE_SOURCE must be 'legacy' or 'yunet'.")
GAZE_DIAGNOSTICS = os.environ.get("GAZE_DIAGNOSTICS", "0") == "1"
SAMPLE_INTERVAL_MS = RUNTIME_THRESHOLDS.sample_interval_ms
SAMPLE_INTERVAL_SECONDS = SAMPLE_INTERVAL_MS / 1000
MAX_SAMPLES = RUNTIME_THRESHOLDS.maximum_samples
UI_SIGNAL_INTERVAL_MS = RUNTIME_THRESHOLDS.ui_signal_interval_ms
HEAD_TURN_DEGREES = GAZE_THRESHOLDS.head_turn_degrees
HEAD_PITCH_DEGREES = GAZE_THRESHOLDS.head_pitch_degrees
HEAD_TILT_DEGREES = GAZE_THRESHOLDS.head_tilt_degrees
HEAD_YAW_SIGN = 1
HEAD_PITCH_SIGN = 1
GAZE_ZONE_MARGIN = GAZE_THRESHOLDS.iris_zone_margin
DIRECTIONS = ("left", "right", "up", "down")
SCREEN_MARGIN = GAZE_THRESHOLDS.screen_margin
EYE_LOOK_KEYS = (
    "eyeLookUpLeft", "eyeLookUpRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
)
BLEND_THRESHOLD = GAZE_THRESHOLDS.blendshape_score_threshold
GLARE_RATIO = EYE_QUALITY_THRESHOLDS.glare_ratio_threshold
MIN_EYE_WIDTH_PX = EYE_QUALITY_THRESHOLDS.minimum_eye_width_px
EAR_CLOSED_BASELINE_RATIO = EYE_QUALITY_THRESHOLDS.ear_baseline_closed_ratio
EAR_CLOSED_FALLBACK_THRESHOLD = EYE_QUALITY_THRESHOLDS.ear_fallback_closed_threshold
FRAME_EDGE_TOLERANCE = FRAME_QUALITY_THRESHOLDS.frame_edge_tolerance
HALF_FACE_VISIBLE_FRACTION = FRAME_QUALITY_THRESHOLDS.half_face_visible_max_fraction
RIDGE_LAMBDA = CALIBRATION_THRESHOLDS.ridge_lambda
HEAD_ANGLE_SCALE = CALIBRATION_THRESHOLDS.head_angle_scale_degrees


def _rule_timing(rule_type):
    return THRESHOLDS.rules[rule_type].model_dump()

PERSISTENT_RULES = (
    {
        "type": "no_face_visible",
        "label": "No face detected",
        "severity": "medium",
        **_rule_timing("no_face_visible"),
        "predicate": lambda value: value["face_state"] == "no_face",
        "note": "Neither the landmark model nor the face detector found a face in usable frames. A review cue, not proof of intent.",
    },
    {
        "type": "partial_face_visible",
        "label": "Face partly visible",
        "severity": "medium",
        **_rule_timing("partial_face_visible"),
        "predicate": lambda value: value["face_state"] == "partial_face",
        "note": "The face is cut off by the frame edge or only partly usable. Occlusion by hands or objects is not separately detected.",
    },
    {
        "type": "multiple_faces",
        "label": "Multiple faces visible",
        "severity": "medium",
        **_rule_timing("multiple_faces"),
        "predicate": lambda value: value["face_state"] == "multiple_faces",
        "note": "More than one face was detected by the landmark model or the face detector. Posters, screens and reflections can cause this.",
    },
    {
        "type": "second_person_suspected",
        "label": "Second person suspected",
        "severity": "low",
        **_rule_timing("second_person_suspected"),
        "predicate": lambda value: (
            value["person_count"] >= FACE_THRESHOLDS.minimum_person_count_for_second_person
            and value["face_state"] != "multiple_faces"
        ),
        "note": "The object detector saw more than one person without the face-state result being multiple faces. This is a low-confidence cue.",
    },
    {
        "type": "object_detected",
        "label": "Potentially relevant object detected",
        "severity": "low",
        **_rule_timing("object_detected"),
        "predicate": lambda value: bool(value["detected_objects"]),
        "note": "MediaPipe's pretrained object detector recognized these categories in sampled frames. Object presence alone does not establish misuse.",
    },
    {
        "type": "head_turned_left",
        "label": "Head turned left",
        "severity": "low",
        **_rule_timing("head_turned_left"),
        "predicate": lambda value: value["head_yaw"] is not None and value["head_yaw"] < -HEAD_TURN_DEGREES,
        "note": "Face-landmark head-pose estimate stayed turned left relative to the calibration or camera-facing baseline.",
    },
    {
        "type": "head_turned_right",
        "label": "Head turned right",
        "severity": "low",
        **_rule_timing("head_turned_right"),
        "predicate": lambda value: value["head_yaw"] is not None and value["head_yaw"] > HEAD_TURN_DEGREES,
        "note": "Face-landmark head-pose estimate stayed turned right relative to the calibration or camera-facing baseline.",
    },
    {
        "type": "head_looked_up",
        "label": "Head tilted upward",
        "severity": "low",
        **_rule_timing("head_looked_up"),
        "predicate": lambda value: value["head_pitch"] is not None and value["head_pitch"] < -HEAD_PITCH_DEGREES,
        "note": "Estimated head pitch stayed above the neutral viewing direction.",
    },
    {
        "type": "head_looked_down",
        "label": "Head tilted downward",
        "severity": "low",
        **_rule_timing("head_looked_down"),
        "predicate": lambda value: value["head_pitch"] is not None and value["head_pitch"] > HEAD_PITCH_DEGREES,
        "note": "Estimated head pitch stayed below the neutral viewing direction.",
    },
    {
        "type": "head_tilt",
        "label": "Head tilt detected",
        "severity": "low",
        **_rule_timing("head_tilt"),
        "predicate": lambda value: value["head_roll"] is not None and abs(value["head_roll"]) > HEAD_TILT_DEGREES,
        "note": "Estimated head roll stayed outside the neutral range.",
    },
    {
        "type": "gaze_left",
        "label": "Gaze directed left",
        "severity": "low",
        **_rule_timing("gaze_left"),
        "predicate": lambda value: value["gaze_zone"] == "left",
        "note": "Sustained leftward eye direction (subject's left). Sources agreed or a single source was available; see gaze_agreement.",
    },
    {
        "type": "gaze_right",
        "label": "Gaze directed right",
        "severity": "low",
        **_rule_timing("gaze_right"),
        "predicate": lambda value: value["gaze_zone"] == "right",
        "note": "Sustained rightward eye direction (subject's right). Sources agreed or a single source was available; see gaze_agreement.",
    },
    {
        "type": "gaze_up",
        "label": "Gaze directed up",
        "severity": "low",
        **_rule_timing("gaze_up"),
        "predicate": lambda value: value["gaze_zone"] == "up",
        "note": "Sustained upward eye direction. Sources agreed or a single source was available; see gaze_agreement.",
    },
    {
        "type": "gaze_down",
        "label": "Gaze directed down",
        "severity": "low",
        **_rule_timing("gaze_down"),
        "predicate": lambda value: value["gaze_zone"] == "down",
        "note": "Sustained downward eye direction. Sources agreed or a single source was available; see gaze_agreement.",
    },
    {
        "type": "eyes_off_screen",
        "label": "Eyes directed outside the calibrated screen",
        "severity": "medium",
        **_rule_timing("eyes_off_screen"),
        "predicate": lambda value: value["gaze_off_screen"],
        "note": "Calibrated gaze left the screen bounds and a second source agreed, with the head facing forward.",
    },
    {
        "type": "looking_away",
        "label": "Looking away from the screen",
        "severity": "medium",
        **_rule_timing("looking_away"),
        "predicate": lambda value: value["looking_away"],
        "note": "Sustained head turn or calibrated off-screen gaze detected. This is a review cue, not evidence of intent.",
    },
    {
        "type": "eyes_closed",
        "label": "Eyes closed",
        "severity": "low",
        **_rule_timing("eyes_closed"),
        "predicate": lambda value: value["eyes_closed"],
        "note": "Eye-aspect-ratio estimate remained below the closed-eye threshold.",
    },
    {
        "type": "frequent_head_movement",
        "label": "Frequent head movement",
        "severity": "low",
        **_rule_timing("frequent_head_movement"),
        "predicate": lambda value: (
            value["head_movement_count"]
            >= TEMPORAL_THRESHOLDS.frequent_head_movement_minimum_changes
        ),
        "note": "Several large yaw or pitch changes were observed in a rolling five-second window.",
    },
)


class PersistentFlagTracker:
    def __init__(self):
        self.active_runs = {}
        self.flags = {}
        self.last_flag_ms = {}
        self.last_timestamp_ms = None
        self.last_ui_signal_ms = -UI_SIGNAL_INTERVAL_MS
        self.previous_pose = None
        self.previous_eye_closed = False
        self.head_changes = deque()
        self.blink_timestamps = deque()
        self.eye_states = deque()

    def observe(self, signal):
        timestamp = signal["timestampMs"]
        if self.last_timestamp_ms is not None and timestamp <= self.last_timestamp_ms:
            raise ValueError("Frame timestamps must increase.")
        if self.last_timestamp_ms is not None and timestamp - self.last_timestamp_ms > max(
            SAMPLE_INTERVAL_MS * TEMPORAL_THRESHOLDS.session_gap_sample_multiplier,
            TEMPORAL_THRESHOLDS.maximum_session_gap_ms,
        ):
            self.active_runs.clear()
            self.previous_pose = None
            self.head_changes.clear()

        self._add_temporal_metrics(signal)
        for rule in PERSISTENT_RULES:
            if not rule["predicate"](signal["value"]):
                run = self.active_runs.get(rule["type"])
                if run is None or timestamp - run["lastMs"] > rule.get("gap_ms", 0):
                    self.active_runs.pop(rule["type"], None)
                continue

            run = self.active_runs.get(rule["type"])
            if run is None:
                run = {
                    "startMs": timestamp,
                    "lastMs": timestamp,
                    "sampleCount": 0,
                }
                self.active_runs[rule["type"]] = run
            if rule["type"] == "object_detected":
                for detected_object in signal["value"].get("detected_objects", []):
                    label = detected_object.get("label")
                    if label:
                        objects = run.setdefault("detectedObjects", {})
                        confidence = float(detected_object.get("confidence", 0.0))
                        objects[label] = max(objects.get(label, 0.0), confidence)
            run["lastMs"] = timestamp
            run["sampleCount"] += 1
            duration_ms = timestamp + SAMPLE_INTERVAL_MS - run["startMs"]
            if duration_ms >= rule["duration_ms"]:
                key = (rule["type"], run["startMs"])
                cooldown_ms = rule.get("cooldown_ms", 0)
                if key in self.flags or timestamp - self.last_flag_ms.get(rule["type"], -cooldown_ms) >= cooldown_ms:
                    evidence = {
                        "sampleCount": run["sampleCount"],
                        "note": rule["note"],
                    }
                    if rule["type"].startswith("gaze_"):
                        evidence["gazeCalibrated"] = bool(
                            signal["value"].get("gaze_calibrated", False)
                        )
                    if run.get("detectedObjects"):
                        evidence["detectedObjects"] = [
                            {"label": label, "confidence": round(confidence, 2)}
                            for label, confidence in sorted(run["detectedObjects"].items())
                        ]
                    self.flags[key] = {
                        "type": rule["type"],
                        "label": rule["label"],
                        "severity": rule["severity"],
                        "startMs": run["startMs"],
                        "endMs": timestamp + SAMPLE_INTERVAL_MS,
                        "durationMs": duration_ms,
                        "evidence": evidence,
                    }
                    self.last_flag_ms[rule["type"]] = timestamp

        self.last_timestamp_ms = timestamp
        ui_signal = None
        if timestamp - self.last_ui_signal_ms >= UI_SIGNAL_INTERVAL_MS:
            ui_signal = signal
            self.last_ui_signal_ms = timestamp
        return ui_signal, self.current_flags()

    def current_flags(self):
        return sorted(self.flags.values(), key=lambda flag: (flag["startMs"], flag["type"]))

    def _add_temporal_metrics(self, signal):
        timestamp = signal["timestampMs"]
        value = signal["value"]
        pose = (value.get("head_yaw"), value.get("head_pitch"))
        if all(angle is not None for angle in pose):
            if self.previous_pose is not None:
                change = max(abs(pose[0] - self.previous_pose[0]), abs(pose[1] - self.previous_pose[1]))
                if change >= TEMPORAL_THRESHOLDS.head_movement_delta_degrees:
                    self.head_changes.append(timestamp)
            self.previous_pose = pose

        while (
            self.head_changes
            and timestamp - self.head_changes[0] > TEMPORAL_THRESHOLDS.head_movement_window_ms
        ):
            self.head_changes.popleft()
        value["head_movement_count"] = len(self.head_changes)

        eyes_closed = bool(value.get("eyes_closed"))
        if self.previous_eye_closed and not eyes_closed:
            self.blink_timestamps.append(timestamp)
        self.previous_eye_closed = eyes_closed
        self.eye_states.append((timestamp, eyes_closed))
        while (
            self.blink_timestamps
            and timestamp - self.blink_timestamps[0] > TEMPORAL_THRESHOLDS.blink_window_ms
        ):
            self.blink_timestamps.popleft()
        while (
            self.eye_states
            and timestamp - self.eye_states[0][0] > TEMPORAL_THRESHOLDS.eye_state_window_ms
        ):
            self.eye_states.popleft()
        if timestamp >= TEMPORAL_THRESHOLDS.eye_metrics_start_after_ms:
            elapsed_seconds = min(
                TEMPORAL_THRESHOLDS.blink_window_ms / 1000,
                timestamp / 1000,
            )
            value["blink_rate_per_minute"] = round(len(self.blink_timestamps) * 60 / elapsed_seconds, 1)
            value["perclos_60s"] = round(
                sum(closed for _, closed in self.eye_states) / len(self.eye_states), 3
            )
        else:
            value["blink_rate_per_minute"] = None
            value["perclos_60s"] = None


LIVE_TRACKERS = {}
LIVE_CALIBRATIONS = {}
LIVE_STATE_LOCK = Lock()
LIVE_SESSION_LOCKS = {}
LIVE_SESSION_LOCKS_LOCK = Lock()
app = FastAPI(title="Interview Integrity Analysis Worker", version="0.2.0")
LOGGER = logging.getLogger(__name__)


def _get_or_create_live_tracker(session_id):
    with LIVE_STATE_LOCK:
        tracker = LIVE_TRACKERS.get(session_id)
        if tracker is None:
            tracker = PersistentFlagTracker()
            LIVE_TRACKERS[session_id] = tracker
        return tracker


def _clear_live_session_state(session_id):
    with LIVE_STATE_LOCK:
        LIVE_TRACKERS.pop(session_id, None)
        LIVE_CALIBRATIONS.pop(session_id, None)


def _get_live_session_lock(session_id):
    with LIVE_SESSION_LOCKS_LOCK:
        entry = LIVE_SESSION_LOCKS.get(session_id)
        if entry is None:
            entry = {"lock": asyncio.Lock(), "references": 0}
            LIVE_SESSION_LOCKS[session_id] = entry
        entry["references"] += 1
        return entry


def _release_live_session_lock(session_id, entry):
    with LIVE_SESSION_LOCKS_LOCK:
        entry["references"] -= 1
        if entry["references"] == 0 and LIVE_SESSION_LOCKS.get(session_id) is entry:
            LIVE_SESSION_LOCKS.pop(session_id)


def _gaze_diagnostic_record(signal, calibration):
    value = signal["value"]
    ear_baseline = (calibration or {}).get("earBaseline")
    closed_threshold = (
        EAR_CLOSED_BASELINE_RATIO * ear_baseline
        if ear_baseline
        else EAR_CLOSED_FALLBACK_THRESHOLD
    )
    head_yaw = value.get("head_yaw")
    head_pitch = value.get("head_pitch")
    head_forward = (
        head_yaw is not None
        and head_pitch is not None
        and abs(head_yaw) <= HEAD_TURN_DEGREES
        and abs(head_pitch) <= HEAD_PITCH_DEGREES
    )
    glare = value.get("eye_glare_ratio")
    eye_width = value.get("eye_width_px")
    blockers = []
    if value.get("eyes_closed"):
        blockers.append("eyes_closed")
    if glare is not None and glare >= GLARE_RATIO:
        blockers.append("glare")
    if eye_width is not None and eye_width < MIN_EYE_WIDTH_PX:
        blockers.append("eye_too_small")
    if calibration and not head_forward:
        blockers.append("head_not_forward")
    if value.get("gaze_agreement") == "conflict":
        blockers.append("fusion_conflict")
    if not value.get("gaze_quality_ok"):
        blockers.append("gaze_quality")
    if value.get("gaze_zone") in {"unknown", "uncertain"}:
        blockers.append("gaze_zone_unavailable")
    return {
        "timestampMs": signal["timestampMs"],
        "eyeAspectRatio": value.get("eye_aspect_ratio"),
        "earBaseline": ear_baseline,
        "closedThreshold": round(closed_threshold, 4),
        "eyesClosed": value.get("eyes_closed"),
        "gazeQualityOk": value.get("gaze_quality_ok"),
        "eyeGlareRatio": glare,
        "eyeWidthPx": eye_width,
        "headForward": head_forward if calibration else None,
        "gazeCoordinates": {
            "horizontal": value.get("gaze_horizontal"),
            "vertical": value.get("gaze_vertical"),
        },
        "gazeSources": value.get("gaze_sources"),
        "gazeAgreement": value.get("gaze_agreement"),
        "gazeZone": value.get("gaze_zone"),
        "screenGazeZone": value.get("screen_gaze_zone"),
        "offScreenZone": value.get("off_screen_zone"),
        "blockers": blockers,
    }


def _discard_idle_live_session_lock(session_id):
    with LIVE_SESSION_LOCKS_LOCK:
        entry = LIVE_SESSION_LOCKS.get(session_id)
        if entry is not None and entry["references"] == 0 and not entry["lock"].locked():
            LIVE_SESSION_LOCKS.pop(session_id)


class CalibrationPoint(BaseModel):
    screen_x: float = Field(alias="screenX")
    screen_y: float = Field(alias="screenY")
    gaze_features: list[float] = Field(alias="gazeFeatures")
    head_pose: list[float] = Field(alias="headPose")
    eye_aspect_ratio: float | None = Field(default=None, alias="eyeAspectRatio")


class GazeCalibration(BaseModel):
    coefficients: list[list[float]]
    head_pose_baseline: list[float] = Field(alias="headPoseBaseline")
    version: int = 1
    ear_baseline: float | None = Field(default=None, alias="earBaseline")


class CalibrationRequest(BaseModel):
    points: list[CalibrationPoint]


class AnalysisRequest(BaseModel):
    filename: str
    calibration: GazeCalibration | None = None


class YuNetDetector:
    def __init__(self):
        if not YUNET_MODEL.is_file():
            raise RuntimeError(f"YuNet model is missing: {YUNET_MODEL}")
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("OpenCV FaceDetectorYN is unavailable; install OpenCV 4.5.4 or newer.")
        self.lock = Lock()
        self.detector = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL),
            "",
            (320, 320),
            YUNET_SCORE,
            FACE_THRESHOLDS.yunet_nms_threshold,
            FACE_THRESHOLDS.yunet_top_k,
        )

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, FACE_THRESHOLDS.detector_resize_max_width_px / width)
        small = cv2.resize(frame, (round(width * scale), round(height * scale))) if scale < 1 else frame
        with self.lock:
            self.detector.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self.detector.detect(small)
        if faces is None:
            return []
        results = []
        for face in faces:
            x, y, box_width, box_height = (face[:4] / scale).tolist()
            if (box_width * box_height) / (width * height) < MIN_FACE_AREA_RATIO:
                continue
            results.append({
                "box": (int(x), int(y), int(box_width), int(box_height)),
                "score": float(face[-1]),
            })
        return results


class FaceDetectors:
    def __init__(self):
        data_dir = Path(cv2.data.haarcascades)
        self.frontal = cv2.CascadeClassifier(str(data_dir / "haarcascade_frontalface_default.xml"))
        self.profile = cv2.CascadeClassifier(str(data_dir / "haarcascade_profileface.xml"))
        self.lock = Lock()
        if self.frontal.empty() or self.profile.empty():
            raise RuntimeError("The OpenCV face-detection cascades could not be loaded.")

    def detect(self, grayscale):
        height, width = grayscale.shape
        scale = min(1.0, FACE_THRESHOLDS.detector_resize_max_width_px / width)
        detection_frame = cv2.resize(grayscale, (round(width * scale), round(height * scale))) if scale < 1 else grayscale
        with self.lock:
            frontal = self._boxes(self.frontal.detectMultiScale(
                detection_frame,
                scaleFactor=FACE_THRESHOLDS.haar_scale_factor,
                minNeighbors=FACE_THRESHOLDS.haar_min_neighbors,
                minSize=(FACE_THRESHOLDS.haar_min_size_px, FACE_THRESHOLDS.haar_min_size_px),
            ), scale)
            profile_boxes = self._boxes(self.profile.detectMultiScale(
                detection_frame,
                scaleFactor=FACE_THRESHOLDS.haar_scale_factor,
                minNeighbors=FACE_THRESHOLDS.haar_min_neighbors,
                minSize=(FACE_THRESHOLDS.haar_min_size_px, FACE_THRESHOLDS.haar_min_size_px),
            ), scale)
            flipped = cv2.flip(detection_frame, 1)
            mirrored = self._boxes(self.profile.detectMultiScale(
                flipped,
                scaleFactor=FACE_THRESHOLDS.haar_scale_factor,
                minNeighbors=FACE_THRESHOLDS.haar_min_neighbors,
                minSize=(FACE_THRESHOLDS.haar_min_size_px, FACE_THRESHOLDS.haar_min_size_px),
            ), scale, mirrored_width=width)
        profile_boxes = _deduplicate_boxes(profile_boxes + mirrored)
        profile_only = [
            box for box in profile_boxes
            if not any(
                _intersection_over_union(box, front)
                >= FACE_THRESHOLDS.haar_iou_dedup_threshold
                for front in frontal
            )
        ]
        faces = _deduplicate_boxes(frontal + profile_boxes)
        return faces, profile_only

    @staticmethod
    def _boxes(detections, scale, mirrored_width=None):
        boxes = []
        for x, y, width, height in detections:
            x = round(x / scale)
            y = round(y / scale)
            width = round(width / scale)
            height = round(height / scale)
            if mirrored_width is not None:
                x = mirrored_width - x - width
            boxes.append((x, y, width, height))
        return boxes


class FaceLandmarkDetector:
    def __init__(self):
        if not FACE_LANDMARKER_MODEL.is_file():
            raise RuntimeError(f"MediaPipe face model is missing: {FACE_LANDMARKER_MODEL}")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_LANDMARKER_MODEL)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=FACE_THRESHOLDS.landmark_max_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=FACE_THRESHOLDS.landmarker_detection_confidence,
            min_face_presence_confidence=FACE_THRESHOLDS.landmarker_presence_confidence,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.lock = Lock()

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self.lock:
            return self.landmarker.detect(image)


class MediaPipeObjectDetector:
    def __init__(self):
        if not OBJECT_DETECTOR_MODEL.is_file():
            raise RuntimeError(f"MediaPipe object detector model is missing: {OBJECT_DETECTOR_MODEL}")
        options = mp.tasks.vision.ObjectDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(OBJECT_DETECTOR_MODEL)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            max_results=OBJECT_THRESHOLDS.maximum_results,
            score_threshold=OBJECT_THRESHOLDS.score_threshold,
        )
        self.detector = mp.tasks.vision.ObjectDetector.create_from_options(options)
        self.lock = Lock()

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self.lock:
            result = self.detector.detect(image)
        scores, person_count = {}, 0
        for detection in result.detections:
            if not detection.categories:
                continue
            category = detection.categories[0]
            label = (category.category_name or category.display_name or "").strip().lower()
            if not label or category.score is None:
                continue
            if label == "person":
                person_count += 1
            else:
                scores[label] = max(scores.get(label, 0.0), float(category.score))
        objects = [
            {"label": label, "confidence": round(score, 3)}
            for label, score in sorted(scores.items())
        ]
        return objects, person_count


LIVE_DETECTORS = FaceDetectors()
FACE_DETECTOR = YuNetDetector()
LANDMARK_DETECTOR = FaceLandmarkDetector()
OBJECT_DETECTOR = MediaPipeObjectDetector()


@app.get("/health")
def health():
    return {"status": "ready", "module": "video-quality-face-pose-and-gaze"}


@app.post("/gaze-sample")
async def gaze_sample(request: Request):
    frame = _decode_frame(await request.body())
    landmarks = LANDMARK_DETECTOR.detect(frame)
    if not landmarks.face_landmarks:
        return {"gazeFeatures": None, "headPose": None, "eyeAspectRatio": None}
    transformation_matrix = (
        landmarks.facial_transformation_matrixes[0]
        if landmarks.facial_transformation_matrixes
        else None
    )
    features = _face_landmark_features(
        landmarks.face_landmarks[0],
        frame.shape[1],
        frame.shape[0],
        transformation_matrix,
    )
    return {
        "gazeFeatures": features["gaze_features"],
        "headPose": features["head_pose"],
        "eyeAspectRatio": features["eye_aspect_ratio"],
    }


@app.post("/calibrate/{session_id}")
def calibrate(session_id: str, request: CalibrationRequest):
    try:
        calibration = _fit_gaze_calibration(request.points)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    with LIVE_STATE_LOCK:
        LIVE_CALIBRATIONS[session_id] = calibration
        LIVE_TRACKERS.pop(session_id, None)
    return {"calibrationReady": True, "calibration": calibration}


@app.post("/finalize-live/{session_id}")
async def finalize_live_session(session_id: str):
    session_lock = _get_live_session_lock(session_id)
    try:
        async with session_lock["lock"]:
            _clear_live_session_state(session_id)
            return {"liveSessionFinalized": True}
    finally:
        _release_live_session_lock(session_id, session_lock)


@app.post("/analyze-frame/{session_id}")
async def analyze_frame(session_id: str, request: Request, timestamp_ms: int = Query(alias="timestampMs")):
    if not session_id:
        raise HTTPException(status_code=400, detail="A live session ID is required.")
    if timestamp_ms < 0:
        raise HTTPException(status_code=400, detail="Frame timestamp must be non-negative.")
    session_lock = _get_live_session_lock(session_id)
    try:
        async with session_lock["lock"]:
            frame = _decode_frame(await request.body())
            tracker = _get_or_create_live_tracker(session_id)
            with LIVE_STATE_LOCK:
                calibration = LIVE_CALIBRATIONS.get(session_id)
            try:
                signal = await run_in_threadpool(
                    _frame_analysis_signal,
                    frame,
                    timestamp_ms,
                    LIVE_DETECTORS,
                    calibration,
                )
                if GAZE_DIAGNOSTICS:
                    LOGGER.info(
                        "GAZE_DIAGNOSTICS %s",
                        _gaze_diagnostic_record(signal, calibration),
                    )
                ui_signal, flags = tracker.observe(signal)
            except ValueError as error:
                raise HTTPException(status_code=409, detail=str(error)) from error
            return {"signal": ui_signal, "flags": flags}
    finally:
        _release_live_session_lock(session_id, session_lock)


@app.post("/analyze")
def analyze(request: AnalysisRequest):
    if Path(request.filename).name != request.filename:
        raise HTTPException(status_code=400, detail="Invalid video filename.")

    session_id = Path(request.filename).stem
    video_path = (UPLOAD_DIR / request.filename).resolve()
    if video_path.parent != UPLOAD_DIR or not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        _clear_live_session_state(session_id)
        _discard_idle_live_session_lock(session_id)
        raise HTTPException(status_code=422, detail="The video could not be opened or decoded.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        effective_fps = fps if fps > 0 else RUNTIME_THRESHOLDS.fallback_video_fps
        duration_ms = round(frame_count / effective_fps * 1000) if frame_count > 0 else 0
        frame_interval = max(1, round(effective_fps * SAMPLE_INTERVAL_SECONDS))
        detectors = FaceDetectors()
        signals = []
        analysis_signals = []
        frame_index = 0

        while len(analysis_signals) < MAX_SAMPLES:
            success, frame = capture.read()
            if not success:
                break
            if frame_index % frame_interval == 0:
                timestamp_ms = round(frame_index / effective_fps * 1000)
                signal = _frame_analysis_signal(
                    frame,
                    timestamp_ms,
                    detectors,
                    request.calibration.model_dump(by_alias=True) if request.calibration else None,
                )
                analysis_signals.append(signal)
                if not signals or timestamp_ms - signals[-1]["timestampMs"] >= UI_SIGNAL_INTERVAL_MS:
                    signals.append(signal)
            frame_index += 1

        if not signals:
            raise HTTPException(status_code=422, detail="No readable video frames were found.")
        if duration_ms == 0:
            duration_ms = round(frame_index / effective_fps * 1000)

        sample_limit_reached = len(analysis_signals) >= MAX_SAMPLES
        analysis_complete = not sample_limit_reached or (frame_count > 0 and frame_index >= frame_count)
        return {
            "durationMs": duration_ms,
            "sampleIntervalMs": SAMPLE_INTERVAL_MS,
            "analysisComplete": analysis_complete,
            "analyzedUntilMs": analysis_signals[-1]["timestampMs"],
            "signals": signals,
            "flags": _build_flags(analysis_signals),
        }
    finally:
        capture.release()
        _clear_live_session_state(session_id)
        _discard_idle_live_session_lock(session_id)


def _decode_frame(image_bytes):
    if not image_bytes or len(image_bytes) > 1024 * 1024:
        raise HTTPException(status_code=413, detail="Frame image must be between 1 byte and 1 MB.")
    frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="The frame image could not be decoded.")
    if frame.shape[0] * frame.shape[1] > 1920 * 1080:
        raise HTTPException(status_code=413, detail="Analysis frames must be 1920x1080 or smaller.")
    return frame


def _face_landmark_features(landmarks, width, height, transformation_matrix=None):
    def point(index):
        return np.array([landmarks[index].x * width, landmarks[index].y * height], dtype=np.float64)

    image_points = np.array([point(index) for index in (1, 152, 33, 263, 61, 291)], dtype=np.float64)
    model_points = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0),
        ],
        dtype=np.float64,
    )
    camera_matrix = np.array(
        [[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]],
        dtype=np.float64,
    )
    pose = None
    if transformation_matrix is not None:
        rotation_matrix = np.asarray(transformation_matrix, dtype=np.float64)[:3, :3]
        left, _, right = np.linalg.svd(rotation_matrix)
        rotation_matrix = left @ right
        if np.linalg.det(rotation_matrix) < 0:
            left[:, -1] *= -1
            rotation_matrix = left @ right
        angles = cv2.RQDecomp3x3(rotation_matrix)[0]
        pose = [
            HEAD_YAW_SIGN * float(angles[1]),
            HEAD_PITCH_SIGN * float(angles[0]),
            float(angles[2]),
        ]
    else:
        success, rotation_vector, translation = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            np.zeros((4, 1), dtype=np.float64),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if success:
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            angles = cv2.decomposeProjectionMatrix(np.hstack((rotation_matrix, translation)))[6].flatten()
            pose = [
                HEAD_YAW_SIGN * float(angles[1]),
                HEAD_PITCH_SIGN * float(angles[0]),
                float(angles[2]),
            ]

    gaze_features = None
    eye_aspect_ratio = None
    if len(landmarks) >= 478:
        left_iris = np.mean([point(index) for index in range(468, 473)], axis=0)
        right_iris = np.mean([point(index) for index in range(473, 478)], axis=0)

        def horizontal_ratio(iris, first_corner, second_corner):
            first = point(first_corner)[0]
            second = point(second_corner)[0]
            span = max(first, second) - min(first, second)
            return (iris[0] - min(first, second)) / span             if span > EYE_QUALITY_THRESHOLDS.minimum_eye_landmark_span_px else None

        def vertical_ratio(iris, upper_lid, lower_lid):
            upper = point(upper_lid)[1]
            lower = point(lower_lid)[1]
            span = max(upper, lower) - min(upper, lower)
            return (iris[1] - min(upper, lower)) / span             if span > EYE_QUALITY_THRESHOLDS.minimum_eye_landmark_span_px else None

        horizontal = [
            horizontal_ratio(left_iris, 33, 133),
            horizontal_ratio(right_iris, 362, 263),
        ]
        vertical = [
            vertical_ratio(left_iris, 159, 145),
            vertical_ratio(right_iris, 386, 374),
        ]
        if all(value is not None for value in horizontal + vertical):
            gaze_features = [
                float(np.mean(horizontal)),
                float(np.mean(vertical)),
            ]

        def aspect_ratio(corners, upper_a, lower_a, upper_b, lower_b):
            width_px = np.linalg.norm(point(corners[0]) - point(corners[1]))
            if width_px <= EYE_QUALITY_THRESHOLDS.minimum_eye_landmark_span_px:
                return None
            return float(
                (np.linalg.norm(point(upper_a) - point(lower_a))
                 + np.linalg.norm(point(upper_b) - point(lower_b)))
                / (2 * width_px)
            )

        ratios = [
            aspect_ratio((33, 133), 160, 144, 158, 153),
            aspect_ratio((362, 263), 385, 380, 387, 373),
        ]
        if all(value is not None for value in ratios):
            eye_aspect_ratio = float(np.mean(ratios))

    return {
        "head_pose": pose,
        "gaze_features": gaze_features,
        "eye_aspect_ratio": eye_aspect_ratio,
    }


def _eye_glare_ratio(gray, landmarks, width, height):
    ratios = []
    for indices in ((33, 133, 159, 145), (362, 263, 386, 374)):
        xs = [landmarks[index].x * width for index in indices]
        ys = [landmarks[index].y * height for index in indices]
        x0, x1 = (
            int(max(min(xs) - EYE_QUALITY_THRESHOLDS.glare_roi_padding_x_px, 0)),
            int(min(max(xs) + EYE_QUALITY_THRESHOLDS.glare_roi_padding_x_px, width)),
        )
        y0, y1 = (
            int(max(min(ys) - EYE_QUALITY_THRESHOLDS.glare_roi_padding_y_px, 0)),
            int(min(max(ys) + EYE_QUALITY_THRESHOLDS.glare_roi_padding_y_px, height)),
        )
        roi = gray[y0:y1, x0:x1]
        if roi.size:
            ratios.append(
                float((roi >= EYE_QUALITY_THRESHOLDS.glare_pixel_threshold).mean())
            )
    return max(ratios) if ratios else None


def _eye_width_px(landmarks, width, height):
    def span(first, second):
        return float(
            np.hypot(
                (landmarks[first].x - landmarks[second].x) * width,
                (landmarks[first].y - landmarks[second].y) * height,
            )
        )

    return min(span(33, 133), span(362, 263))


def _fit_gaze_calibration(points):
    if len(points) != 9:
        raise ValueError("Gaze calibration requires all nine screen points.")
    expected_targets = {(round(x, 2), round(y, 2)) for x in (0.1, 0.5, 0.9) for y in (0.1, 0.5, 0.9)}
    actual_targets = {(round(point.screen_x, 2), round(point.screen_y, 2)) for point in points}
    if actual_targets != expected_targets:
        raise ValueError("Calibration must include each point in the 3-by-3 screen grid exactly once.")
    if any(len(point.gaze_features) != 2 or len(point.head_pose) != 3 for point in points):
        raise ValueError("Each calibration sample needs two gaze values and three head-pose angles.")
    if any(
        not np.isfinite(value)
        for point in points
        for value in [point.screen_x, point.screen_y, *point.gaze_features, *point.head_pose]
    ):
        raise ValueError("Calibration values must be finite numbers.")
    if any(
        point.eye_aspect_ratio is not None and not np.isfinite(point.eye_aspect_ratio)
        for point in points
    ):
        raise ValueError("Calibration values must be finite numbers.")

    features = np.array([point.gaze_features for point in points], dtype=np.float64)
    targets = np.array([[point.screen_x, point.screen_y] for point in points], dtype=np.float64)
    gaze_design = np.column_stack((features, np.ones(len(features))))
    gaze_coefficients, _, rank, _ = np.linalg.lstsq(gaze_design, targets, rcond=None)
    if rank < 3 or not np.isfinite(gaze_coefficients).all():
        raise ValueError("Gaze calibration did not capture enough eye movement across the screen.")

    use_head_pose = os.environ.get("CALIBRATION_USE_HEAD_POSE") == "1"
    if use_head_pose:
        head_pose = np.array([point.head_pose for point in points], dtype=np.float64)
        design = _design_matrix(features, head_pose)
        coefficients = _fit_ridge(design, targets)
        version = 2
    else:
        design = gaze_design
        coefficients = gaze_coefficients
        version = 1

    if not np.isfinite(coefficients).all():
        raise ValueError("Gaze calibration produced invalid coefficients.")
    fitted_targets = design @ coefficients
    screen_error = float(np.sqrt(np.mean(np.sum((fitted_targets - targets) ** 2, axis=1))))
    if screen_error > CALIBRATION_THRESHOLDS.maximum_screen_fit_error:
        raise ValueError("Gaze calibration was inconsistent. Follow each point with your eyes and retry.")
    head_pose_baseline = np.mean([point.head_pose for point in points], axis=0)
    eye_aspect_ratios = [
        point.eye_aspect_ratio for point in points if point.eye_aspect_ratio is not None
    ]
    return {
        "coefficients": coefficients.tolist(),
        "headPoseBaseline": head_pose_baseline.tolist(),
        "version": version,
        "earBaseline": (
            float(np.median(eye_aspect_ratios))
            if len(eye_aspect_ratios) >= CALIBRATION_THRESHOLDS.minimum_ear_baseline_samples
            else None
        ),
    }


def _design_matrix(gaze_features, head_pose):
    gaze_features = np.asarray(gaze_features, dtype=np.float64)
    head_pose = np.asarray(head_pose, dtype=np.float64)
    return np.column_stack(
        (gaze_features, head_pose[:, :2] / HEAD_ANGLE_SCALE, np.ones(len(gaze_features)))
    )


def _fit_ridge(design, targets, lam=RIDGE_LAMBDA):
    penalty = lam * np.eye(design.shape[1])
    penalty[-1, -1] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ targets)


def _mapped_gaze(features, raw_head_pose, calibration):
    if not features or not calibration:
        return None
    coefficients = np.asarray(calibration["coefficients"], dtype=np.float64)
    if coefficients.shape == (3, 2):
        row = np.array([features[0], features[1], 1.0])
    elif coefficients.shape == (5, 2):
        if raw_head_pose is None:
            return None
        row = _design_matrix([features], [raw_head_pose])[0]
    else:
        raise ValueError("Gaze calibration coefficients must have shape 3x2 or 5x2.")
    coordinates = row @ coefficients
    return [float(coordinates[0]), float(coordinates[1])]


def _screen_zone(x, y, margin=SCREEN_MARGIN):
    """Return a direction only when calibrated gaze falls outside the screen."""
    if x is None or y is None:
        return "unknown"
    dx = x - 0.5 if x < -margin or x > 1 + margin else 0.0
    dy = y - 0.5 if y < -margin or y > 1 + margin else 0.0
    if dx == 0.0 and dy == 0.0:
        return "center"
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def _gaze_zone(horizontal, vertical):
    """Return raw iris direction using the subject's left/right convention."""
    if horizontal is None or vertical is None:
        return "unknown"
    horizontal_offset = horizontal - 0.5
    vertical_offset = vertical - 0.5
    if max(abs(horizontal_offset), abs(vertical_offset)) < GAZE_ZONE_MARGIN:
        return "center"
    if abs(horizontal_offset) >= abs(vertical_offset):
        return "left" if horizontal_offset > 0 else "right"
    return "down" if vertical_offset > 0 else "up"


def _eye_look_from_blendshapes(blendshapes):
    if not blendshapes:
        return None
    scores = {category.category_name: float(category.score) for category in blendshapes}
    if any(key not in scores for key in EYE_LOOK_KEYS):
        return None
    return {
        "up": (scores["eyeLookUpLeft"] + scores["eyeLookUpRight"]) / 2,
        "down": (scores["eyeLookDownLeft"] + scores["eyeLookDownRight"]) / 2,
        "left": (scores["eyeLookOutLeft"] + scores["eyeLookInRight"]) / 2,
        "right": (scores["eyeLookInLeft"] + scores["eyeLookOutRight"]) / 2,
    }


def _blendshape_zone(eye_look, threshold=BLEND_THRESHOLD):
    if eye_look is None:
        return "unknown"
    direction, score = max(eye_look.items(), key=lambda item: item[1])
    return direction if score >= threshold else "center"


def fuse_gaze_zones(sources):
    """Fuse directional evidence without treating a neutral source as disagreement."""
    votes = {
        name: zone
        for name, zone in sources.items()
        if zone not in (None, "unknown", "center")
    }
    if not votes:
        has_neutral_source = any(zone == "center" for zone in sources.values())
        return ("center", "neutral") if has_neutral_source else ("unknown", "none")
    if len(votes) == 1:
        return next(iter(votes.values())), "single_source"
    zone, count = Counter(votes.values()).most_common(1)[0]
    if (
        count >= GAZE_THRESHOLDS.minimum_agreement_votes
        and count > len(votes) / 2
    ):
        return zone, "agreement"
    return "uncertain", "conflict"


def _face_frame_visibility(face_landmarks):
    if not face_landmarks:
        return False, False

    points = []
    for landmark in face_landmarks:
        x = float(landmark.x)
        y = float(landmark.y)
        if isfinite(x) and isfinite(y):
            points.append((x, y))
    if len(points) < FRAME_QUALITY_THRESHOLDS.minimum_valid_face_landmarks:
        return False, False

    x_coordinates = [x for x, _ in points]
    y_coordinates = [y for _, y in points]
    min_x, max_x = min(x_coordinates), max(x_coordinates)
    min_y, max_y = min(y_coordinates), max(y_coordinates)
    face_width = max_x - min_x
    face_height = max_y - min_y
    if face_width <= 0 or face_height <= 0:
        return False, False

    face_out_of_frame = (
        min_x < -FRAME_EDGE_TOLERANCE
        or max_x > 1 + FRAME_EDGE_TOLERANCE
        or min_y < -FRAME_EDGE_TOLERANCE
        or max_y > 1 + FRAME_EDGE_TOLERANCE
    )
    visible_width = max(0.0, min(max_x, 1.0) - max(min_x, 0.0))
    visible_height = max(0.0, min(max_y, 1.0) - max(min_y, 0.0))
    visible_fraction = visible_width * visible_height / (face_width * face_height)
    half_face_visible = face_out_of_frame and 0 < visible_fraction <= HALF_FACE_VISIBLE_FRACTION
    return face_out_of_frame, half_face_visible


def classify_face_state(landmark_count, boxes, out_of_frame, half_visible, usable):
    """Classify face evidence as ok, no_face, partial_face, multiple_faces, or unknown."""
    if landmark_count == 0:
        if boxes:
            if not usable:
                return "unknown"
            confident_boxes = [
                box
                for box in boxes
                if isinstance(box.get("score"), (int, float))
                and not isinstance(box["score"], bool)
                and isfinite(box["score"])
                and box["score"] >= PARTIAL_FACE_MIN_SCORE
            ]
            if not confident_boxes:
                return "unknown"
            return (
                "multiple_faces"
                if len(confident_boxes) >= FACE_THRESHOLDS.minimum_face_count_for_multiple
                else "partial_face"
            )
        return "no_face" if usable else "unknown"

    if max(landmark_count, len(boxes)) >= FACE_THRESHOLDS.minimum_face_count_for_multiple:
        return "multiple_faces"
    if out_of_frame or half_visible:
        return "partial_face"
    return "ok"


def _frame_analysis_signal(frame, timestamp_ms, detectors, calibration=None):
    height, width = frame.shape[:2]
    grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, FRAME_QUALITY_THRESHOLDS.resize_width_px / width)
    quality_frame = cv2.resize(grayscale, (round(width * scale), round(height * scale))) if scale < 1 else grayscale
    brightness = float(cv2.mean(quality_frame)[0])
    sharpness = float(cv2.Laplacian(quality_frame, cv2.CV_64F).var())
    usable = (
        brightness >= FRAME_QUALITY_THRESHOLDS.minimum_brightness
        and sharpness >= FRAME_QUALITY_THRESHOLDS.minimum_sharpness
    )
    haar_boxes, profile_boxes = detectors.detect(grayscale)
    yunet_faces = FACE_DETECTOR.detect(frame)
    detector_faces = (
        yunet_faces
        if FACE_STATE_SOURCE == "yunet"
        else [{"box": box, "score": None} for box in haar_boxes]
    )
    landmark_result = LANDMARK_DETECTOR.detect(frame)
    detected_objects, person_count = OBJECT_DETECTOR.detect(frame)
    face_landmarks = landmark_result.face_landmarks
    landmark_face_count = len(face_landmarks)
    visibility = [_face_frame_visibility(landmarks) for landmarks in face_landmarks]
    face_out_of_frame = any(out_of_frame for out_of_frame, _ in visibility)
    half_face_visible = any(half_visible for _, half_visible in visibility)
    face_state = classify_face_state(
        landmark_face_count,
        detector_faces,
        face_out_of_frame,
        half_face_visible,
        usable,
    )

    matrix = (
        landmark_result.facial_transformation_matrixes[0]
        if landmark_result.facial_transformation_matrixes
        else None
    )
    features = (
        _face_landmark_features(
            face_landmarks[0],
            width,
            height,
            matrix,
        )
        if face_landmarks
        else {"head_pose": None, "gaze_features": None, "eye_aspect_ratio": None}
    )
    raw_head_pose = features["head_pose"]
    head_pose = raw_head_pose
    if raw_head_pose and calibration:
        head_pose = [
            angle - baseline
            for angle, baseline in zip(raw_head_pose, calibration["headPoseBaseline"])
        ]
    head_yaw, head_pitch, head_roll = (
        [round(value, 1) for value in head_pose]
        if head_pose
        else [None, None, None]
    )
    head_facing_forward = (
        head_yaw is not None
        and abs(head_yaw) <= HEAD_TURN_DEGREES
        and abs(head_pitch) <= HEAD_PITCH_DEGREES
    )

    eye_ratio = features["eye_aspect_ratio"]
    ear_baseline = (calibration or {}).get("earBaseline")
    closed_threshold = (
        EAR_CLOSED_BASELINE_RATIO * ear_baseline
        if ear_baseline
        else EAR_CLOSED_FALLBACK_THRESHOLD
    )
    eyes_closed = eye_ratio is not None and eye_ratio < closed_threshold
    glare = (
        _eye_glare_ratio(grayscale, face_landmarks[0], width, height)
        if face_landmarks
        else None
    )
    eye_px = (
        _eye_width_px(face_landmarks[0], width, height)
        if face_landmarks
        else None
    )
    gaze_quality_ok = bool(
        face_landmarks
        and not eyes_closed
        and (glare is None or glare < GLARE_RATIO)
        and (eye_px is None or eye_px >= MIN_EYE_WIDTH_PX)
    )

    raw_gaze = features["gaze_features"]
    iris_zone = _gaze_zone(*raw_gaze) if raw_gaze else "unknown"
    mapped = _mapped_gaze(raw_gaze, raw_head_pose, calibration)
    gaze_x, gaze_y = mapped if mapped else (None, None)
    off_screen_raw = bool(mapped) and (
        gaze_x < -SCREEN_MARGIN
        or gaze_x > 1 + SCREEN_MARGIN
        or gaze_y < -SCREEN_MARGIN
        or gaze_y > 1 + SCREEN_MARGIN
    )
    screen_zone = _screen_zone(gaze_x, gaze_y) if mapped else None
    blendshape_groups = getattr(landmark_result, "face_blendshapes", None)
    blendshapes = blendshape_groups[0] if blendshape_groups else None
    eye_look = _eye_look_from_blendshapes(blendshapes)
    blend_zone = _blendshape_zone(eye_look) if eye_look is not None else "unknown"
    eye_look_scores = (
        {
            category.category_name: float(category.score)
            for category in blendshapes
            if category.category_name in EYE_LOOK_KEYS
        }
        if blendshapes is not None
        else None
    )
    deep_zone = None
    gaze_zone, gaze_agreement = fuse_gaze_zones(
        {"iris": iris_zone, "blend": blend_zone, "deep": deep_zone}
    )
    off_screen_blend_zone = blend_zone if eye_look is not None else iris_zone
    off_screen_zone, off_screen_agreement = fuse_gaze_zones(
        {"screen": screen_zone, "blend": off_screen_blend_zone}
    )
    if not gaze_quality_ok or (calibration and not head_facing_forward):
        gaze_zone, gaze_agreement = "unknown", "gated"
        off_screen_zone, off_screen_agreement = "unknown", "gated"
    gaze_conflict = gaze_agreement == "conflict"
    gaze_off_screen = bool(off_screen_raw and off_screen_zone in DIRECTIONS)

    if mapped:
        camera_vs_screen = (
            "camera"
            if hypot(gaze_x - 0.5, gaze_y - 0.02)
            <= GAZE_THRESHOLDS.camera_direction_distance
            else "screen"
            if not off_screen_raw
            else "off_screen"
        )
    else:
        camera_vs_screen = "approximate" if raw_gaze else "unknown"

    looking_away = bool(
        head_yaw is not None
        and (
            abs(head_yaw) > HEAD_TURN_DEGREES
            or abs(head_pitch) > HEAD_PITCH_DEGREES
            or gaze_off_screen
        )
    )
    face_near_edge = any(
        x <= width * FRAME_QUALITY_THRESHOLDS.face_near_edge_margin
        or y <= height * FRAME_QUALITY_THRESHOLDS.face_near_edge_margin
        or x + box_width
        >= width * (1 - FRAME_QUALITY_THRESHOLDS.face_near_edge_margin)
        or y + box_height
        >= height * (1 - FRAME_QUALITY_THRESHOLDS.face_near_edge_margin)
        for x, y, box_width, box_height in haar_boxes
    )
    return {
        "timestampMs": timestamp_ms,
        "signal": "video_frame_analysis",
        "value": {
            "brightness": round(brightness, 2),
            "sharpness": round(sharpness, 2),
            "width": width,
            "height": height,
            "face_detection_usable": usable,
            "face_state": face_state,
            "face_count": max(landmark_face_count, len(yunet_faces)),
            "detector_face_count": len(yunet_faces),
            "haar_face_count": len(haar_boxes),
            "landmark_face_count": landmark_face_count,
            "person_count": person_count,
            "face_out_of_frame": face_out_of_frame,
            "half_face_visible": half_face_visible,
            "detected_objects": detected_objects,
            "profile_face_count": len(profile_boxes),
            "face_near_edge": face_near_edge,
            "head_yaw": head_yaw,
            "head_pitch": head_pitch,
            "head_roll": head_roll,
            "gaze_horizontal": (
                round(gaze_x if mapped else raw_gaze[0], 3)
                if mapped or raw_gaze
                else None
            ),
            "gaze_vertical": (
                round(gaze_y if mapped else raw_gaze[1], 3)
                if mapped or raw_gaze
                else None
            ),
            "gaze_calibrated": bool(mapped),
            "gaze_zone": gaze_zone,
            "blend_zone": blend_zone,
            "screen_gaze_zone": screen_zone,
            "off_screen_zone": off_screen_zone,
            "off_screen_agreement": off_screen_agreement,
            "eye_look_scores": eye_look_scores,
            "gaze_agreement": gaze_agreement,
            "gaze_sources": {
                "iris": iris_zone,
                "blend": blend_zone,
                "deep": deep_zone,
            },
            "gaze_conflict": gaze_conflict,
            "gaze_quality_ok": gaze_quality_ok,
            "eye_glare_ratio": round(glare, 3) if glare is not None else None,
            "eye_width_px": round(eye_px, 1) if eye_px is not None else None,
            "gaze_off_screen": gaze_off_screen,
            "looking_away": looking_away,
            "camera_vs_screen": camera_vs_screen,
            "eye_aspect_ratio": round(eye_ratio, 3) if eye_ratio is not None else None,
            "eyes_closed": bool(eyes_closed),
            "head_movement_count": 0,
            "blink_rate_per_minute": 0,
            "perclos_60s": 0,
        },
        "confidence": 0.85 if face_landmarks else 1.0,
    }


def _build_flags(signals):
    tracker = PersistentFlagTracker()
    for signal in signals:
        tracker.observe(signal)
    return tracker.current_flags()


def _deduplicate_boxes(boxes):
    result = []
    for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
        if not any(
            _intersection_over_union(box, existing)
            >= FACE_THRESHOLDS.haar_iou_dedup_threshold
            for existing in result
        ):
            result.append(box)
    return result


def _intersection_over_union(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[0] + first[2], second[0] + second[2])
    bottom = min(first[1] + first[3], second[1] + second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return intersection / union if union else 0.0

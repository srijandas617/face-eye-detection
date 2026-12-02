import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError


THRESHOLDS_PATH = Path(__file__).with_name("thresholds.json")
RULE_TYPES = frozenset(
    {
        "no_face_visible",
        "partial_face_visible",
        "multiple_faces",
        "second_person_suspected",
        "object_detected",
        "head_turned_left",
        "head_turned_right",
        "head_looked_up",
        "head_looked_down",
        "head_tilt",
        "gaze_left",
        "gaze_right",
        "gaze_up",
        "gaze_down",
        "eyes_off_screen",
        "looking_away",
        "eyes_closed",
        "frequent_head_movement",
    }
)


class ConfigSection(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FaceThresholds(ConfigSection):
    yunet_score_threshold: float = Field(ge=0, le=1)
    min_face_area_ratio: float = Field(ge=0, le=1)
    partial_face_min_score: float = Field(ge=0, le=1)
    detector_resize_max_width_px: int = Field(gt=0)
    haar_scale_factor: float = Field(gt=1)
    haar_min_neighbors: int = Field(gt=0)
    haar_min_size_px: int = Field(gt=0)
    haar_iou_dedup_threshold: float = Field(ge=0, le=1)
    yunet_nms_threshold: float = Field(ge=0, le=1)
    yunet_top_k: int = Field(gt=0)
    minimum_face_count_for_multiple: int = Field(ge=2)
    minimum_person_count_for_second_person: int = Field(ge=2)
    landmark_max_faces: int = Field(gt=0)
    landmarker_detection_confidence: float = Field(ge=0, le=1)
    landmarker_presence_confidence: float = Field(ge=0, le=1)


class FrameQualityThresholds(ConfigSection):
    resize_width_px: int = Field(gt=0)
    minimum_brightness: float = Field(ge=0, le=255)
    minimum_sharpness: float = Field(ge=0)
    frame_edge_tolerance: float = Field(ge=0, lt=0.5)
    half_face_visible_max_fraction: float = Field(ge=0, le=1)
    minimum_valid_face_landmarks: int = Field(ge=3)
    face_near_edge_margin: float = Field(ge=0, lt=0.5)


class GazeThresholds(ConfigSection):
    head_turn_degrees: float = Field(gt=0, le=180)
    head_pitch_degrees: float = Field(gt=0, le=180)
    head_tilt_degrees: float = Field(gt=0, le=180)
    iris_zone_margin: float = Field(gt=0, le=0.5)
    screen_margin: float = Field(ge=0, lt=0.5)
    blendshape_score_threshold: float = Field(ge=0, le=1)
    camera_direction_distance: float = Field(gt=0)
    minimum_agreement_votes: int = Field(ge=2)


class EyeQualityThresholds(ConfigSection):
    glare_ratio_threshold: float = Field(ge=0, le=1)
    glare_pixel_threshold: int = Field(ge=0, le=255)
    glare_roi_padding_x_px: int = Field(ge=0)
    glare_roi_padding_y_px: int = Field(ge=0)
    minimum_eye_width_px: float = Field(gt=0)
    ear_baseline_closed_ratio: float = Field(ge=0, le=1)
    ear_fallback_closed_threshold: float = Field(ge=0, le=1)
    minimum_eye_landmark_span_px: float = Field(gt=0)


class CalibrationThresholds(ConfigSection):
    ridge_lambda: float = Field(ge=0)
    head_angle_scale_degrees: float = Field(gt=0)
    maximum_screen_fit_error: float = Field(gt=0)
    minimum_ear_baseline_samples: int = Field(gt=0)


class ObjectThresholds(ConfigSection):
    score_threshold: float = Field(ge=0, le=1)
    maximum_results: int = Field(gt=0)


class RuntimeThresholds(ConfigSection):
    sample_interval_ms: int = Field(gt=0)
    maximum_samples: int = Field(gt=0)
    ui_signal_interval_ms: int = Field(gt=0)
    fallback_video_fps: float = Field(gt=0)


class TemporalThresholds(ConfigSection):
    session_gap_sample_multiplier: float = Field(gt=0)
    maximum_session_gap_ms: int = Field(gt=0)
    head_movement_delta_degrees: float = Field(gt=0)
    head_movement_window_ms: int = Field(gt=0)
    frequent_head_movement_minimum_changes: int = Field(gt=0)
    blink_window_ms: int = Field(gt=0)
    eye_state_window_ms: int = Field(gt=0)
    eye_metrics_start_after_ms: int = Field(ge=0)


class RuleTiming(ConfigSection):
    duration_ms: int = Field(gt=0)
    gap_ms: int = Field(ge=0)
    cooldown_ms: int = Field(ge=0)


class ThresholdSettings(ConfigSection):
    face: FaceThresholds
    frame_quality: FrameQualityThresholds
    gaze: GazeThresholds
    eye_quality: EyeQualityThresholds
    calibration: CalibrationThresholds
    objects: ObjectThresholds
    runtime: RuntimeThresholds
    temporal: TemporalThresholds
    rules: dict[str, RuleTiming]


def load_thresholds(path=THRESHOLDS_PATH):
    try:
        with Path(path).open("r", encoding="utf-8") as config_file:
            data = json.load(config_file)
    except OSError as error:
        raise RuntimeError(f"Could not read threshold configuration at {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in threshold configuration at {path}: {error}") from error

    try:
        thresholds = ThresholdSettings.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"Invalid threshold configuration at {path}:\n{error}") from error

    configured_rules = set(thresholds.rules)
    if configured_rules != RULE_TYPES:
        missing = sorted(RULE_TYPES - configured_rules)
        unexpected = sorted(configured_rules - RULE_TYPES)
        raise ValueError(
            f"Threshold rules at {path} do not match PERSISTENT_RULES "
            f"(missing: {missing}; unexpected: {unexpected})."
        )
    return thresholds

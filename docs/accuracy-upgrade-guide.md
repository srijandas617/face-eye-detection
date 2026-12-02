# Accuracy Upgrade Guide: Gaze, Face-State and Multi-Face Detection

Interview Integrity MVP (React/Vite + Node/Express + FastAPI worker).
Purpose: integrate open-source models and logic fixes into the existing project to flag:

1. Eye movement: gaze directed up, down, left or right, with or without spectacles.
2. Face state: face not in frame, partial face, no face, multiple faces.

This guide is written to be executed task by task with GitHub Copilot.

---

## 0. How to use this guide with GitHub Copilot

1. Save this file as `docs/accuracy-upgrade-guide.md` and create `.github/copilot-instructions.md` from Appendix A.
2. Work on **one task at a time**, each on its own git branch. Commit only after the tests pass.
3. In Copilot Chat, attach the files named in the task (for example `#file:backend/analysis/app.py`) and paste the task's **Copilot prompt**.
4. Do not accept angle, sign or left/right logic from Copilot without running the debug tools in T2. Wrong signs are the most common failure here.
5. After every task run:
   ```powershell
   npm --workspace backend run test:python
   npm --workspace backend run test:node
   ```
6. All numeric thresholds in this guide are **starting values**. Tune them with the evaluation harness from T0, not by guessing.

> Scope note: the worker code in this guide is based on `backend/analysis/app.py` as it exists now. The React and Node parts were described from the codebase report and not from source, so those steps are Copilot prompts rather than finished code.

---

## 1. Events in scope

| Event | Flag types | Main signals |
|---|---|---|
| Gaze up / down / left / right | `gaze_up`, `gaze_down`, `gaze_left`, `gaze_right`, `eyes_off_screen`, `looking_away` | MediaPipe blendshapes, calibrated gaze mapping, optional deep gaze model |
| No face | `no_face_visible` | Landmarker + YuNet + frame quality gate |
| Partial face | `partial_face_visible` | Landmark bounds, YuNet box when landmarks fail |
| Multiple faces | `multiple_faces`, `second_person_suspected` | Landmarker count, YuNet count, EfficientDet person count |

Out of scope here: identity checks, audio, vitals, deepfake detection.

---

## 2. Current architecture and what changes

```text
Browser (React/Vite :5173)
  └─ /api → Node/Express (:3000)  ── sessions.json + recordings
                └─ Python/FastAPI worker (:8000)
                      ├─ MediaPipe Face Landmarker   (+ blendshapes ON)        [changed]
                      ├─ EfficientDet-Lite0          (+ person count)           [changed]
                      ├─ YuNet face detector                                    [new, replaces Haar]
                      ├─ Gaze fusion (screen map + blendshapes [+ deep gaze])   [new]
                      └─ PersistentFlagTracker       (+ dropout tolerance)      [changed]
```

| File | Change |
|---|---|
| `backend/analysis/app.py` | Zone logic fixes, calibration v2, blendshape gaze, YuNet, face-state classifier, fusion, quality gating, rules |
| `backend/analysis/models/` | Add `face_detection_yunet_*.onnx` (and optionally a gaze ONNX model) |
| `backend/analysis/gaze_model.py` | New, optional (T9): ONNX deep gaze wrapper |
| `backend/requirements.txt` | Optional: `onnxruntime` (T9 only) |
| `frontend/src/App.jsx` | Higher analysis frame resolution; optional calibration extras |
| `backend/server/index.js` | Verify new calibration fields and signal fields pass through unchanged |
| `backend/tests/test_analysis.py` | Update changed signatures, add new tests |
| `backend/tools/` | New: `evaluate.py`, `pose_debug.py`, optional `gaze_debug.py` |
| `backend/eval/` | New: labelled test clips and `labels.json` (not committed if they contain people) |

---

## 3. Model decisions

| Component | Decision | License / note |
|---|---|---|
| MediaPipe Face Landmarker blendshapes | **Add** (same model bundle, one option) | Apache 2.0 (MediaPipe). Verify your `face_landmarker.task` returns blendshapes |
| YuNet (OpenCV `FaceDetectorYN`) | **Add**, replace Haar cascades | MIT. Download from OpenCV Zoo, confirm current filename and license there |
| EfficientDet-Lite0 `person` count | **Use** (currently discarded) | Already in project |
| L2CS-Net / MobileGaze (ONNX) | **Optional** second opinion (T9) | Check repo license **and** dataset/weights terms before shipping |
| Haar cascades | **Remove** after YuNet is validated | Currently drive no flags |
| SCRFD / RetinaFace | Only if YuNet misses small background faces | Check weight licenses |

---

## 4. Task order

| ID | Task | Needs |
|---|---|---|
| T0 | Baseline test clips + evaluation harness | nothing |
| T1 | Logic fixes (no new models) | T0 |
| T2 | Pose and direction debug tools | T1 |
| T3 | Blendshape gaze zones | T1, T2 |
| T4 | YuNet + face-state classifier + person count | T0 |
| T5 | Gaze fusion + rules + tracker dropout tolerance | T3, T4 |
| T6 | Spectacles: glare, eye-size and per-user EAR gating | T5 |
| T7 | Capture resolution and UI | T5 |
| T8 | Tests | after each task |
| T9 | Optional deep gaze second opinion | T5, T6, T7 evaluated |
| T10 | Docs and third-party license record | end |

T3 and T4 are independent and can be done in parallel by two people.

---

## T0: Baseline clips and evaluation harness

**Why first:** without measurements you cannot tell whether a model or threshold change helped. Run this before touching `backend/analysis/app.py` and again after every task.

### T0.1 Record test clips

Record 10-20 second clips (WebM or MP4) under `backend/eval/clips/`. Minimum set per person:

| Condition | Clips |
|---|---|
| No glasses, good light | look at screen, up, down, left, right (5 clips or one clip with timestamps) |
| Clear glasses | same set |
| Glasses with visible glare | same set |
| Low light | looking at screen, left, right |
| Face states | face leaves frame, half face in frame, nobody in frame, second person behind, poster/photo with a face, second person beside |
| Honest baseline | 3-5 minutes of normal interview-like behaviour, to count false positives |

Use at least 3 different people, different cameras and skin tones. Record only with consent and delete the clips when finished.

### T0.2 Label the clips

Create `backend/eval/labels.json`. Times are milliseconds from the clip start.

```json
{
  "clips": [
    {
      "file": "glasses_look_left.webm",
      "tags": ["glasses"],
      "events": [{ "type": "gaze_left", "startMs": 3000, "endMs": 7000 }]
    },
    {
      "file": "honest_baseline_a.webm",
      "tags": ["honest"],
      "events": []
    }
  ]
}
```

Optional: add a `"calibration"` object (the JSON returned by `POST /calibrate/{id}`) per clip to evaluate calibrated mode.

### T0.3 Evaluation script

The worker already reads `VIDEO_UPLOAD_DIR`, so point it at the clips folder and call `/analyze`.

Create `backend/tools/evaluate.py`:

```python
"""Evaluate flag quality against labelled clips.

Run the worker first:
  $env:VIDEO_UPLOAD_DIR = (Resolve-Path .\backend\eval\clips).Path
  npm run dev:worker
Then:
  .\.venv\Scripts\python.exe .\backend\tools\evaluate.py .\backend\eval\labels.json
"""
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

WORKER = "http://127.0.0.1:8000"


def analyze(filename, calibration=None):
    body = {"filename": filename}
    if calibration:
        body["calibration"] = calibration
    request = urllib.request.Request(
        f"{WORKER}/analyze",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def overlaps(flag, event):
    return flag["startMs"] < event["endMs"] and event["startMs"] < flag["endMs"]


def main(labels_path):
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    totals = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    honest_minutes = 0.0
    honest_false_flags = 0

    for clip in labels["clips"]:
        result = analyze(clip["file"], clip.get("calibration"))
        flags = result["flags"]
        events = clip["events"]
        matched_flags = set()

        for event in events:
            hits = [i for i, f in enumerate(flags) if f["type"] == event["type"] and overlaps(f, event)]
            if hits:
                totals[event["type"]]["tp"] += 1
                matched_flags.update(hits)
            else:
                totals[event["type"]]["fn"] += 1

        for i, flag in enumerate(flags):
            if i not in matched_flags:
                totals[flag["type"]]["fp"] += 1

        if "honest" in clip.get("tags", []):
            honest_minutes += result["durationMs"] / 60000
            honest_false_flags += len(flags)

        print(f'{clip["file"]}: {len(flags)} flags, analyzedUntil={result["analyzedUntilMs"]} ms')

    print("\n type                      TP   FP   FN  precision  recall")
    for flag_type, c in sorted(totals.items()):
        precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else float("nan")
        recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else float("nan")
        print(f" {flag_type:<24} {c['tp']:>3}  {c['fp']:>3}  {c['fn']:>3}  {precision:>9.2f}  {recall:>6.2f}")
    if honest_minutes:
        print(f"\nFlags per honest minute: {honest_false_flags / honest_minutes:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
```

Save the output of the first run as `backend/eval/baseline-YYYYMMDD.txt`. Compare against it after every task.

**Acceptance (provisional, adjust after the baseline):**
- Per-direction gaze recall of at least 80% with and without glasses.
- Multiple-face recall of at least 90%.
- Fewer than 1 false flag per 5 minutes of honest baseline footage.

**Copilot prompt**
> Create `backend/tools/evaluate.py` that reads `backend/eval/labels.json`, calls the worker's `POST /analyze` for each clip, matches returned flags to labelled events by time overlap, and prints per-flag-type TP/FP/FN, precision, recall, and flags per honest minute. Use only the standard library.

---

## T1: Logic fixes (no new models)

These fixes remove false positives and make left/right consistent. Do them before adding models, or you will tune the models against buggy logic.

### T1.1 Keep eye-direction and screen-position zones separate

Directional flags use eye-in-head direction for both calibrated and uncalibrated sessions. This allows sustained up/down glances toward areas within the screen to be flagged. Do not feed the calibrated screen zone into `gaze_zone` fusion: a screen-center vote would conflict with an on-screen eye-direction vote. Use the calibrated screen zone separately for `eyes_off_screen`.

Add to `backend/analysis/app.py`:

```python
DIRECTIONS = ("left", "right", "up", "down")
SCREEN_MARGIN = 0.05


def _screen_zone(x, y, margin=SCREEN_MARGIN):
    """Direction of calibrated gaze when it is OUTSIDE the screen. 'center' means on screen."""
    if x is None or y is None:
        return "unknown"
    dx = x - 0.5 if (x < -margin or x > 1 + margin) else 0.0
    dy = y - 0.5 if (y < -margin or y > 1 + margin) else 0.0
    if dx == 0.0 and dy == 0.0:
        return "center"
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"
```

For directional flags, fuse `_gaze_zone(*raw_gaze)` with an available blendshape direction; the defaults are `gaze.iris_zone_margin = 0.12` and `gaze.blendshape_score_threshold = 0.3` in `backend/analysis/thresholds.json`. For off-screen flags, keep `_screen_zone(mapped_x, mapped_y)` as a separate calibrated check.

### T1.2 One left/right convention: the subject's own left and right

- Calibrated coordinates are already in the user's frame (the dot on the user's left means `screenX = 0.1`).
- The raw iris ratio is measured in image space, where image-right is the subject's left. Use `_gaze_zone` for eye-in-head directions regardless of calibration:

```python
def _gaze_zone(horizontal, vertical):
    """Zone from raw iris ratios, expressed from the SUBJECT's point of view."""
    if horizontal is None or vertical is None:
        return "unknown"
    horizontal_offset = horizontal - 0.5
    vertical_offset = vertical - 0.5
    if max(abs(horizontal_offset), abs(vertical_offset)) < GAZE_ZONE_MARGIN:
        return "center"
    if abs(horizontal_offset) >= abs(vertical_offset):
        # image-right (ratio > 0.5) is the subject's left when the frame is not mirrored
        return "left" if horizontal_offset > 0 else "right"
    return "down" if vertical_offset > 0 else "up"
```

Confirm that `captureVideoFrame()` in `frontend/src/App.jsx` does **not** mirror the canvas (a CSS-mirrored preview is fine, a mirrored capture is not). T2 verifies this empirically.

### T1.3 Include head pose in the gaze calibration

Small head movements shift iris ratios. You already collect `headPose` for each calibration point; use yaw and pitch in the regression.

Update the Pydantic models:

```python
class GazeCalibration(BaseModel):
    coefficients: list[list[float]]
    head_pose_baseline: list[float] = Field(alias="headPoseBaseline")
    version: int = 1
```

Add helpers and replace `_fit_gaze_calibration` and `_mapped_gaze`:

```python
RIDGE_LAMBDA = 1e-2
HEAD_ANGLE_SCALE = 30.0   # keeps head angles on a similar scale to iris ratios


def _design_matrix(gaze_features, head_pose):
    gaze_features = np.asarray(gaze_features, dtype=np.float64)
    head_pose = np.asarray(head_pose, dtype=np.float64)
    return np.column_stack(
        (gaze_features, head_pose[:, :2] / HEAD_ANGLE_SCALE, np.ones(len(gaze_features)))
    )  # columns: iris_h, iris_v, yaw, pitch, bias


def _fit_ridge(design, targets, lam=RIDGE_LAMBDA):
    penalty = lam * np.eye(design.shape[1])
    penalty[-1, -1] = 0.0                      # do not penalize the bias
    return np.linalg.solve(design.T @ design + penalty, design.T @ targets)


def _fit_gaze_calibration(points):
    # --- keep the existing validation block unchanged (9 points, grid check, shapes, finite values) ---
    features = np.array([p.gaze_features for p in points], dtype=np.float64)
    head = np.array([p.head_pose for p in points], dtype=np.float64)
    targets = np.array([[p.screen_x, p.screen_y] for p in points], dtype=np.float64)

    design = _design_matrix(features, head)
    if np.linalg.matrix_rank(design[:, [0, 1, 4]]) < 3:
        raise ValueError("Gaze calibration did not capture enough eye movement across the screen.")
    coefficients = _fit_ridge(design, targets)
    if not np.isfinite(coefficients).all():
        raise ValueError("Gaze calibration produced invalid coefficients.")

    fitted = design @ coefficients
    screen_error = float(np.sqrt(np.mean(np.sum((fitted - targets) ** 2, axis=1))))
    if screen_error > 0.25:
        raise ValueError("Gaze calibration was inconsistent. Follow each point with your eyes and retry.")
    return {
        "coefficients": coefficients.tolist(),
        "headPoseBaseline": head.mean(axis=0).tolist(),
        "version": 2,
    }


def _mapped_gaze(features, raw_head_pose, calibration):
    if not features or not calibration:
        return None
    coefficients = np.asarray(calibration["coefficients"], dtype=np.float64)
    if coefficients.shape[0] == 5:               # version 2
        if raw_head_pose is None:
            return None
        row = _design_matrix([features], [raw_head_pose])[0]
    else:                                        # version 1 (old calibrations)
        row = np.array([features[0], features[1], 1.0])
    coords = row @ coefficients
    return [float(coords[0]), float(coords[1])]
```

Important details:
- Pass **raw** head angles (before baseline subtraction) at apply time. In `_frame_analysis_signal` that is `face_features["head_pose"]`, not the subtracted `head_pose` variable.
- The head-angle columns are nearly constant if the user keeps their head still during calibration, so the ridge term keeps the fit stable. Ask the user to move their head slightly while following the dots.

### T1.4 Stop blocking the event loop

`analyze_frame` is `async def` and runs heavy ML inline, which stalls every other request. Keep the body read async, run the analysis in a thread:

```python
from fastapi.concurrency import run_in_threadpool

@app.post("/analyze-frame/{session_id}")
async def analyze_frame(session_id: str, request: Request, timestamp_ms: int = Query(alias="timestampMs")):
    ...
    body = await request.body()
    frame = _decode_frame(body)
    tracker = LIVE_TRACKERS.setdefault(session_id, PersistentFlagTracker())
    try:
        signal = await run_in_threadpool(
            _frame_analysis_signal, frame, timestamp_ms, FACE_DETECTOR, LIVE_CALIBRATIONS.get(session_id)
        )
        ui_signal, flags = tracker.observe(signal)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"signal": ui_signal, "flags": flags}
```

The client already sends one frame at a time (in-flight guard), so tracker order is preserved. The Landmarker and object detector already hold locks.

**Copilot prompt**
> In `backend/analysis/app.py`: (1) add `_screen_zone` and use it for the gaze zone when a calibration exists; (2) change `_gaze_zone` so left/right are from the subject's point of view; (3) change the gaze calibration to a ridge regression on iris_h, iris_v, yaw/30, pitch/30 and a bias, with `version: 2` in the returned dict and backward compatibility for version 1 coefficients (shape 3x2); (4) change `_mapped_gaze` to take raw head pose; (5) run `analyze_frame` heavy work via `run_in_threadpool`. Update `backend/tests/test_analysis.py` for the new signatures and keep all tests green.

**Acceptance:** all tests pass; calibrated gaze directions can flag sustained eye-in-head movement toward on-screen regions, while `eyes_off_screen` remains restricted to calibrated positions beyond the display bounds.

---

## T2: Pose and direction debug tools

Do this once, and again if you change camera, mirroring or the model bundle. It removes sign and mirroring doubts before tuning.

Create an empty `backend/tools/__init__.py`, then `backend/tools/pose_debug.py`:

```python
"""Print head pose and blendshape directions from the webcam.
Run:  python -m tools.pose_debug
Turn your head and eyes in each direction and write down the signs you see."""
import cv2

from analysis.app import LANDMARK_DETECTOR, _face_landmark_features


def main():
    capture = cv2.VideoCapture(0)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result = LANDMARK_DETECTOR.detect(frame)
        text = "no face"
        if result.face_landmarks:
            matrix = result.facial_transformation_matrixes[0] if result.facial_transformation_matrixes else None
            f = _face_landmark_features(result.face_landmarks[0], frame.shape[1], frame.shape[0], matrix)
            yaw, pitch, roll = f["head_pose"] or (None, None, None)
            text = f"yaw={yaw:.1f} pitch={pitch:.1f} roll={roll:.1f}"
            if getattr(result, "face_blendshapes", None):
                scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
                eye = {k: round(v, 2) for k, v in scores.items() if k.startswith("eyeLook")}
                print(eye)
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("pose_debug", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

(`face_blendshapes` is empty until T3 turns the option on. Re-run after T3.)

### Checklist to fill in

| Action (you are facing the camera, unmirrored frame) | Expected | Observed |
|---|---|---|
| Turn head to **your** left | `head_yaw` < 0 (matches `head_turned_left`) | |
| Turn head to **your** right | `head_yaw` > 0 | |
| Look up (chin up) | `head_pitch` < 0 (matches `head_looked_up`) | |
| Look down | `head_pitch` > 0 | |
| Eyes to **your** left (head still) | `eyeLookOutLeft` and `eyeLookInRight` rise | |
| Eyes up | `eyeLookUpLeft/Right` rise | |

If a sign is flipped, fix it **once** in `_face_landmark_features` with constants, not in the rules:

```python
HEAD_YAW_SIGN = 1      # set to -1 if the check above shows the opposite
HEAD_PITCH_SIGN = 1
...
pose = [HEAD_YAW_SIGN * float(angles[1]), HEAD_PITCH_SIGN * float(angles[0]), float(angles[2])]
```

(Apply to both the transformation-matrix branch and the `solvePnP` branch.)

If the blendshape left/right behave opposite to the table, your frames are mirrored somewhere between the camera and the worker. Remove the mirror (preferred) rather than swapping labels.

**Copilot prompt**
> Create `backend/tools/__init__.py` and `backend/tools/pose_debug.py` that opens the webcam, runs `LANDMARK_DETECTOR.detect`, overlays head yaw/pitch/roll, and prints the eyeLook* blendshape scores. Do not change any analysis logic.

**Acceptance:** the checklist table is filled in and committed to `docs/` or your PR description.

---

## T3: Blendshape gaze zones

**Why:** the Landmarker already runs a blendshape model. Per-eye "look up/down/in/out" scores are a better up/down signal than the iris-to-eyelid ratio.

### T3.1 Verify the model returns blendshapes

Enable the option (below) and print `result.face_blendshapes`. If it is empty with the current `face_landmarker.task`, re-download the official Face Landmarker bundle from the MediaPipe documentation and replace the file.

### T3.2 Enable blendshapes in the Landmarker

```python
options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_LANDMARKER_MODEL)),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=FACE_THRESHOLDS.landmark_max_faces,
    output_face_blendshapes=True,                      # new
    output_facial_transformation_matrixes=True,
    min_face_detection_confidence=FACE_THRESHOLDS.landmarker_detection_confidence,
    min_face_presence_confidence=FACE_THRESHOLDS.landmarker_presence_confidence,
)
```

Threshold values are loaded from `backend/analysis/thresholds.json`; do not add numeric threshold environment overrides.

### T3.3 Convert blendshapes to a direction

Blendshape `Left`/`Right` refer to the **subject's** face. Subject's left means the left eye looks "out" and the right eye looks "in".

```python
EYE_LOOK_KEYS = (
    "eyeLookUpLeft", "eyeLookUpRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
)
BLEND_THRESHOLD = GAZE_THRESHOLDS.blendshape_score_threshold


def _eye_look_from_blendshapes(blendshapes):
    if not blendshapes:
        return None
    scores = {c.category_name: float(c.score) for c in blendshapes}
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
```

Blendshapes describe the eye **inside the head**, so they are only meaningful when the head faces forward. T5 applies that gate.

If the blendshapes are missing (older bundle), fall back to `_gaze_zone(raw_h, raw_v)` from T1.2.

**Copilot prompt**
> In `backend/analysis/app.py`, enable `output_face_blendshapes=True` in `FaceLandmarkerOptions` and add `_eye_look_from_blendshapes` and `_blendshape_zone` exactly as specified in `docs/accuracy-upgrade-guide.md` T3. Read the direction score threshold from `backend/analysis/thresholds.json`. Add unit tests using fake category objects (`types.SimpleNamespace(category_name=..., score=...)`) covering: all four directions, below-threshold returns `center`, missing keys returns `unknown`.

**Acceptance:** `backend/tools/pose_debug` prints eyeLook scores; left/up/right/down eye movements with a still head each produce the matching zone.

---

## T4: YuNet, face-state classifier and person count

### T4.1 Add the model

Download the YuNet ONNX file from the OpenCV Zoo (`face_detection_yunet`), save it as `backend/analysis/models/face_detection_yunet.onnx`, and record its license in `docs/THIRD_PARTY_MODELS.md` (T10). Needs OpenCV 4.5.4 or newer (`opencv-contrib-python` in your requirements is fine).

### T4.2 Replace the Haar class with a YuNet class

```python
YUNET_MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet.onnx"
YUNET_SCORE = FACE_THRESHOLDS.yunet_score_threshold
MIN_FACE_AREA_RATIO = FACE_THRESHOLDS.min_face_area_ratio


class YuNetDetector:
    def __init__(self):
        if not YUNET_MODEL.is_file():
            raise RuntimeError(f"YuNet model is missing: {YUNET_MODEL}")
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
        scale = min(1.0, 640 / width)
        small = cv2.resize(frame, (round(width * scale), round(height * scale))) if scale < 1 else frame
        with self.lock:
            self.detector.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self.detector.detect(small)
        if faces is None:
            return []
        results = []
        for face in faces:
            x, y, w, h = (face[:4] / scale).tolist()
            if (w * h) / (width * height) < MIN_FACE_AREA_RATIO:
                continue
            results.append({"box": (int(x), int(y), int(w), int(h)), "score": float(face[-1])})
        return results


FACE_DETECTOR = YuNetDetector()
```

Delete `FaceDetectors`, `LIVE_DETECTORS`, `_deduplicate_boxes`, `_intersection_over_union` and the per-request `FaceDetectors()` in `/analyze` **after** a T0 comparison shows YuNet is at least as good as Haar. In `/analyze` use the shared `FACE_DETECTOR` and update the `_frame_analysis_signal(..., detectors, ...)` calls.

Each YuNet row is `[x, y, w, h, 10 landmark values, score]`, so `face[-1]` is the score.

### T4.3 Face-state classifier

```python
def classify_face_state(landmark_count, boxes, out_of_frame, half_visible, usable):
    """Returns: ok | no_face | partial_face | multiple_faces | unknown"""
    count = max(landmark_count, len(boxes))
    if count > 1:
        return "multiple_faces"
    if landmark_count == 0:
        if boxes:
            return "partial_face"      # a detector sees a face the mesh cannot use: cut off, extreme angle or covered
        return "no_face" if usable else "unknown"
    if out_of_frame or half_visible:
        return "partial_face"
    return "ok"
```

Why this fixes the old behaviour: when most of a face leaves the frame, the Landmarker usually returns nothing, so the old code reported `no_face`. A detector box without landmarks is now reported as `partial_face`.

### T4.4 Person count

Change `MediaPipeObjectDetector.detect` to return `(objects, person_count)`:

```python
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
    objects = [{"label": k, "confidence": round(v, 3)} for k, v in sorted(scores.items())]
    return objects, person_count
```

Update the caller: `detected_objects, person_count = OBJECT_DETECTOR.detect(frame)`.

**Copilot prompt**
> In `backend/analysis/app.py` replace the Haar-based `FaceDetectors` with a `YuNetDetector` using `cv2.FaceDetectorYN` exactly as in T4.2 of `docs/accuracy-upgrade-guide.md`, add `classify_face_state` (T4.3), and make `MediaPipeObjectDetector.detect` return `(objects, person_count)` (T4.4). Keep the Haar code until I confirm the evaluation comparison, but stop using it for `face_count`. Add tests for `classify_face_state` covering ok, no_face (usable and unusable), partial_face (landmarks missing but box present; out_of_frame), and multiple_faces from either source.

**Acceptance:** run T0; compare `multiple_faces`, `no_face_visible` and the partial-face clips against baseline.

---

## T5: Gaze fusion, rules and tracker dropout tolerance

### T5.1 Fusion

For directional flags, iris and blendshape sources vote on eye-in-head direction. Flag a direction only when available directional sources agree, and treat conflicts as uncertain. The calibrated screen zone is not a direction-fusion vote; it is evaluated separately for `eyes_off_screen`.

```python
from collections import Counter


def fuse_gaze_zones(sources):
    """sources: dict of name -> zone (left/right/up/down/center) or None/'unknown' when unavailable."""
    votes = {name: zone for name, zone in sources.items() if zone not in (None, "unknown")}
    if not votes:
        return "unknown", "none"
    if len(votes) == 1:
        return next(iter(votes.values())), "single_source"
    zone, count = Counter(votes.values()).most_common(1)[0]
    if count >= 2 and count > len(votes) / 2:
        return zone, "agreement"
    return "uncertain", "conflict"
```

### T5.2 Replace `_frame_analysis_signal`

The function below integrates T1 to T4, the T6 quality helpers and a placeholder for the T9 deep gaze source. Helpers `_eye_glare_ratio` and `_eye_width_px` are defined in T6; add them first (or stub them returning `None`).

```python
def _frame_analysis_signal(frame, timestamp_ms, face_detector, calibration=None):
    height, width = frame.shape[:2]
    grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # image quality (unchanged)
    scale = min(1.0, 160 / width)
    quality_frame = cv2.resize(grayscale, (round(width * scale), round(height * scale))) if scale < 1 else grayscale
    brightness = float(cv2.mean(quality_frame)[0])
    sharpness = float(cv2.Laplacian(quality_frame, cv2.CV_64F).var())
    usable = brightness >= 35 and sharpness >= 8

    # detectors
    detector_faces = face_detector.detect(frame)
    landmark_result = LANDMARK_DETECTOR.detect(frame)
    detected_objects, person_count = OBJECT_DETECTOR.detect(frame)

    face_landmarks = landmark_result.face_landmarks
    landmark_face_count = len(face_landmarks)
    visibility = [_face_frame_visibility(landmarks) for landmarks in face_landmarks]
    face_out_of_frame = any(out for out, _ in visibility)
    half_face_visible = any(half for _, half in visibility)
    face_state = classify_face_state(
        landmark_face_count, [f["box"] for f in detector_faces], face_out_of_frame, half_face_visible, usable
    )

    # features for the primary face
    matrix = landmark_result.facial_transformation_matrixes[0] if landmark_result.facial_transformation_matrixes else None
    features = (
        _face_landmark_features(face_landmarks[0], width, height, matrix)
        if face_landmarks
        else {"head_pose": None, "gaze_features": None, "eye_aspect_ratio": None}
    )
    raw_head_pose = features["head_pose"]
    head_pose = raw_head_pose
    if raw_head_pose and calibration:
        head_pose = [a - b for a, b in zip(raw_head_pose, calibration["headPoseBaseline"])]
    head_yaw, head_pitch, head_roll = [round(v, 1) for v in head_pose] if head_pose else [None, None, None]
    head_facing_forward = (
        head_yaw is not None and abs(head_yaw) <= HEAD_TURN_DEGREES and abs(head_pitch) <= HEAD_PITCH_DEGREES
    )

    # eye quality (T6)
    eye_ratio = features["eye_aspect_ratio"]
    ear_baseline = (calibration or {}).get("earBaseline")
    closed_threshold = 0.55 * ear_baseline if ear_baseline else 0.15
    eyes_closed = eye_ratio is not None and eye_ratio < closed_threshold
    glare = _eye_glare_ratio(grayscale, face_landmarks[0], width, height) if face_landmarks else None
    eye_px = _eye_width_px(face_landmarks[0], width, height) if face_landmarks else None
    gaze_quality_ok = bool(
        face_landmarks
        and not eyes_closed
        and (glare is None or glare < GLARE_RATIO)
        and (eye_px is None or eye_px >= MIN_EYE_WIDTH_PX)
    )

    # gaze sources
    raw_gaze = features["gaze_features"]
    iris_zone = _gaze_zone(*raw_gaze) if raw_gaze else "unknown"
    mapped = _mapped_gaze(raw_gaze, raw_head_pose, calibration)
    gaze_x, gaze_y = mapped if mapped else (None, None)
    off_screen_raw = bool(mapped) and (gaze_x < -0.05 or gaze_x > 1.05 or gaze_y < -0.05 or gaze_y > 1.05)
    screen_zone = _screen_zone(gaze_x, gaze_y) if mapped else None

    blendshapes = landmark_result.face_blendshapes[0] if getattr(landmark_result, "face_blendshapes", None) else None
    eye_look = _eye_look_from_blendshapes(blendshapes)
    blend_zone = _blendshape_zone(eye_look) if eye_look is not None else "unknown"
    deep_zone = None   # T9 fills this in

    gaze_zone, gaze_agreement = fuse_gaze_zones({"iris": iris_zone, "blend": blend_zone, "deep": deep_zone})
    off_screen_blend_zone = blend_zone if eye_look is not None else iris_zone
    off_screen_zone, off_screen_agreement = fuse_gaze_zones(
        {"screen": screen_zone, "blend": off_screen_blend_zone}
    )
    if not gaze_quality_ok or (calibration and not head_facing_forward):
        gaze_zone, gaze_agreement = "unknown", "gated"
        off_screen_zone, off_screen_agreement = "unknown", "gated"
    gaze_off_screen = bool(off_screen_raw and off_screen_zone in DIRECTIONS)

    if mapped:
        camera_vs_screen = (
            "camera" if hypot(gaze_x - 0.5, gaze_y - 0.02) <= 0.12 else "screen" if not off_screen_raw else "off_screen"
        )
    else:
        camera_vs_screen = "approximate" if raw_gaze else "unknown"

    looking_away = bool(
        head_yaw is not None
        and (abs(head_yaw) > HEAD_TURN_DEGREES or abs(head_pitch) > HEAD_PITCH_DEGREES or gaze_off_screen)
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
            "face_count": max(landmark_face_count, len(detector_faces)),
            "landmark_face_count": landmark_face_count,
            "detector_face_count": len(detector_faces),
            "person_count": person_count,
            "face_out_of_frame": face_out_of_frame,
            "half_face_visible": half_face_visible,
            "detected_objects": detected_objects,
            "head_yaw": head_yaw,
            "head_pitch": head_pitch,
            "head_roll": head_roll,
            "gaze_horizontal": round(gaze_x if mapped else raw_gaze[0], 3) if (mapped or raw_gaze) else None,
            "gaze_vertical": round(gaze_y if mapped else raw_gaze[1], 3) if (mapped or raw_gaze) else None,
            "gaze_calibrated": bool(mapped),
            "gaze_zone": gaze_zone,
            "screen_gaze_zone": screen_zone,
            "off_screen_zone": off_screen_zone,
            "gaze_agreement": gaze_agreement,
            "gaze_sources": {"iris": iris_zone, "blend": blend_zone, "deep": deep_zone},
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
```

### T5.3 Tracker dropout tolerance

One noisy frame currently resets a run and delays the flag. Add a per-rule `gap_ms` (default 0) in `PersistentFlagTracker.observe`:

```python
for rule in PERSISTENT_RULES:
    if not rule["predicate"](signal["value"]):
        run = self.active_runs.get(rule["type"])
        if run is not None and timestamp - run["lastMs"] <= rule.get("gap_ms", 0):
            continue               # tolerate a short dropout, keep the run alive
        self.active_runs.pop(rule["type"], None)
        continue
    ...
```

At 5 samples per second, `gap_ms = 300` tolerates one missed sample.

### T5.4 Rules

Replace the face-related and gaze rules. Remove `face_out_of_frame` and `half_face_visible` (superseded by `partial_face_visible`; the underlying signal fields stay for debugging).

```python
{
    "type": "no_face_visible", "label": "No face detected", "severity": "medium", "duration_ms": 4000,
    "predicate": lambda v: v["face_state"] == "no_face",
    "note": "Neither the landmark model nor the face detector found a face in usable frames. A review cue, not proof of intent.",
},
{
    "type": "partial_face_visible", "label": "Face partly visible", "severity": "medium",
    "duration_ms": 1000, "gap_ms": 300,
    "predicate": lambda v: v["face_state"] == "partial_face",
    "note": "The face is cut off by the frame edge or only partly usable. Occlusion by hands or objects is not separately detected.",
},
{
    "type": "multiple_faces", "label": "Multiple faces visible", "severity": "medium",
    "duration_ms": 2000, "gap_ms": 300,
    "predicate": lambda v: v["face_state"] == "multiple_faces",
    "note": "More than one face was detected by the landmark model or the face detector. Posters, screens and reflections can cause this.",
},
{
    "type": "second_person_suspected", "label": "Second person suspected", "severity": "low",
    "duration_ms": 2000, "gap_ms": 300,
    "predicate": lambda v: v["person_count"] > 1 and v["face_state"] != "multiple_faces",
    "note": "The object detector sees more than one person but only one face is visible.",
},
{
    "type": "gaze_left", "label": "Gaze directed left", "severity": "low", "duration_ms": 2000, "gap_ms": 300,
    "predicate": lambda v: v["gaze_zone"] == "left",
    "note": "Sustained leftward eye direction (subject's left). Sources agreed or a single source was available; see gaze_agreement.",
},
# same shape for gaze_right, gaze_up, gaze_down
{
    "type": "eyes_off_screen", "label": "Eyes directed outside the calibrated screen", "severity": "medium",
    "duration_ms": 1500, "gap_ms": 300,
    "predicate": lambda v: v["gaze_off_screen"],
    "note": "Calibrated gaze left the screen bounds and a second source agreed, with the head facing forward.",
},
```

Keep the other rules (head turn, pitch, tilt, eyes closed, movement, `looking_away`, objects) unchanged. Add `"gap_ms": 300` to the head-turn and `looking_away` rules as well.

### T5.5 Update the UI and Node pass-through

- `frontend/src/App.jsx`: new flag types arrive with their own `label`, so the log should render them. Check `NON_REVIEW_FLAG_TYPES` and make sure `partial_face_visible`, `multiple_faces`, `second_person_suspected` and all `gaze_*` types are **not** hidden.
- `backend/server/index.js`: confirm the signal object and the calibration object (now with `version`) are passed through without a field whitelist.

**Copilot prompt**
> Replace `_frame_analysis_signal` in `backend/analysis/app.py` with the version in T5.2 of `docs/accuracy-upgrade-guide.md`, add `fuse_gaze_zones`, add the `gap_ms` tolerance to `PersistentFlagTracker.observe`, and update `PERSISTENT_RULES` per T5.4. Update every caller of `_frame_analysis_signal` (`/analyze-frame`, `/analyze`) to pass `FACE_DETECTOR`. In `frontend/src/App.jsx` check `NON_REVIEW_FLAG_TYPES` and the log rendering so new flag types are shown. In `backend/server/index.js` verify no field whitelist drops new signal or calibration fields; report what you find before changing anything.

**Acceptance:** T0 run shows: sustained eye-in-head direction flags can appear while looking toward on-screen regions; `eyes_off_screen` requires calibrated gaze outside the display; partial-face clips now produce `partial_face_visible` instead of `no_face_visible`.

---

## T6: Spectacles and eye-quality gating

Glasses cause glare, frame edges over the eyes and slightly shifted iris landmarks. I did not find a published benchmark for MediaPipe or L2CS accuracy with glasses, so treat this as something to measure with your T0 glasses clips. The approach is to **detect bad eye conditions and suppress gaze flags** rather than guess.

### T6.1 Helpers

```python
GLARE_RATIO = EYE_QUALITY_THRESHOLDS.glare_ratio_threshold
MIN_EYE_WIDTH_PX = EYE_QUALITY_THRESHOLDS.minimum_eye_width_px


def _eye_glare_ratio(gray, landmarks, width, height):
    ratios = []
    for indices in ((33, 133, 159, 145), (362, 263, 386, 374)):
        xs = [landmarks[i].x * width for i in indices]
        ys = [landmarks[i].y * height for i in indices]
        x0, x1 = int(max(min(xs) - 4, 0)), int(min(max(xs) + 4, width))
        y0, y1 = int(max(min(ys) - 6, 0)), int(min(max(ys) + 6, height))
        roi = gray[y0:y1, x0:x1]
        if roi.size:
            ratios.append(float((roi >= 240).mean()))
    return max(ratios) if ratios else None


def _eye_width_px(landmarks, width, height):
    def span(a, b):
        return float(np.hypot((landmarks[a].x - landmarks[b].x) * width, (landmarks[a].y - landmarks[b].y) * height))
    return min(span(33, 133), span(362, 263))
```

This detects glare, not glasses themselves. It does the right thing in both cases: clear glasses without glare keep working, glare pauses gaze flags.

### T6.2 Per-user eye-closure threshold (optional, touches the frontend)

The fallback `0.15` EAR threshold varies by person and by glasses. Capture the user's open-eye EAR during calibration:

1. `/gaze-sample` also returns `eyeAspectRatio` (from `_face_landmark_features`).
2. The calibration UI averages it per point and sends it in each `CalibrationPoint` as `eyeAspectRatio`.
3. `CalibrationPoint` gets `eye_aspect_ratio: float | None = Field(default=None, alias="eyeAspectRatio")`.
4. `_fit_gaze_calibration` stores `earBaseline = median of non-None values` (only if at least 5 values).
5. `GazeCalibration` gets `ear_baseline: float | None = Field(default=None, alias="earBaseline")`.
6. `backend/server/index.js` must keep and pass back `earBaseline`.

The T5.2 code already uses `calibration["earBaseline"]` when present.

**Copilot prompt**
> Add `_eye_glare_ratio` and `_eye_width_px` to `backend/analysis/app.py` as in T6.1 of `docs/accuracy-upgrade-guide.md`. Then implement T6.2: extend `/gaze-sample` to return `eyeAspectRatio`, add the optional fields to `CalibrationPoint` and `GazeCalibration`, store `earBaseline` in `_fit_gaze_calibration`, and update the calibration code in `frontend/src/App.jsx` and the relevant routes in `backend/server/index.js` to carry the new fields. Keep old calibrations (without these fields) working.

### T6.3 Calibrate with the glasses on

Add a short line to the calibration screen: "Wear the glasses you will use in the interview." The calibration fit then learns that person's real optical setup.

**Acceptance:** with the glasses-with-glare clips, gaze flags are suppressed instead of wrong (check `gaze_quality_ok` and `eye_glare_ratio` in the signals), and the clear-glasses clips still produce correct directions.

---

## T7: Capture resolution and UI

`captureVideoFrame()` scales frames to a **maximum width of 640 px**. At that size each eye is often only 25-35 px wide, which limits both iris and blendshape accuracy more than the choice of model does. This is likely your single biggest accuracy lever.

In `frontend/src/App.jsx`:

```js
const ANALYSIS_FRAME_MAX_WIDTH = 960;   // was 640; try 1280 if network and CPU allow
const ANALYSIS_JPEG_QUALITY = 0.85;
```

Rules:
- Use the **same constants** for calibration frames and live frames, otherwise the calibration mapping will not match live features.
- The worker accepts up to 1 MB and 1920x1080 per frame. At 960 px and quality 0.85, expect roughly 60-120 KB per frame, about 0.5 MB/s at 5 fps on localhost.
- Re-run T0 at 640, 960 and 1280 and keep the smallest setting that meets the targets. Re-calibrate after changing it.

### Benchmark procedure

Keep JPEG quality at 0.85 and use the same camera, lighting, calibration routine and live-capture duration for each maximum width (640, 960 and 1280). Change `ANALYSIS_FRAME_MAX_WIDTH`, reload the app, recalibrate, then capture the same duration of live frames.

To collect the JPEG Blob sizes and per-frame request timings in the browser DevTools console, install this temporary fetch wrapper before calibration/capture:

```js
(() => {
  const nativeFetch = window.fetch.bind(window);
  const measurements = [];
  window.fetch = async (input, init = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    const jpeg = init.body;
    const isCaptureRequest =
      jpeg instanceof Blob &&
      jpeg.type === "image/jpeg" &&
      (url.pathname === "/api/calibration/sample" || /\/api\/sessions\/[^/]+\/frame$/.test(url.pathname));
    const startedAt = performance.now();
    const response = await nativeFetch(input, init);
    if (isCaptureRequest && response.ok) {
      measurements.push({
        jpegBytes: jpeg.size,
        requestWallMs: performance.now() - startedAt,
        endpoint: url.pathname,
      });
    }
    return response;
  };
  window.__captureBenchmark = {
    measurements,
    restore: () => {
      window.fetch = nativeFetch;
    },
  };
})();
```

After capture, run this in the console for the averages:

```js
const samples = window.__captureBenchmark.measurements;
console.table({
  frames: samples.length,
  averageJpegBytes: samples.reduce((sum, sample) => sum + sample.jpegBytes, 0) / samples.length,
  averageRequestWallMsPerFrame:
    samples.reduce((sum, sample) => sum + sample.requestWallMs, 0) / samples.length,
});
window.__captureBenchmark.restore();
```

`averageRequestWallMsPerFrame` includes HTTP overhead; it is a worker-time proxy, not worker-only processing time. Record the frame count and both averages per width, then compare the results alongside the T0 accuracy metrics.

**Copilot prompt**
> In `frontend/src/App.jsx`, replace the hard-coded 640 px maximum and JPEG quality in `captureVideoFrame()` with the constants `ANALYSIS_FRAME_MAX_WIDTH` (960) and `ANALYSIS_JPEG_QUALITY` (0.85), and make sure the same function is used for calibration sampling and live frames. Do not change anything else.

---

## T8: Tests

Run `npm --workspace backend run test:python` after every task. Update or add:

```python
import types
import unittest

from analysis import app


def category(name, score):
    return types.SimpleNamespace(category_name=name, score=score)


class FusionAndZoneTests(unittest.TestCase):
    def test_screen_zone_on_screen_is_center(self):
        self.assertEqual(app._screen_zone(0.1, 0.9), "center")        # corners of the screen are still on screen

    def test_screen_zone_off_screen_directions(self):
        self.assertEqual(app._screen_zone(-0.2, 0.5), "left")
        self.assertEqual(app._screen_zone(1.3, 0.5), "right")
        self.assertEqual(app._screen_zone(0.5, -0.3), "up")
        self.assertEqual(app._screen_zone(0.5, 1.4), "down")

    def test_fusion_agreement_conflict_and_single_source(self):
        self.assertEqual(app.fuse_gaze_zones({"screen": "left", "blend": "left"}), ("left", "agreement"))
        self.assertEqual(app.fuse_gaze_zones({"screen": "center", "blend": "left"}), ("uncertain", "conflict"))
        self.assertEqual(app.fuse_gaze_zones({"screen": None, "blend": "up"}), ("up", "single_source"))
        self.assertEqual(app.fuse_gaze_zones({"screen": None, "blend": "unknown"}), ("unknown", "none"))

    def test_blendshape_direction(self):
        shapes = [category(k, 0.0) for k in app.EYE_LOOK_KEYS]
        scores = {c.category_name: c for c in shapes}
        scores["eyeLookOutLeft"].score = 0.7
        scores["eyeLookInRight"].score = 0.6
        look = app._eye_look_from_blendshapes(shapes)
        self.assertEqual(app._blendshape_zone(look), "left")

    def test_blendshapes_missing_keys_is_unknown(self):
        self.assertEqual(app._blendshape_zone(app._eye_look_from_blendshapes([category("jawOpen", 0.9)])), "unknown")


class FaceStateTests(unittest.TestCase):
    def test_states(self):
        box = (10, 10, 50, 50)
        self.assertEqual(app.classify_face_state(0, [], False, False, True), "no_face")
        self.assertEqual(app.classify_face_state(0, [], False, False, False), "unknown")
        self.assertEqual(app.classify_face_state(0, [box], False, False, True), "partial_face")
        self.assertEqual(app.classify_face_state(1, [box], True, False, True), "partial_face")
        self.assertEqual(app.classify_face_state(1, [box], False, False, True), "ok")
        self.assertEqual(app.classify_face_state(1, [box, box], False, False, True), "multiple_faces")
        self.assertEqual(app.classify_face_state(2, [], False, False, True), "multiple_faces")


class CalibrationV2Tests(unittest.TestCase):
    def test_head_pose_is_used(self):
        import numpy as np
        # screen_x is a linear function of iris_h and yaw; the fit must recover it
        grid = [(x, y) for x in (0.1, 0.5, 0.9) for y in (0.1, 0.5, 0.9)]
        points = []
        for sx, sy in grid:
            yaw = (sx - 0.5) * 10
            iris_h = 0.5 - (sx - 0.5) * 0.4 - yaw / 300
            iris_v = 0.5 + (sy - 0.5) * 0.3
            points.append(app.CalibrationPoint(screenX=sx, screenY=sy, gazeFeatures=[iris_h, iris_v], headPose=[yaw, 0.0, 0.0]))
        calibration = app._fit_gaze_calibration(points)
        self.assertEqual(calibration["version"], 2)
        x, y = app._mapped_gaze([0.5, 0.5], [0.0, 0.0, 0.0], calibration)
        self.assertAlmostEqual(x, 0.5, delta=0.1)
        self.assertAlmostEqual(y, 0.5, delta=0.1)

    def test_version1_calibration_still_maps(self):
        calibration = {"coefficients": [[1, 0], [0, 1], [0, 0]], "headPoseBaseline": [0, 0, 0]}
        self.assertEqual(app._mapped_gaze([0.2, 0.7], [0, 0, 0], calibration), [0.2, 0.7])


class TrackerGapTests(unittest.TestCase):
    def test_single_dropout_does_not_reset_run(self):
        tracker = app.PersistentFlagTracker()
        base = {
            "face_state": "ok", "face_detection_usable": True, "gaze_zone": "left", "person_count": 1,
            "landmark_face_count": 1, "face_out_of_frame": False, "half_face_visible": False,
            "detected_objects": [], "head_yaw": 0, "head_pitch": 0, "head_roll": 0,
            "gaze_off_screen": False, "looking_away": False, "eyes_closed": False,
        }
        flags = []
        for i in range(14):                                   # 14 samples at 200 ms = 2.8 s
            zone = "center" if i == 5 else "left"             # one dropout in the middle
            value = dict(base, gaze_zone=zone)
            _, flags = tracker.observe({"timestampMs": i * 200, "signal": "video_frame_analysis", "value": value})
        self.assertTrue(any(f["type"] == "gaze_left" for f in flags))
```

Notes:
- The tracker test builds a minimal `value` dictionary. If a rule reads a field that is not in `base`, add it there.
- Existing tests for `_mapped_gaze`, `_frame_analysis_signal` and the removed rules (`face_out_of_frame`, `half_face_visible`) need updating to the new signatures and rule names.
- Skip YuNet integration tests when the model file is missing: `@unittest.skipUnless(app.YUNET_MODEL.is_file(), "YuNet model not installed")`.

**Copilot prompt**
> Update `backend/tests/test_analysis.py` for the new behaviour described in `docs/accuracy-upgrade-guide.md` T8. Add the provided tests, fix tests broken by changed function signatures or removed rules, and make sure the backend Python tests pass. Do not weaken existing assertions to make tests pass; tell me if an old test no longer applies.

---

## T9: Optional deep gaze second opinion (L2CS-Net or MobileGaze)

**Do this only if the T5-T7 evaluation still misses your recall target for eyes-only glances, especially with glasses.** Typical error for these models on unconstrained data is around 10 degrees, so they suit direction zones, not exact points, and they add CPU cost and licensing review.

### T9.1 Choose and vet a model

Candidates: L2CS-Net, MobileGaze (lighter backbones with ONNX inference), `ptgaze`. For each, record: repo license, **weights license and training dataset terms** (Gaze360, MPIIGaze, ETH-XGaze each have their own), and input size. Prefer an ONNX export so the runtime stays small.

### T9.2 Wrapper

Add `onnxruntime` to `backend/requirements.txt` and create `backend/analysis/gaze_model.py`:

```python
"""Optional deep gaze estimator. Disabled unless ENABLE_DEEP_GAZE=1."""
import os
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "gaze.onnx"
ENABLED = os.environ.get("ENABLE_DEEP_GAZE") == "1"


class DeepGazeEstimator:
    def __init__(self, model_path=MODEL_PATH):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def estimate(self, face_crop_bgr):
        """Return (yaw_deg, pitch_deg) or None.

        Port the preprocessing (resize, color order, normalization) and the output decoding
        (bins to degrees) from the chosen repository's ONNX inference script. Do not guess them.
        """
        raise NotImplementedError


def build_estimator():
    return DeepGazeEstimator() if ENABLED and MODEL_PATH.is_file() else None
```

### T9.3 Crop and zone

Crop the primary face from the landmark bounds expanded by about 25%, run the estimator, and convert the angles into a zone relative to a neutral baseline:

```python
# If T9 is implemented, add gaze.deep_gaze_center_deg to the JSON schema and
# backend/analysis/thresholds.json, then pass that setting as center_deg.
def _deep_gaze_zone(yaw, pitch, baseline, center_deg):
    if yaw is None or pitch is None or baseline is None:
        return None
    dyaw, dpitch = yaw - baseline[0], pitch - baseline[1]
    if max(abs(dyaw), abs(dpitch)) < center_deg:
        return "center"
    if abs(dyaw) >= abs(dpitch):
        return "right" if dyaw > 0 else "left"     # VERIFY the sign with backend/tools/gaze_debug.py
    return "up" if dpitch > 0 else "down"          # VERIFY the sign with backend/tools/gaze_debug.py
```

Baseline options:
1. **Preferred:** record the deep gaze angles during the 9-point calibration (return `deepGaze` from `/gaze-sample`, average over the nine points, store as `deepGazeBaseline` in the calibration).
2. **Fallback:** median of the first 50 samples of a session, assuming the candidate looks at the screen.

Then set `deep_zone = _deep_gaze_zone(...)` in T5.2 and keep fusion as is: with three sources, two must agree.

### T9.4 Debug tool

Create `backend/tools/gaze_debug.py` (like `pose_debug.py`) that prints the deep gaze yaw/pitch while you look in each direction, and fill in the sign table before trusting `_deep_gaze_zone`.

**Copilot prompt**
> Create `backend/analysis/gaze_model.py` as in T9.2 of `docs/accuracy-upgrade-guide.md`. Read the ONNX inference script of the gaze repo I vendor under `third_party/gaze-reference/` and implement `estimate` with exactly its preprocessing and output decoding. Add `gaze.deep_gaze_center_deg` to the threshold schema and JSON, read it from config, add `_deep_gaze_zone`, load the estimator at startup only when `ENABLE_DEEP_GAZE=1`, and wire `deep_zone` into `_frame_analysis_signal`. Add `backend/tools/gaze_debug.py`. Keep behaviour unchanged when the flag is off.

**Acceptance:** with the flag on, T0 recall for eyes-only glances improves without raising false positives per honest minute. If it does not, leave the flag off.

---

## T10: Documentation and third-party record

Create `docs/THIRD_PARTY_MODELS.md`:

| Model | Source | License | Weights/data terms | Used for |
|---|---|---|---|---|
| MediaPipe Face Landmarker | MediaPipe | (record) | (record) | landmarks, blendshapes, head pose |
| EfficientDet-Lite0 | MediaPipe | (record) | (record) | objects, person count |
| YuNet | OpenCV Zoo | (record) | (record) | face count, partial face |
| (optional) gaze model | (record) | (record) | (record) | second-opinion gaze |

Update `README.md` with the `backend/analysis/thresholds.json` settings, the new model files to download, and the evaluation workflow.

### Threshold settings

Thresholds are strict JSON values in `backend/analysis/thresholds.json`. The worker validates the groups `face`, `frame_quality`, `gaze`, `eye_quality`, `calibration`, `objects`, `runtime`, `temporal`, and `rules` at startup. Edit a value and restart the Python worker; do not duplicate numeric thresholds in environment variables.

| JSON path | Default | Meaning |
|---|---|---|
| `gaze.iris_zone_margin` | 0.12 | normalized iris displacement needed for a direction |
| `gaze.blendshape_score_threshold` | 0.3 | blendshape score needed to call a direction |
| `face.yunet_score_threshold` | 0.7 | YuNet confidence |
| `face.min_face_area_ratio` | 0.0025 | smallest accepted face as a fraction of the frame |
| `eye_quality.glare_ratio_threshold` | 0.15 | eye-region glare level that pauses gaze flags |
| `eye_quality.minimum_eye_width_px` | 24 | smallest eye width the worker will trust |
| `rules.gaze_up.duration_ms` | 2000 | sustained duration before an upward gaze flag |
| `rules.eyes_closed.duration_ms` | 1200 | sustained duration before an eyes-closed flag |

---

## Tuning guide (use the T0 harness after each change)

| Symptom | Likely cause | Adjust |
|---|---|---|
| Missed up/down glances | direction threshold too high | lower `gaze.iris_zone_margin` or `gaze.blendshape_score_threshold` cautiously |
| Direction flags with a neutral, centered gaze | iris/blendshape noise or thresholds too sensitive | inspect `gaze_sources` and `gaze_agreement`; raise the iris or blendshape threshold cautiously |
| Direction flags with glasses glare | glare not gated | lower `eye_quality.glare_ratio_threshold` |
| Gaze flags never fire with glasses | glare gate too strict | raise `eye_quality.glare_ratio_threshold`, check `eye_quality.minimum_eye_width_px` |
| `multiple_faces` from posters or reflections | detector too eager | raise `face.yunet_score_threshold`; log second-face size and position |
| Missed background person | small face | raise `face.detector_resize_max_width_px`; lower `face.min_face_area_ratio`; consider SCRFD or RetinaFace |
| `partial_face_visible` on blurry frames | mesh fails, detector succeeds | raise `rules.partial_face_visible.duration_ms`; check frame-quality thresholds |
| Flags flicker on and off | noise | increase that rule's `gap_ms` or `duration_ms` |

---

## Privacy, fairness and review guardrails

- Every flag is a review cue, never evidence of intent. Keep the `note` text on every rule.
- Measure results per skin tone, camera quality and lighting in your T0 clips, not only overall. Gaze and face models are known to perform unevenly across groups.
- Looking away is normal behaviour while thinking. Keep gaze rules at `low` severity unless corroborated by other signals.
- Store test clips only with consent; delete them when finished. The app currently stores media unencrypted and has no automatic retention cleanup, so add both before any real candidate data.

---

## Definition of done

- [ ] T0 baseline recorded and saved
- [ ] T1 logic fixes merged, tests green
- [ ] T2 direction checklist filled in
- [ ] T3 blendshape gaze zones working
- [ ] T4 YuNet replaces Haar, face states classified, person count returned
- [ ] T5 fusion, rules and tracker tolerance merged
- [ ] T6 glare and eye-size gating in place; glasses clips evaluated
- [ ] T7 capture resolution chosen with evidence
- [ ] T8 tests added and passing
- [ ] T9 evaluated; enabled only if it helps
- [ ] T10 docs and third-party record complete
- [ ] Final T0 run meets the targets, or the gaps are written down

---

## Appendix A: `.github/copilot-instructions.md`

```markdown
# Project instructions for Copilot

This repository is an interview-integrity review MVP.
- Frontend: React + Vite in `frontend/src/`.
- API: Node + Express in `backend/server/`, local JSON storage in `storage/`.
- Worker: Python + FastAPI in `backend/analysis/` (MediaPipe, OpenCV, optional ONNX Runtime).

Rules:
- Left/right always mean the SUBJECT's left and right.
- Never mirror frames sent to the worker.
- Analysis thresholds and persistent-rule timings live in `backend/analysis/thresholds.json`; document any new setting and its effect in README.
- Every detection rule goes in `PERSISTENT_RULES` with a type, label, severity, duration_ms, optional gap_ms,
  a predicate and a reviewer-facing note that says it is a review cue, not proof of intent.
- Keep behaviour backward compatible with existing calibrations (version 1) and stored sessions.
- Do not add dependencies without asking. Do not weaken tests to make them pass.
- Python tests: `npm --workspace backend run test:python`. Node tests: `npm --workspace backend run test:node`.
- Follow `docs/accuracy-upgrade-guide.md` task by task.
```

## Appendix B: Troubleshooting

| Problem | Check |
|---|---|
| `face_blendshapes` is empty | Re-download the official Face Landmarker bundle; confirm `output_face_blendshapes=True` |
| Left and right are swapped | Frames are mirrored somewhere; run T2 and remove the mirror |
| Pitch signs look wrong | Set `HEAD_PITCH_SIGN` after T2; do not edit rules |
| `cv2.FaceDetectorYN` missing | OpenCV older than 4.5.4, or a package without the dnn module |
| YuNet finds no faces | Wrong model file, or frame is BGR vs RGB confusion; YuNet expects the BGR frame from OpenCV |
| Calibration rejects with "inconsistent" | Candidate moved their head too much or looked away; retry in good light |
| Old sessions break after calibration change | Keep the `version` check in `_mapped_gaze` |
| Worker slows down | Remove Haar, lower `ANALYSIS_FRAME_MAX_WIDTH`, keep one frame in flight |

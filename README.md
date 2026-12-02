# Interview Integrity MVP

A local-development starter based on the architecture in `docs/Interview Integrity Platform Implementation Roadmap.md`.

For the implemented stack, runtime topology, capture workflows, API surface, flag thresholds, storage model, and limitations, see the [Technical Architecture and Workflow](docs/Technical%20Architecture%20and%20Workflow.md).

## Repository layout

- `frontend/` contains the React/Vite application and its package manifest.
- `backend/` contains the Express API, Python analysis worker, models, tests, evaluation tools, and backend manifests.
- `docs/` contains architecture, development, and model-license documentation.
- `storage/` is the ignored runtime-data directory for saved sessions and recordings; it remains at the repository root to preserve existing local data.
- The root `package.json` coordinates the frontend and backend npm workspaces.

## What is implemented

- **React + Vite** browser-camera capture and review interface.
- **Node.js + Express** API for consent-gated sessions, video-upload endpoints, browser-context events and local metadata persistence.
- **Python + FastAPI + OpenCV + MediaPipe** analysis worker that samples video at five frames per second for face landmarks, head pose, eye direction and object detection.
- The browser UI currently supports live camera capture, not file-picker uploads. Live capture sends sampled frames to the worker while recording; stopping saves the video and flags already detected without a second analysis. The API also supports video uploads, which are analyzed after submission. MediaRecorder WebM duration metadata is repaired when saving live recordings and, when needed, on playback of older live recordings.
- Live capture has a separate **Begin test** step for a nine-point gaze calibration across the browser viewport. The test does not record; after it passes, the user explicitly starts capture. Eye-in-head direction flags (including on-screen up/down glances) use iris and blendshape estimates with or without calibration. Calibration separately maps gaze to detect looking beyond the display; uploads have no candidate-specific calibration, so they cannot report calibrated off-screen gaze or camera-versus-screen classification.
- Opening the live-capture page requests camera permission and shows the camera preview before calibration; microphone access is requested when recording starts. The review log shows persistent event flags only, not per-frame samples or technical-quality observations.
- Video analysis samples frames at 5 FPS with MediaPipe Face Landmarker and MediaPipe Object Detector. Face state uses landmarks and boxes from the detector selected by `FACE_STATE_SOURCE`; `unknown` states do not trigger face-state rules. It reports sustained face absence, partial faces, multiple faces, suspected additional people, head/gaze movement, calibrated off-screen gaze, eyes-closed intervals, frequent head movement and persistent detected objects. Landmark bounds estimate frame-edge cropping; detector-only faces are classified as partial only in usable frames above the score threshold. Neither method detects occlusion.
- The object detector uses the pretrained EfficientDet-Lite0 model and its supported object labels, with a 0.5 confidence threshold and one-second persistence threshold. All supported labels except `person` can appear, including ordinary household objects; the model has no dedicated labels for loose paper, tablets or earpieces. Detections are fallible review cues, not evidence of misuse. Hand detection is not enabled.
- Frame brightness and sharpness are still used internally to avoid treating unusable frames as face absence, but quality events and frame samples are not shown in the UI log.

No custom model training or external training dataset is used. The pretrained MediaPipe Face Landmarker, MediaPipe EfficientDet-Lite0 and OpenCV Zoo YuNet assets are in `backend/analysis/models/`; OpenCV Haar cascades are supplied by the installed OpenCV package. See [Third-party model notices](docs/THIRD_PARTY_MODELS.md) for sources and license status. Head pose, iris ratios, screen gaze, blink and object estimates are approximate and can be affected by lighting, camera placement, glasses, movement and scene content. Gaze calibration is kept in memory and excluded from persisted/public session metadata; live flags use it while processing frames during capture. MediaPipe processes frames locally; its privacy notice states that the Tasks API may send performance and usage metrics. These flags are test observations for human review, not proof of fraud.

This is a Phase 1-style development skeleton, not the complete roadmap. Reference identity matching, face-swap detection, liveness, hand tracking, audio, vitals, evidence clips, reviewer decisions, PDF reports, durable job queues, authentication and production-grade storage are not implemented. Live camera frames are analyzed as they arrive; stopping saves the recording and the flags already detected without a second analysis. The backend upload API analyzes submitted videos after upload, but the browser UI currently has no upload picker. Gaze coordinates are a coarse estimate, not eye-tracking hardware or proof that someone read notes or used another screen.

The consent checkbox is a local development guard, not a legal consent workflow. Do not use this MVP for real hiring decisions or upload real candidate data until privacy, security, access-control, retention, legal and fairness requirements are implemented and reviewed.

## Requirements

- Node.js 20.19+ or 22.12+
- Python 3.10+
- FFmpeg is optional; OpenCV handles supported video formats directly.

## Repository structure

```text
frontend/                 React + Vite application
  src/                    UI components and styles
backend/
  server/                 Node.js + Express API
  analysis/               Python + FastAPI analysis worker and models
  tests/                  Python and Node tests
  tools/                  Evaluation utilities
  requirements.txt        Python dependencies
docs/                     Architecture and project guides
storage/                  Local runtime data (ignored by Git)
package.json              npm workspace commands
```

Install JavaScript dependencies once with `npm install` from the project root. Python dependencies are installed from `backend\requirements.txt` into the project virtual environment.

## Run on Windows (PowerShell)

From the project directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). The development command starts the Python analysis worker on port 8000, Node API on port 3000 and the React/Vite app on port 5173. Allow camera and microphone access in the browser to use live capture.

If PowerShell blocks virtual-environment activation, install Python dependencies using the environment's executable instead:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
npm install
```

Then open three terminals in the project directory and run one command in each:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.analysis.app:app --reload --port 8000
npm run dev:api
npm run dev:frontend
```

## Other useful commands

```powershell
npm --workspace backend run test:python
npm --workspace backend run test:node
npm run build
npm start
```

`npm start` starts only the Node API and expects the Python worker to be available at `http://127.0.0.1:8000`. To serve the built UI from Node, run `npm run build` first; the API serves `frontend/dist/` when it is present.

The API persists session metadata and uploaded videos under the ignored `storage/` directory. This is single-process local storage without authentication, encryption or automatic deletion. Remove local session data manually after development testing.

## Model files and downloads

The following model files are expected under `backend/analysis/models/` and are currently included in this project. If one is missing, download it from its upstream source and save it under the listed local filename:

| Local file | Upstream download |
|---|---|
| `face_landmarker.task` | [MediaPipe Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task) |
| `efficientdet_lite0.tflite` | [MediaPipe EfficientDet-Lite0](https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite) |
| `face_detection_yunet.onnx` | [OpenCV Zoo YuNet model directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet); save `face_detection_yunet_2023mar.onnx` under this local filename. |

OpenCV's Haar cascades are loaded from the installed OpenCV package and are not downloaded separately. YuNet runs in shadow mode alongside Haar; `FACE_STATE_SOURCE` defaults to `legacy`. Compare both sources on the same labelled clips before considering a default change.

## Environment variables

| Variable | Default | Meaning |
|---|---:|---|
| `VIDEO_UPLOAD_DIR` | `storage/uploads` | Worker directory for uploaded videos; point it to `backend/eval/clips` when evaluating clips. |
| `FACE_STATE_SOURCE` | `legacy` | Detector boxes used for face state: `legacy` (Haar) or `yunet`. |
| `CALIBRATION_USE_HEAD_POSE` | `0` (unset) | Set to `1` to enable experimental version-2 calibration; keep it off unless held-out clips improve. |
| `GAZE_DIAGNOSTICS` | `0` | Set to `1` to log per-frame gaze/eye-quality diagnostics from new live frames in the worker console; turn off after debugging. |
| `PORT` | `3000` | Node API port. |
| `ANALYSIS_URL` | `http://127.0.0.1:8000` | Analysis worker base URL used by the Node API. |

## Threshold configuration

Edit [`backend/analysis/thresholds.json`](backend/analysis/thresholds.json) to adjust analysis thresholds. It is strict JSON with no comment syntax; the keys are grouped and named to document their purpose. The worker validates the file at startup and stops with a clear error if a value is missing, out of range, or malformed. Restart the Python worker after changing it. Thresholds apply to new captures and explicit offline evaluation; saved live sessions are not re-analyzed.

| Group | Controls |
|---|---|
| `face` | YuNet score and NMS, minimum face area, partial-face score, shared detector resize width, Haar cascade scale/neighbors/minimum size, box deduplication overlap, multiple-face and second-person counts, landmark detector confidence and face limit. |
| `frame_quality` | Brightness/sharpness usability, image resize for quality measurement, frame-edge and partial-face limits, valid landmark minimum, and near-edge face margin. |
| `gaze` | Head yaw/pitch/tilt limits, iris direction margin, calibrated screen margin, blendshape score, camera-direction distance, and minimum agreeing-source count. |
| `eye_quality` | Glare ratio and saturation pixel threshold, glare crop padding, minimum eye width, EAR closure ratio relative to calibration, fallback EAR threshold, and minimum landmark span. |
| `calibration` | Ridge regularization, head-angle scaling, maximum screen-fit error, and minimum EAR samples for a baseline. |
| `objects` | Object detector confidence and maximum results. |
| `runtime` | Worker frame sample interval, maximum analyzed samples, signal update interval, and fallback FPS for videos without FPS metadata. |
| `temporal` | Out-of-order/dropout tolerance, head-movement angle and window, movement count, blink/eye-state windows, and when eye metrics begin. |
| `rules` | For every flag type, `duration_ms`, allowed `gap_ms`, and `cooldown_ms`. These control how long a condition must persist before a flag appears. |

The current configured gaze values are an iris margin of `0.08` (vertical up below `0.42`, down above `0.58` when vertical movement dominates), blendshape score `0.25`, and an EAR closure threshold of `0.4 × earBaseline` or `0.15` without a baseline. Gaze-direction flags require 1 second of persistence; `eyes_closed` requires 1.5 seconds. These values can change when you edit `backend/analysis/thresholds.json`.

For a fresh local live-capture debug run, set `$env:GAZE_DIAGNOSTICS = "1"` before starting `npm run dev`. The worker writes per-frame diagnostic records to its console; these are not sent to the UI/API, persisted, or used to re-analyze prior sessions. Set it to `"0"` and restart the worker when done.

## Evaluation workflow

The evaluation harness compares worker flags with manually labelled events. It does not upload or analyze clips unless you run it:

1. Copy `backend/eval/labels.example.json` to `backend/eval/labels.json`, place consenting test clips in `backend/eval/clips/`, and add their filenames, tags and labelled events to the JSON.
2. In a PowerShell terminal, point the worker at those clips and start it:

   ```powershell
   $env:VIDEO_UPLOAD_DIR = (Resolve-Path .\backend\eval\clips).Path
   $env:FACE_STATE_SOURCE = "legacy"
   npm run dev:worker
   ```

3. In a second terminal, run the evaluator and save its report:

   ```powershell
   .\.venv\Scripts\python.exe .\backend\tools\evaluate.py .\backend\eval\labels.json --out .\backend\eval\results\legacy.json
   ```

4. To compare detector sources, stop the worker, set `$env:FACE_STATE_SOURCE = "yunet"`, restart it, and run the same labels to a different output file. Compare the per-flag-type and per-tag metrics, honest flags per minute and detector counts before changing the default.

The report includes the evaluator's HTTP request wall time per estimated sampled frame; it includes request overhead and is not worker-only CPU time. Use `--tag <tag>` to filter clips and repeat `--tag` to select more than one tag.

## API outline

- `GET /api/health` — API and worker availability.
- `POST /api/calibration/sample` — analyze one live JPEG frame during the pre-recording gaze calibration.
- `POST /api/sessions` — create an upload or live session; requires `{ "mode": "upload" | "live", "consent": true }`.
- `POST /api/sessions/:id/video` — upload a video in multipart field `video` (maximum 500 MB); live recordings are saved without re-analysis.
- `POST /api/sessions/:id/frame` — submit one live JPEG frame for immediate analysis.
- `POST /api/sessions/:id/events` — record allowlisted live browser events (`tab_hidden`, `window_blur`).
- `GET /api/sessions` and `GET /api/sessions/:id` — list session summaries or retrieve session signals.
- `GET /api/sessions/:id/video` — play a session recording in the local UI.
- Python worker: `GET http://127.0.0.1:8000/health`, `POST /analyze`, `POST /analyze-frame/{session_id}`, `POST /gaze-sample`, `POST /calibrate/{session_id}`, and `POST /finalize-live/{session_id}`.

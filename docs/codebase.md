# Codebase File-by-File Report

This report describes the files present in the workspace and the purpose of their important code areas. It summarizes implementation rather than reproducing complete source files.

## Project at a glance

The application is a local video-interview review MVP made of:

- **React + Vite** for live capture, calibration, session selection, video playback, and the malpractice/event log.
- **Node.js + Express** for session APIs, media storage/playback, local JSON persistence, and worker coordination.
- **Python + FastAPI** for MediaPipe/OpenCV frame analysis and temporal flag generation.

The current React interface offers **live capture only**. The Node and Python APIs still contain upload/offline-analysis routes; those routes are not exposed as an upload flow in the current UI.

```text
Browser (React/Vite :5173)
    └── /api requests → Node/Express (:3000)
                            ├── sessions.json + uploaded recordings
                            └── Python/FastAPI worker (:8000)
                                  ├── MediaPipe Face Landmarker
                                  ├── EfficientDet-Lite0 Object Detector
                                  └── OpenCV decoding and Haar cascades
```

## Application source files

### [frontend/src/App.jsx](../frontend/src/App.jsx)

**Purpose:** Main React page and browser-side live-capture workflow.

**Important code areas:**

- **Helpers and constants:** Nine calibration targets form a 3×3 grid. `captureVideoFrame()` scales a camera frame to a maximum width of 640 pixels and encodes JPEG for the worker. `request()` centralizes JSON requests and API error handling.
- **Session state and polling:** Loads the recent-session list and health state, and refreshes the selected session while reviewing it.
- **Follow-the-dot calibration:** Requests camera-only access, samples each of the nine points, averages valid gaze/head-pose samples, and stores the calibration in component state until capture begins.
- **Live recording:** Requests camera and microphone access and records WebM with `MediaRecorder`. On a 200 ms timer, a separate in-flight-guarded loop sends JPEG frames to `/api/sessions/:id/frame`; returned flags update the UI without re-analyzing the finished recording.
- **Browser-context events:** Sends `tab_hidden` and `window_blur` while recording.
- **Save and playback:** Repairs WebM duration metadata before saving; saved recordings have a persistent play/pause and seek control row. Playback duration repair is attempted when stored and media durations differ.
- **Rendered UI:** Recent live sessions sidebar, consent checkbox, calibration/capture controls, centered video stage, and malpractice log. The current component does not render a video-upload form.
- **`NON_REVIEW_FLAG_TYPES`:** Filters internal quality/framing signal types from the review log without changing the worker's detection calculations.

### [frontend/src/main.jsx](../frontend/src/main.jsx)

**Purpose:** React bootstrap. Imports `App` and the stylesheet, finds the `#root` node, and mounts the app using React `createRoot` inside `React.StrictMode`.

### [frontend/src/styles.css](../frontend/src/styles.css)

**Purpose:** All browser UI styling.

**Important style groups:** Desktop sidebar/main-content layout, responsive layout changes for narrow screens, capture buttons and consent, centered 16:9 video stage, persistent playback controls, calibration dot overlay, and severity-colored malpractice-log rows.

### [backend/server/index.js](../backend/server/index.js)

**Purpose:** Express API, local persistence, file handling, and communication with the Python worker.

**Important code areas:**

- **Startup and storage:** Creates `storage/uploads/`, loads `storage/sessions.json` into an in-memory `Map`, marks interrupted `processing`/`in_progress` sessions failed, and serializes writes through a promise queue. Private gaze-calibration data is omitted from persisted/public sessions.
- **Upload policy:** Multer stores allowed `.mp4`, `.webm`, `.mov`, and `.mkv` files under session-derived names with a 500 MB limit.
- **Session creation:** Validates mode, consent, candidate label, and calibration. For live sessions it asks the worker to fit/accept calibration before saving the session.
- **Live frame route:** Validates session state and timestamp, forwards JPEG bytes to `/analyze-frame/{session_id}`, updates session flags/timing, and persists when a new UI signal or flag is returned.
- **Live save vs upload analysis:** `POST /api/sessions/:id/video` has separate paths. Live recordings are finalized and saved without invoking offline analysis; upload-mode videos are marked processing and passed to `processVideo()`.
- **Other routes:** Health, session listing/details, calibration-sample forwarding, browser-event recording, and video playback.
- **`processVideo()`:** Calls the worker `/analyze` endpoint for upload-mode sessions and persists the resulting duration, signals, flags, and status.
- **`toPublicSession()`:** Hides the stored filename and private calibration while exposing a `videoAvailable` boolean.

### [backend/server/liveCapture.js](../backend/server/liveCapture.js)

**Purpose:** Small live-session finalization helper. Stores the video filename, marks the session ready, clears frame samples, and sets completion metadata while retaining flags already detected during capture.

### [backend/analysis/__init__.py](../backend/analysis/__init__.py)

**Purpose:** Marks `analysis` as a Python package so the worker and tests can import `analysis.app`.

### [backend/analysis/app.py](../backend/analysis/app.py)

**Purpose:** FastAPI analysis worker and the core face, gaze, head-pose, object, and temporal-flag implementation.

**Important code areas:**

- **Configuration and models:** Resolves model/upload paths, sets analysis intervals and thresholds, and defines Pydantic request models.
- **`PERSISTENT_RULES`:** Declarative flag definitions: type, label, severity, persistence duration, predicate, and reviewer-facing note.
- **`PersistentFlagTracker`:** Consumes timestamped frame signals, tracks continuous runs and cooldowns, creates evidence-bearing flags, and emits UI signals at a lower frequency than frame analysis.
- **Detector classes:** `FaceDetectors` wraps OpenCV frontal/profile Haar cascades; `FaceLandmarkDetector` runs MediaPipe Face Landmarker with up to five faces; `MediaPipeObjectDetector` runs EfficientDet-Lite0 and filters `person`.
- **Calibration and eye features:** `_face_landmark_features()` derives head pose, iris ratios, and eye-aspect ratio. `_fit_gaze_calibration()` fits a least-squares mapping from the nine gaze samples; `_mapped_gaze()` and `_gaze_zone()` convert features into screen coordinates/zones.
- **Face framing:** `_face_frame_visibility()` ignores non-finite landmarks and small edge overshoot (1% tolerance), computes the clipped landmark bounding-box fraction, and identifies substantial cropping at the current 65% visible threshold.
- **Frame analysis:** `_frame_analysis_signal()` combines image quality, Haar boxes, Face Landmarker results, head/eye features, gaze, and object detections into the worker's shared signal shape.
- **Video analysis:** `/analyze` decodes uploaded video with OpenCV, samples at approximately 5 FPS, and caps processing at 6,000 samples.
- **Live frame analysis:** `/analyze-frame/{session_id}` analyzes one JPEG and updates the session's in-memory `PersistentFlagTracker`.
- **Calibration and cleanup endpoints:** `/gaze-sample`, `/calibrate/{session_id}`, and `/finalize-live/{session_id}` respectively sample calibration features, fit/store calibration, and release live state.
- **Other endpoints:** `/health` and `/analyze`.

Representative rule shape (the actual implementation has more rules):

```python
{
    "type": "no_face_visible",
    "duration_ms": 4000,
    "predicate": lambda value: (
        value["face_detection_usable"]
        and value["landmark_face_count"] == 0
    ),
}
```

Current face-related persistence settings are 4 seconds for no-face, 600 ms for face-out-of-frame, and 400 ms for substantial cropping. Brightness/sharpness gating remains in place for no-face observations. Cropping is a landmark-bound estimate; it does not detect occlusion by hands or other objects.

### `backend/analysis/models/`

| File | Purpose |
| --- | --- |
| [`face_landmarker.task`](../backend/analysis/models/face_landmarker.task) | Pretrained MediaPipe Face Landmarker task asset for face landmarks, head pose, and eye/gaze measurements. |
| [`efficientdet_lite0.tflite`](../backend/analysis/models/efficientdet_lite0.tflite) | Pretrained MediaPipe object-detection model used for visible-object cues. |

These are model assets, not source code. The project does not train either model.

## Tests

### [backend/tests/test_analysis.py](../backend/tests/test_analysis.py)

**Purpose:** Python `unittest` coverage for worker rules and helper functions.

**Important cases:** Sustained/short no-face periods and quality gating; landmarks out of frame and substantial cropping; calibration mapping and validation; multiple faces and object persistence; head pose, gaze, closed-eye, blink, and movement rules; and live tracker/calibration cleanup.

### [backend/tests/liveCapture.test.js](../backend/tests/liveCapture.test.js)

**Purpose:** Node's built-in `node:test` coverage for `finalizeLiveCapture()`. Confirms that saving a live recording preserves already-detected flags while clearing frame signals and marking the session ready.

## Documentation

### [README.md](../README.md)

**Purpose:** Project overview, environment requirements, Windows PowerShell setup/run instructions, helpful scripts, and a high-level API outline. It contains some earlier upload-UI descriptions; the current React interface is live-only, although the backend upload endpoints remain.

### [docs/Interview Integrity Platform Implementation Roadmap.md](<Interview Integrity Platform Implementation Roadmap.md>)

**Purpose:** Original phased product roadmap, intended architecture, signal catalogue, evaluation plan, risks, and future capabilities. Treat it as planned scope, not a list of features already implemented.

### [docs/Technical Architecture and Workflow.md](<Technical Architecture and Workflow.md>)

**Purpose:** Describes the runtime stack, upload/live workflows, APIs, storage, current flags, privacy limitations, and run/test procedures. Some UI descriptions predate the current live-only React interface.

### `docs/codebase.md`

**Purpose:** This file-by-file codebase inventory and guide to the important source blocks.

## Runtime and dependency configuration

### [package.json](../package.json)

**Purpose:** Root npm-workspace orchestrator for frontend and backend packages.

**Important scripts:** `npm run dev` starts worker, API, and Vite together; `npm run dev:api`, `npm run dev:worker`, and `npm run dev:frontend` start individual processes; `npm run build` creates the frontend build; `npm start` starts the Node API.

### [frontend/package.json](../frontend/package.json) and [backend/package.json](../backend/package.json)

**Purpose:** Keep the browser app's dependencies separate from the Node API's dependencies.

### [package-lock.json](../package-lock.json)

**Purpose:** npm's reproducible dependency-resolution lockfile. It should normally be updated by npm when `package.json` changes; it is not application logic.

### [backend/requirements.txt](../backend/requirements.txt)

**Purpose:** Python runtime dependencies: FastAPI, MediaPipe, NumPy, OpenCV contrib, and Uvicorn.

### [frontend/vite.config.js](../frontend/vite.config.js)

**Purpose:** Enables the React Vite plugin and proxies `/api` requests from the frontend dev server to `http://127.0.0.1:3000`.

### [frontend/index.html](../frontend/index.html)

**Purpose:** Vite HTML shell, page metadata/title, `#root` mount point, and module entry at `/src/main.jsx`.

### [.gitignore](../.gitignore)

**Purpose:** Excludes installed dependencies, Python virtual environment/cache, build output, and generated storage contents while permitting a storage placeholder if one is added.

## Editor and coding-agent integrations

These files are project tooling, not part of the interview application runtime.

### [.claude/settings.json](../.claude/settings.json)

**Purpose:** Configures Claude Code lifecycle hooks to run the local Planviewer hook for tool, session, and prompt events.

### [.claude/planviewer/hook.mjs](../.claude/planviewer/hook.mjs)

**Purpose:** Bundled Planviewer hook for Claude Code. The inspected sections include SQLite schema migrations, database initialization in WAL mode, debug logging, and project/session/plan state integration.

### [opencode.jsonc](../opencode.jsonc)

**Purpose:** Registers the local Planviewer plugin with OpenCode.

### [.opencode/plugins/planviewer/index.js](../.opencode/plugins/planviewer/index.js)

**Purpose:** Bundled OpenCode Planviewer plugin. It uses Bun's SQLite binding, schema migrations, environment-configured debug/database paths, and plan/session integration. It is separate from the interview app.

## Local/generated files and directories

These are present or created during local development but are not application source files:

| Path/pattern | Purpose |
| --- | --- |
| `storage/sessions.json` | Runtime session metadata written by the Node API. |
| `storage/uploads/<session-id>.<extension>` | Uploaded or saved live recordings. Names vary by session. |
| `.planviewer/planviewer.db` | Local Planviewer SQLite state. |
| `.planviewer/planviewer.db-shm` | SQLite shared-memory sidecar for WAL mode. |
| `.planviewer/planviewer.db-wal` | SQLite write-ahead log sidecar. |
| `node_modules/` | Installed npm dependencies. |
| `.venv/` | Local Python virtual environment. |
| `dist/` | Generated Vite production build. |
| `__pycache__/` | Generated Python bytecode cache. |

Dependency trees and session recordings are intentionally not enumerated file-by-file: their contents are generated, large, or user/session data. The application stores local media without encryption or automatic retention cleanup.

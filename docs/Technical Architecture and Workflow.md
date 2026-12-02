# Interview Integrity MVP: Technical Architecture and Workflow

This document describes the code that is currently implemented in this repository. It is not a claim that every capability in the [implementation roadmap](./Interview%20Integrity%20Platform%20Implementation%20Roadmap.md) is available. The current product is a local-development, human-review tool for video-derived face, gaze, head-pose, and visible-object cues.

## 1. System overview

The application has three runtime parts:

1. **React web client** for consent, upload preview, camera capture, gaze calibration, live status, video playback, and the event log.
2. **Node.js/Express API** for session lifecycle, video upload and playback, browser-context events, and local persistence.
3. **Python/FastAPI analysis worker** for image decoding, frame-by-frame OpenCV/MediaPipe analysis, temporal flag generation, and calibration.

All three run on the user's machine in the normal development setup. The browser sends sampled camera frames through the Node API to the Python worker. For uploads, Node saves the original video and asks the worker to analyze it. The system reports review cues; it does not determine whether fraud occurred.

```mermaid
flowchart LR
    Browser["React + Vite browser UI"]
    API["Node.js + Express API"]
    Worker["Python + FastAPI analysis worker"]
    Models["MediaPipe Face Landmarker<br/>EfficientDet-Lite0"]
    OpenCV["OpenCV frame/video decoding<br/>Haar face cascades"]
    Metadata["storage/sessions.json"]
    Videos["storage/uploads/"]

    Browser -->|"JSON, JPEG frames, multipart video"| API
    API -->|"live frame / calibration / upload analysis"| Worker
    Worker --> Models
    Worker --> OpenCV
    API --> Metadata
    API --> Videos
    Worker -. "reads uploaded video" .-> Videos
    API -->|"session status and flags"| Browser
    API -->|"video playback"| Browser
```

### Runtime ports

| Process | Default address | Role |
| --- | --- | --- |
| Vite development server | `http://127.0.0.1:5173` | Serves the React app and proxies `/api` requests to Node. |
| Node/Express API | `http://127.0.0.1:3000` | Session, upload, playback, and persistence API. |
| Python/Uvicorn worker | `http://127.0.0.1:8000` | Calibration and computer-vision endpoints. |

`frontend/vite.config.js` proxies browser `/api` requests to port 3000. In production-style local use, the Node server serves the built `frontend/dist/` directory.

## 2. Technology stack

| Layer | Technologies | Implementation role |
| --- | --- | --- |
| Browser UI | React 19, JSX, Vite 7 | Capture flow, previews, session list, live flag refresh, review log. |
| Browser media APIs | `getUserMedia`, `MediaRecorder`, Canvas, HTML `<video>` | Camera/microphone access, recording, JPEG frame sampling, and playback. |
| Browser recording repair | `fix-webm-duration` | Adds missing duration metadata to MediaRecorder WebM files and repairs older live WebM playback when necessary. |
| API | Node.js ES modules, Express 5, Multer 2 | REST endpoints, multipart upload, local file serving, and process coordination. |
| Analysis service | Python, FastAPI, Pydantic, Uvicorn | Request validation and computer-vision endpoints. |
| Video/image processing | OpenCV, NumPy | Video decoding, frame sampling, image transforms, geometry, and head-pose fallback. |
| Face landmarks | MediaPipe Face Landmarker task model | Face count, face geometry, head pose, iris ratios, and eye measurements. |
| Object recognition | MediaPipe Object Detector with EfficientDet-Lite0 | Pretrained object-category detections from sampled frames. |
| Local persistence | JSON file and local files | Session metadata in `storage/sessions.json`; video files in `storage/uploads/`. |
| Tests | Python `unittest`, Node built-in `node:test` | Flag rules, calibration, face geometry, live-session finalization. |

The model assets are stored in `backend/analysis/models/face_landmarker.task` and `backend/analysis/models/efficientdet_lite0.tflite`. They are pretrained assets; the project does not train a model and does not require a custom training dataset.

### Dependency manifests

- JavaScript dependencies are declared in `frontend/package.json` and `backend/package.json`, coordinated by the root `package.json` npm workspaces and `package-lock.json`.
- Python dependencies are listed in `backend/requirements.txt`: FastAPI, MediaPipe, NumPy, OpenCV contrib, and Uvicorn.
- Supported local development versions documented in the README are Node.js 20.19+ or 22.12+, and Python 3.10+.
- FFmpeg is optional; the application uses OpenCV for supported video formats.

## 3. Important source files

| Path | Responsibility |
| --- | --- |
| [`frontend/src/App.jsx`](../frontend/src/App.jsx) | Capture modes, calibration UX, MediaRecorder lifecycle, live frame requests, video playback, and flag log. |
| [`frontend/src/main.jsx`](../frontend/src/main.jsx) | React application mount point. |
| [`frontend/src/styles.css`](../frontend/src/styles.css) | UI layout and visual styling. |
| [`frontend/vite.config.js`](../frontend/vite.config.js) | React plugin and `/api` development proxy. |
| [`backend/server/index.js`](../backend/server/index.js) | Express routes, local file upload/serving, session lifecycle, and JSON persistence. |
| [`backend/server/liveCapture.js`](../backend/server/liveCapture.js) | Finalizes a live session without clearing its already-detected flags. |
| [`backend/analysis/app.py`](../backend/analysis/app.py) | FastAPI worker, OpenCV/MediaPipe detectors, calibration, frame features, and temporal flag rules. |
| [`backend/analysis/models/`](../backend/analysis/models/) | Pretrained model assets loaded by the analysis worker. |
| [`backend/tests/test_analysis.py`](../backend/tests/test_analysis.py) | Python unit tests for temporal flags, gaze calibration, and face-frame geometry. |
| [`backend/tests/liveCapture.test.js`](../backend/tests/liveCapture.test.js) | Node test for retaining flags when a live capture is saved. |
| [`storage/`](../storage/) | Runtime-created session metadata and uploaded videos; local development data, not source. |

## 4. End-to-end workflows

### 4.1 Upload and review

1. The user chooses a video. The browser previews the selected file using a temporary object URL; no session is created until submission.
2. The user confirms the consent checkbox and submits.
3. React sends `POST /api/sessions` with `mode: "upload"`, the optional candidate label, and `consent: true`.
4. Node validates the request, creates a UUID session with status `awaiting_upload`, and persists it.
5. React sends the video in a multipart `video` field to `POST /api/sessions/:id/video`.
6. Multer accepts `.mp4`, `.webm`, `.mov`, and `.mkv` files up to 500 MB, then saves the file under `storage/uploads/`.
7. For upload mode, Node sets the session status to `processing`, clears previous signals/flags, responds with the session, and starts `processVideo()` in the API process.
8. Node calls the Python worker's `POST /analyze` with the stored filename. The worker validates the filename/path, opens the file with OpenCV, and samples it at approximately 5 frames per second.
9. Each sampled frame is analyzed for face/head/eye/object features. The worker applies temporal rules across the sampled signals, then returns duration, sampled UI signals, analysis limit status, and flags.
10. Node saves the resulting metadata and changes the session to `ready` (or `failed` if processing fails).
11. React polls the selected session about every 2.5 seconds and displays the returned flags beside the saved video.

Uploads are analyzed after submission. Upload mode does not have a candidate-specific gaze calibration; eye direction is therefore approximate.

### 4.2 Live calibration

Calibration is a separate test, not a recording:

1. After consent, the user selects **Begin test**. The browser requests camera access without microphone access.
2. React displays nine targets arranged at normalized viewport positions `0.1`, `0.5`, and `0.9` on each axis.
3. For each target, the client waits briefly and sends three JPEG camera frames to `POST /api/calibration/sample`.
4. Node forwards each frame to the worker's `POST /gaze-sample`. The worker runs Face Landmarker and returns iris-derived gaze features and head pose.
5. The client requires at least two valid samples per target, averages them, and forms nine `{screenX, screenY, gazeFeatures, headPose}` points.
6. When capture is later started, React includes these points in `POST /api/sessions`. Node sends them to `POST /calibrate/{session_id}`.
7. The worker validates the nine-point grid and fits a least-squares mapping from eye features to viewport coordinates. It also computes a mean head-pose baseline.
8. Calibration is kept in process memory for the live session; it is excluded from persisted and public session metadata.

The calibration is an approximate mapping, not a hardware eye tracker. Its result depends on the face/eye landmarks being detected reliably.

### 4.3 Live capture and live flagging

1. After calibration, the user explicitly selects **Start capture**. The browser requests camera and microphone access and creates a live session with status `in_progress`.
2. `MediaRecorder` records WebM (VP8/Opus when supported) in one-second data chunks. These chunks are held in browser memory; the recording itself is uploaded when the user stops.
3. Independently, every 200 ms the client attempts to capture a camera frame from the preview video. Frames are scaled to at most 640 pixels wide, JPEG encoded at quality `0.7`, and sent to `POST /api/sessions/:id/frame` with a capture-relative timestamp. An in-flight guard prevents requests from accumulating if analysis is slower than the interval.
4. Node forwards each JPEG to `POST /analyze-frame/{session_id}` in the Python worker. Live frames must be non-empty JPEGs no larger than 1 MB, and the decoded image must be no larger than 1920×1080.
5. The worker analyzes the frame, updates that session's in-memory `PersistentFlagTracker`, and returns the current flags. It also returns a sampled signal approximately once per second; the Node live route stores the flags and timing, not a per-frame signal history.
6. React replaces the selected session's flag list with the latest response. Flags therefore appear in the UI while the recording is still in progress, after their individual persistence thresholds are met.
7. During capture, browser `visibilitychange` to hidden and window `blur` events are sent to `POST /api/sessions/:id/events`. The API currently accepts only `tab_hidden` and `window_blur`; these are stored as browser events, not merged into the video-flag timeline.
8. On **Stop & save recording**, the client stops the recorder, computes elapsed time, repairs WebM duration metadata with `fix-webm-duration`, and uploads the completed file.
9. The live upload branch marks the session `ready`, preserves all flags already collected, clears sample signals, persists the session, and asks the worker to release its in-memory live tracker/calibration.
10. Live stop does **not** call `/analyze` and does not re-analyze the saved video. The video is saved for playback; the flags are those already detected during capture.

### 4.4 Video playback and duration correction

The review pane uses the browser's native video controls. MediaRecorder-produced WebM files may lack a container duration field, which makes the browser's progress bar reach the end too early.

- New live WebM recordings are repaired before upload using elapsed recording time.
- For an older live session, the client compares the loaded media duration to the session's stored duration. If they differ, it fetches the WebM, repairs the duration metadata, creates a temporary blob URL, and restores the current playback position.
- Temporary object URLs are revoked when no longer needed.

The fallback requires a positive stored session duration. Uploaded MP4/MOV/MKV files are not changed by this live-WebM repair path.

## 5. Video analysis pipeline

### 5.1 Frame extraction and validation

For uploads, the worker uses `cv2.VideoCapture`. It derives an effective frame rate from the file (falling back to 30 FPS if unavailable) and samples approximately every 0.2 seconds. It stops after 6,000 analyzed samples, which is about 20 minutes at that sampling rate. If the limit is reached before the end of the video, the response marks analysis incomplete and includes `analyzedUntilMs`.

For live capture, the browser provides one JPEG at a time; the worker does not receive the live recording as a stream. Both paths call the same frame-analysis function.

The frame analyzer:

1. Measures grayscale brightness and Laplacian sharpness. These are internal checks used to gate no-face observations; technical-quality rows are not shown in the review log.
2. Runs OpenCV frontal/profile Haar cascades as supplemental face detection.
3. Runs MediaPipe Face Landmarker on the RGB frame. It is configured for up to five faces and facial transformation matrices.
4. Runs MediaPipe Object Detector with up to 20 results and a `0.5` score threshold; duplicate category labels are collapsed to their best score, and `person` is excluded.
5. Derives face count, landmark bounds, head pose, iris ratios, eye aspect ratio, gaze zone, and calibrated gaze state.
6. Emits a signal with `timestampMs`, signal name, feature values, and a frame-level confidence value. Temporal rules turn sustained signal states into flags.

### 5.2 Face, pose, and eye features

- **Face count/presence:** MediaPipe landmark count is used for multiple-face and no-face flags. No-face requires a usable frame and at least four seconds without a Face Landmarker result.
- **Face cropping:** finite normalized landmark coordinates more than 1% beyond `[0, 1]` indicate that the face crosses the frame boundary. The “half face visible” estimate uses the fraction of the landmark bounding box inside the image (at most 65% visible); it does not detect hands or other occlusion.
- **Head pose:** the worker uses the Face Landmarker facial transformation matrix when available. It has a `solvePnP` fallback using selected facial landmarks.
- **Gaze:** when the landmark model returns iris points, the worker derives horizontal/vertical iris-to-eye ratios. Live calibration maps these features to viewport coordinates. Without calibration, directions are approximate zones.
- **Eyes:** eye aspect ratio (EAR) is computed from eyelid/eye-corner points. Closed-eye state uses an EAR threshold of `0.18`. Blink rate and PERCLOS-like values are accumulated internally after sufficient samples; they are not standalone fraud flags.
- **Head-motion frequency:** large yaw/pitch changes are kept in a rolling five-second window and used to derive a movement count.

### 5.3 Current flag rules

The rules are conservative temporal filters, not identity or intent classifiers. A flag includes its type, UI label, severity, start/end timestamps, duration, sample count, and explanatory evidence. Object flags also include recognized labels and their highest observed confidence within the flagged interval.

| Flag | Current condition |
| --- | --- |
| No face detected | Face Landmarker count is zero for 4 seconds in usable frames (brightness at least 35 and sharpness at least 8). |
| Face partly out of frame | Face landmarks extend beyond image bounds by more than 1% for 600 ms. |
| Half face visible | Estimated visible landmark bounding-box fraction is at most 65% for 400 ms. This estimates cropping only, not occlusion. |
| Multiple faces visible | More than one MediaPipe face for 2 seconds. |
| Potentially relevant object detected | At least one non-person detector category persists for 1 second. |
| Head turned left/right | Estimated yaw exceeds 20 degrees in the corresponding direction for 2 seconds. |
| Head tilted up/down | Estimated pitch passes the 25-degree directional threshold for 2.5 seconds. |
| Head tilt | Absolute estimated roll exceeds 22 degrees for 2.5 seconds. |
| Gaze directed left/right/up/down | Iris-derived gaze remains outside the center zone for 2 seconds. Direction is approximate without calibration. |
| Eyes directed outside calibrated screen | Calibrated coordinates are outside the screen (with a small tolerance) while the head is generally forward for 1.5 seconds. |
| Looking away from the screen | Sustained head turn or calibrated off-screen gaze for 3 seconds; a 5-second cooldown applies. |
| Eyes closed | EAR remains below `0.18` for 1.2 seconds. |
| Frequent head movement | At least four large pose changes in a rolling five-second window, satisfying the rule's one-second persistence and five-second cooldown. |

The object model's supported labels are generic pretrained categories. This project has no special trained class for loose paper, tablets, earpieces, or “cheating”; ordinary objects can be detected and false detections are possible.

## 6. API surface

### Node/Express API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Reports API readiness and checks Python worker health. |
| `GET /api/sessions` | Lists sessions, newest first. |
| `POST /api/sessions` | Creates an upload/live session; requires consent and a valid mode. |
| `GET /api/sessions/:id` | Returns public session state, signals, and flags. |
| `POST /api/calibration/sample` | Forwards a JPEG to the worker's gaze-sample endpoint. |
| `POST /api/sessions/:id/frame` | Forwards one live JPEG and returns the current flags. |
| `POST /api/sessions/:id/events` | Stores the allowlisted `tab_hidden` or `window_blur` browser event. |
| `POST /api/sessions/:id/video` | Accepts multipart field `video`; upload mode starts offline analysis, live mode saves only. |
| `GET /api/sessions/:id/video` | Serves the stored recording for playback. |

### Python/FastAPI worker

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Worker readiness. |
| `POST /gaze-sample` | Extracts gaze features and pose for one calibration frame. |
| `POST /calibrate/{session_id}` | Validates and stores a live session's calibration in memory. |
| `POST /analyze-frame/{session_id}?timestampMs=...` | Analyzes one live JPEG and updates the session's temporal tracker. |
| `POST /finalize-live/{session_id}` | Drops the live tracker and calibration from worker memory. |
| `POST /analyze` | Samples an uploaded video and returns signals and flags. |

## 7. Session state and storage

Session metadata is held in a Node `Map` while the API is running and serialized to `storage/sessions.json`. Uploaded video files are named from the session ID and uploaded extension under `storage/uploads/`.

A session contains fields such as:

```text
id, candidateName, mode, status, createdAt, durationMs,
videoFileName, signals, flags, analysisComplete, analyzedUntilMs,
browserEvents, processingError
```

The public API omits the private filename and gaze calibration; it exposes `videoAvailable` instead. Calibration is omitted from persisted JSON as well. Upload analysis stores worker signals and flags. Live analysis accumulates flags and timing during capture, then clears the signal array when the recording is saved.

This is deliberately simple local storage: there is no SQL database, object store, queue, multi-process lock, backup, access control, or retention job. On API startup, sessions left `processing` or `in_progress` are marked `failed` because this MVP does not resume interrupted work.

## 8. Security, privacy, and limitations

- The API and worker bind to loopback addresses for local development. This is not a production deployment architecture.
- The consent checkbox is a local UI guard, not a legal consent, identity, or authorization workflow.
- Videos and session metadata are local files without encryption or automatic deletion. Remove test data manually when no longer needed.
- Camera frames and analysis are sent to the local worker. MediaPipe's Tasks API may transmit usage/performance metrics, as noted in the UI and README.
- These cues can be wrong due to lighting, glasses, camera placement, motion, compression, or model limitations. They are not proof of misconduct and must not be used as automatic hiring decisions.
- Identity matching, face verification, liveness/anti-spoofing, deepfake detection, hand detection, audio/speaker/transcript analysis, vitals/rPPG, evidence clips, reviewer decisions, PDF reports, browser clipboard/fullscreen flags, and remote/virtual-device detection are **not implemented**.
- The current browser-context API stores tab-hidden and window-blur events, but the review timeline is generated from video flags; it does not currently present those browser events as fraud flags.
- The roadmap is aspirational and includes systems such as PostgreSQL, Redis/Celery, object storage, and additional models that are not part of this MVP.

## 9. Development and verification

From the project directory in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. `npm run dev` starts the Python worker, Node API, and Vite frontend together. If virtual-environment activation is unavailable, the README contains the equivalent commands using `.\.venv\Scripts\python.exe`.

Useful verification commands:

```powershell
npm --workspace backend run test:python
npm --workspace backend run test:node
npm run build
```

`npm start` runs only the Node API; start the Python worker separately. It serves the React `frontend/dist/` build when that directory exists.

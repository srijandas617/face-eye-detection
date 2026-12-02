# Project instructions for Copilot

This repository is an interview-integrity review MVP.
- Frontend: React + Vite in `frontend/src/`.
- API: Node + Express in `backend/server/`, local JSON storage in `storage/`.
- Worker: Python + FastAPI in `backend/analysis/` (MediaPipe, OpenCV, optional ONNX Runtime).

Rules:
- Left/right always mean the SUBJECT's left and right.
- Never mirror frames sent to the worker.
- Analysis thresholds and persistent-rule timings live in `backend/analysis/thresholds.json`; do not duplicate them as environment variables or inline magic numbers.
- Every detection rule goes in `PERSISTENT_RULES` with a type, label, severity, duration_ms, optional gap_ms,
  a predicate and a reviewer-facing note that says it is a review cue, not proof of intent.
- Keep behaviour backward compatible with existing calibrations (version 1) and stored sessions.
- Do not add dependencies without asking. Do not weaken tests to make them pass.
- Python tests: `npm --workspace backend run test:python`. Node tests: `npm --workspace backend run test:node`.
- Follow `docs/accuracy-upgrade-guide.md` task by task.

## Amendments to docs/accuracy-upgrade-guide.md (these override the guide where they conflict)

1. Evaluation: match flags to labelled events one-to-one (a flag matches at most one event and an event at most one flag), with a timing tolerance (the flag must overlap the event or start within 1000 ms of it). Report results per flag type AND per clip tag (glasses, low-light, honest, etc.) and record worker processing time per sampled frame.
2. Calibration with head pose is experimental: put it behind env CALIBRATION_USE_HEAD_POSE (default 0 = the existing 3-coefficient fit). Never ask users to move their heads. Version 1 fits must keep working. It is enabled only if held-out clips improve.
3. Ordering and threading: if frame analysis runs in a thread pool, process the frames of one session strictly in order with a per-session lock. Create the tracker explicitly (get or create under a lock, not setdefault with a new tracker on every call). Any shared detector (Haar) gets its own lock.
4. Face state: a detector-only face (no landmarks) is `partial_face` only if the frame is usable AND the detector score is at least PARTIAL_FACE_MIN_SCORE (default 0.85). Otherwise return `unknown`. Rules ignore `unknown`.
5. Face and person counts are evidence, not proof. `second_person_suspected` stays low severity.
6. Gaze semantics: gaze_up/down/left/right mean approximate eye-in-head direction with or without calibration, so on-screen glances can trigger them. Keep calibrated screen coordinates separate for eyes_off_screen. Add `gazeCalibrated` to the evidence of gaze flags so reviewers can tell.
7. The live frame route returns flags only. Do not add signal pass-through. Only verify that calibration `version` (and later `earBaseline`) survive the Node round trip.
8. Implementation order: eye-quality helpers (T6.1) are built before the T5 frame-analysis replacement.
9. Never re-analyze or alter saved live sessions. Changes affect new captures and explicit offline evaluation only.
10. Uncalibrated head gate: when no calibration exists, do not apply the head-facing-forward gate to gaze zones (raw head angles have no baseline). Head-turn rules keep working on raw angles.
11. YuNet shadow mode: run YuNet alongside Haar. Add env FACE_STATE_SOURCE (legacy|yunet, default legacy) choosing which boxes feed face_state. Include both counts in evaluation output. Switch the default only after a comparison.
12. Fusion conflicts: count samples where gaze_agreement == "conflict" so missed glances can be measured.
13. After every change run `npm --workspace backend run test:python` and `npm --workspace backend run test:node`. Never weaken existing assertions. Tolerances in new tests are estimates: adjust them only with a stated reason.
14. For every task: reply first with a short plan (files, functions, risks) and wait for my approval before editing.

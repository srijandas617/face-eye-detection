# Interview Integrity Platform: Implementation Roadmap

Video-based interview fraud detection, built on the existing face-vitals (rPPG) pipeline. Assumes 1-2 engineers; week estimates scale accordingly.

## 1. Goal and scope

**Goal:** analyse a 15-20 minute candidate interview (live or uploaded) and produce a timeline of timestamped integrity flags with evidence clips, plus an overall integrity report for a human reviewer.

**In scope for the MVP**

- Video upload mode and live capture mode feeding the same pipeline
- Identity check (face match, liveness), face count, phone and object detection
- Gaze and head-pose off-screen detection
- Audio: voice activity, second speaker, speaker verification
- Browser events (tab switch, focus loss, paste) in live mode
- rPPG vitals (HR, respiration, HRV, stress index) as baseline-deviation context only
- Rules-based fusion engine, reviewer dashboard, PDF integrity report

**Out of scope for the MVP**

- Blood pressure and SpO2 (already deferred)
- Automatic accept/reject decisions
- Deepfake and cloned-voice detection (Phase 8, optional)
- Support for third-party meeting tools (Zoom/Meet/Teams)

## 2. Guiding principles

1. **Signals, not verdicts.** The system flags and explains; a human decides.
2. **One pipeline for both modes.** Uploaded video is processed offline with timestamps from the file; live mode streams the same chunks.
3. **Modular workers.** Every module emits {timestamp, signal, value, confidence}. Modules can be added, removed or disabled without touching the rest.
4. **Vitals are context.** A vitals deviation can add weight to other evidence but never creates a flag on its own.
5. **Conservative thresholds.** Prefer missing a weak signal over wrongly accusing an honest candidate.
6. **Consent and privacy by design** from day one, not bolted on at the end.

## 3. Timeline overview

| Phase | Focus | Duration |
| --- | --- | --- |
| 0 | Foundations, legal, test data plan | Week 1 |
| 1 | Pipeline skeleton and upload mode | Weeks 2-3 |
| 2 | Identity and scene analysis | Weeks 3-5 |
| 3 | Live capture and browser events | Weeks 5-6 |
| 4 | Gaze and audio analysis | Weeks 6-9 |
| 5 | rPPG vitals integration | Weeks 9-11 |
| 6 | Fusion, flags, dashboard, report | Weeks 11-13 |
| 7 | Calibration, evaluation, hardening | Weeks 13-15 |
| 8 | Optional advanced detection | After MVP |

Phases 2, 4 and 5 are largely independent once Phase 1 is done, so with two engineers they can overlap.

## 4. Phase 0: Foundations (Week 1)

**Objectives:** remove ambiguity before writing pipeline code.

**Tasks**

- Fix the signal catalogue (see section 12) and the flag severity tiers.
- Define the event schema and database schema (see section 11).
- Decide the target platform: own web platform first. Third-party meeting capture is a later, limited option.
- Write the consent text and data-retention policy: what is recorded, who sees it, how long it is kept, how a candidate can request deletion. Check the DPDP Act (India) and any other jurisdictions where candidates live.
- Check model licenses (Ultralytics YOLO is AGPL, InsightFace pretrained weights are non-commercial, pyannote models are gated). Choose permissive alternatives where you plan to sell this.
- Set up repo, Docker Compose (API, worker, Redis, Postgres), CI, and a config system for thresholds.
- Plan the test dataset (see section 13): who records, what scenarios, labeling format.

**Deliverables:** architecture doc, schema, signal catalogue, consent text, license decisions, running dev environment.

**Exit criteria:** a new engineer can start the stack with one command, and every module has a written input/output contract.

## 5. Phase 1: Pipeline skeleton and upload mode (Weeks 2-3)

**Objectives:** get a video in, get timestamped signals out, even if the first module is trivial.

**Tasks**

- FastAPI endpoints: create session, upload video, get session status, get signals and flags.
- Storage: object storage for videos and evidence clips, Postgres for metadata and signals.
- Media preprocessing worker (FFmpeg/PyAV): normalise the video, extract frames at 5-10 fps for analysis, keep the original-rate frames available for rPPG, extract mono 16 kHz audio.
- Worker framework (Celery + Redis): a base class every module worker inherits, handling job input, timestamps, retries and writing signals.
- A trivial first module (for example face detection with MediaPipe) to prove the end-to-end path.
- Minimal frontend: upload page, processing status, raw signal timeline view.
- Structured logging and per-module timing metrics from the start.

**Deliverables:** upload a sample video and see timestamped face-detection signals in the database and on a simple timeline.

**Exit criteria:** a 15-minute video processes end to end; a failed module does not crash the session; adding a new module takes under an hour.

## 6. Phase 2: Identity and scene analysis (Weeks 3-5)

**Objectives:** catch impersonation, proxy candidates and extra people or devices, which is where most real cheating shows up.

**Tasks**

- **Enrolment:** capture or upload a reference photo (ID or selfie) and compute the reference face embedding.
- **Face matching:** embedding model (ArcFace-family). Compare against the reference at regular intervals (for example every 5 seconds) and also against the candidate's own early-interview embedding to detect a mid-interview swap.
- **Liveness / anti-spoof:** pretrained anti-spoofing model to detect a photo or screen replay. Expect weak generalisation; log confidence and treat low scores as medium severity.
- **Face count:** multiple faces in frame, no face, face partially out of frame.
- **Object detection:** COCO-pretrained detector for phone, book, laptop, second monitor. Use temporal voting, for example flag only if detected in 3 of 5 consecutive samples.
- **Frame quality gate:** detect darkness, blur and occlusion so poor frames reduce confidence instead of producing false flags.
- Evidence clip generator: cut a short clip around each flagged moment.

**Deliverables:** identity, face-count and object signals with confidences; evidence clips.

**Exit criteria:** on your test set, face-swap and second-person scenarios are detected reliably, with a measured false-positive rate on honest recordings.

## 7. Phase 3: Live capture and browser events (Weeks 5-6)

**Objectives:** run the same analysis during a live interview.

**Tasks**

- Candidate capture page using getUserMedia: camera and mic permission flow, device check (lighting, face visible, audio level), consent screen.
- Streaming: record in short chunks (for example 2-5 seconds) and send over WebSocket; the server enqueues the same jobs used in upload mode.
- Resilience: chunk sequence numbers, reconnect and resume, buffering when the network drops, clear messaging to the candidate.
- Browser events: tab visibility change, window blur, paste, fullscreen exit, multiple monitors where detectable, virtual-camera device labels. Send these as signals with timestamps.
- Session lifecycle: scheduled, in progress, completed, processing, ready for review.
- Optional: lightweight client-side checks (face present, one face) to give the candidate instant feedback before the interview starts.

**Deliverables:** a candidate can complete a live interview on the platform and flags appear on the reviewer side within seconds to minutes.

**Exit criteria:** a 20-minute live session works on a typical laptop and home network; dropped connections recover without losing the session.

## 8. Phase 4: Gaze and audio analysis (Weeks 6-9)

**Objectives:** detect reading from another screen, prompting and extra voices.

**Gaze and head pose**

- MediaPipe Face Landmarker for iris landmarks and head pose.
- Estimate gaze direction relative to the screen; classify on-screen vs off-screen with simple rules plus a short per-session calibration at the start (look at the corners).
- Flag patterns, not glances: sustained off-screen gaze, repeated looks in the same direction, reading-like horizontal scanning.
- Keep thresholds conservative; thinking and neurodivergent candidates often look away.

**Audio**

- Voice activity detection (Silero VAD) to know when someone speaks.
- Diarization (pyannote) to count speakers; flag a second voice.
- Speaker verification (ECAPA-TDNN): enrol the candidate's voice in the first minutes and compare later segments.
- Whisper transcription (optional at this stage) to enable response-latency and speech-pattern signals later.
- Detect whispers and low-volume off-mic speech by volume and spectral features.

**Deliverables:** gaze, second-voice and voice-mismatch signals with confidence.

**Exit criteria:** simulated cheating (reading from a second screen, a person whispering prompts) is detected on test recordings, and honest recordings keep a low flag rate.

## 9. Phase 5: rPPG vitals integration (Weeks 9-11)

**Objectives:** reuse the face-vitals pipeline as a contextual signal.

**Tasks**

- Wrap the existing rPPG code as a worker consuming full-frame-rate face ROI frames.
- Run on sliding windows (30-60 seconds, 10-15 seconds stride) to produce HR, respiration rate, HRV (SDNN, RMSSD, pNN50) and stress index per window.
- **Signal quality index (SQI):** compute per window from signal-to-noise ratio, motion and lighting stability. Suppress or down-weight low-SQI windows. Talking and head movement lower quality a lot in interviews.
- **Baseline:** build the candidate's baseline from the first 2 minutes (introduction and small talk), using only high-SQI windows.
- **Deviation signals:** emit a deviation score (for example z-score against the baseline) only when SQI is adequate and the deviation is sustained.
- Keep blood pressure and SpO2 out of scope.
- Add a clear internal rule: vitals signals are never shown as a standalone flag.

**Deliverables:** per-window vitals with SQI, plus baseline-deviation context signals.

**Exit criteria:** on high-quality recordings the HR estimate agrees with a reference (pulse oximeter or ECG if available) within an acceptable error; low-quality windows are correctly suppressed.

## 10. Phase 6: Fusion, flags, dashboard and report (Weeks 11-13)

**Fusion engine (rules-based)**

- Input: all signals for a session ordered by time.
- Temporal smoothing: an event must persist or repeat before it becomes a flag (see thresholds in section 12).
- Severity tiers: Critical (face mismatch, second person, second voice), Medium (repeated off-screen gaze, phone detected, tab switches), Low/context (vitals deviation, response latency).
- Corroboration: combine overlapping signals in a time window; several independent signals raise confidence and severity.
- Integrity score: transparent weighted summary; always show the contributing flags.
- Every flag stores: type, start and end time, confidence, severity, contributing signals, evidence clip.

**Reviewer dashboard**

- Interview player with a flag timeline; click a flag to jump to the evidence.
- Filters by type and severity; per-flag actions: confirm, dismiss, comment. These reviewer decisions become labeled data for tuning.
- Signal graphs: gaze, speakers, vitals with SQI.

**Report**

- Downloadable PDF: summary, integrity score, flag timeline with thumbnails, methodology and limitations, quality notes.

**Exit criteria:** a reviewer can assess a session in a few minutes and understand why each flag was raised.

## 11. Data model (starting point)

- **candidates:** id, name, reference photo, reference embeddings, consent record
- **sessions:** id, candidate\_id, mode (live or upload), status, started\_at, ended\_at, video path
- **signals:** session\_id, ts\_ms, module, signal, value (json), confidence
- **flags:** session\_id, type, severity, start\_ms, end\_ms, confidence, contributing signal ids, evidence clip path
- **reviews:** flag\_id, reviewer\_id, decision (confirm/dismiss), comment, timestamp
- **configs:** versioned thresholds so results are reproducible

Use an index on (session\_id, ts\_ms). Consider TimescaleDB only if signal volume grows large.

## 12. Signal catalogue and starting thresholds

All values are starting points to be calibrated in Phase 7.

| Flag | Severity | Starting rule |
| --- | --- | --- |
| Face mismatch with reference | Critical | Similarity below threshold in 3 consecutive checks |
| Face changed mid-interview | Critical | Embedding drift versus early-interview baseline sustained |
| Multiple faces | Critical | Second face above confidence 0.7 for more than 2 seconds |
| No face visible | Medium | Absent for more than 5 seconds |
| Second voice | Critical | Second speaker detected for more than 2 seconds |
| Voice mismatch | Medium | Speaker verification below threshold on several segments |
| Phone or book detected | Medium | Present in 3 of 5 consecutive samples |
| Off-screen gaze | Medium | More than 3 seconds, repeated 4 or more times in 2 minutes |
| Tab switch / focus loss | Medium | Each event; escalate on repetition |
| Virtual camera or screen share | Medium | Detected by device label or browser state |
| Vitals deviation | Low/context | Beyond 2 SD of baseline for over 30 seconds with SQI above 0.6 |
| Liveness failure | Medium | Low liveness score sustained |

## 13. Test data and evaluation (starts in Phase 0, used in Phase 7)

**Dataset to build yourself** (no public dataset exists for interview cheating)

- 30-50 recordings of 10-20 minutes each
- Honest recordings: different people, cameras, lighting, skin tones, backgrounds, accents
- Simulated cheating: second person in the room, phone use, reading from a second screen, whispered prompts, another person taking over, photo or screen replay
- Label every event with start and end time

**Metrics**

- Per flag type: precision, recall, and false-positive rate per honest interview
- Time-to-flag in live mode
- Processing time per interview minute
- Vitals: HR error and SQI behaviour against a reference device, if available
- Fairness: results broken down by skin tone, lighting and camera quality

**Target:** very low false-positive rate on honest candidates is more important than high recall. Tune thresholds with that priority.

## 14. Phase 7: Calibration, evaluation and hardening (Weeks 13-15)

**Tasks**

- Run the full test set, compute metrics, tune thresholds and fusion weights.
- Fix the top failure modes (lighting, glasses, headscarves, low-end cameras, accents, noisy rooms).
- Load test: concurrent live sessions, queue backlog behaviour, GPU/CPU sizing.
- Security: encrypted storage, signed URLs for videos, role-based access for reviewers, audit log of who viewed what, retention jobs that delete data on schedule.
- Privacy: candidate data export and deletion flow.
- Observability: dashboards for worker latency, failure rates, queue depth.
- Pilot with a small number of real interviews with consent, reviewer-in-the-loop only.

**Exit criteria:** meets the false-positive target on the test set, passes the load test, and the pilot reviewers find the flags useful and understandable.

## 15. Phase 8: Optional advanced detection (after MVP)

- Deepfake and face-swap detection (treat as low confidence; generalisation is poor)
- Audio spoof and cloned-voice detection (AASIST-style models, likely needs fine-tuning)
- Liveness model fine-tuning on your own camera data
- Transcript-based signals: unusually fast, fluent or scripted answers, response latency after questions
- Learned fusion model once you have enough reviewer-labeled flags
- Third-party meeting support through recordings or screen capture, with the reduced signal set that implies

## 16. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| False accusations from noisy signals | Conservative thresholds, temporal smoothing, corroboration, human review, show evidence for every flag |
| Bias across skin tones, lighting and cameras | Test and report per-group metrics; expose confidence; quality gates |
| rPPG unreliable during talking and movement | SQI gating, baseline-deviation only, never a standalone flag |
| Legal exposure (consent, biometrics, automated hiring rules, emotion inference restrictions) | Explicit consent, retention limits, human decision-making, legal review before launch |
| Model license problems | Resolve in Phase 0; pick permissive models for anything you will sell |
| Compressed uploaded video ruins rPPG | Record at good bitrate in your own platform; use vitals only when SQI is adequate |
| Candidate network drops in live mode | Chunked upload with resume and buffering |
| Scope creep into deepfake and spoof detection | Keep them in Phase 8 until the MVP meets its targets |

## 17. MVP definition of done

- Upload and live modes both work end to end for 15-20 minute interviews
- Identity, face-count, object, gaze, audio and browser-event flags are produced with evidence clips
- Vitals appear as context with SQI and are never a standalone flag
- Reviewer dashboard and PDF report are usable
- Measured false-positive rate on honest recordings meets the agreed target
- Consent, retention and deletion flows are in place

## 18. Suggested immediate next steps

1. Finish Phase 0: signal catalogue, schema, consent text, license choices.
2. Start recording the test dataset in parallel, since it takes the longest to collect.
3. Build the upload-mode skeleton (Phase 1) and run MediaPipe face detection end to end.
4. Add identity and face-count modules, then review results on your first few recordings before building anything else.

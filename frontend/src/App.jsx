import { useCallback, useEffect, useRef, useState } from "react";
import fixWebmDuration from "fix-webm-duration";

const ANALYSIS_FRAME_MAX_WIDTH = 960;
const ANALYSIS_JPEG_QUALITY = 0.85;
const CALIBRATION_TARGETS = [0.1, 0.5, 0.9].flatMap((y) => [0.1, 0.5, 0.9].map((x) => ({ x, y })));
const NON_REVIEW_FLAG_TYPES = new Set([
  "low_light",
  "possible_blur",
  "camera_may_be_blocked",
  "face_near_frame_edge",
  "side_facing_view",
]);

async function request(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || payload.detail || "The request failed.");
  }
  return payload;
}

function formatTime(milliseconds) {
  const seconds = Math.max(0, Math.floor(milliseconds / 1000));
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

function captureVideoFrame(video) {
  if (!video?.videoWidth || !video?.videoHeight) return Promise.resolve(null);
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, ANALYSIS_FRAME_MAX_WIDTH / video.videoWidth);
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
  const context = canvas.getContext("2d");
  if (!context) return Promise.resolve(null);
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", ANALYSIS_JPEG_QUALITY));
}

function waitForVideoReady(videoRef) {
  return new Promise((resolve, reject) => {
    let attempts = 0;
    const check = () => {
      const video = videoRef.current;
      if (video?.readyState >= 2 && video.videoWidth > 0) {
        resolve(video);
        return;
      }
      if (attempts >= 100) {
        reject(new Error("The camera preview did not become ready for gaze calibration."));
        return;
      }
      attempts += 1;
      window.setTimeout(check, 100);
    };
    check();
  });
}

function average(values) {
  return values.reduce((total, value) => total + value, 0) / values.length;
}

function App() {
  const [sessions, setSessions] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [consent, setConsent] = useState(false);
  const [recordedBlob, setRecordedBlob] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [fixedPlayback, setFixedPlayback] = useState(null);
  const [liveStream, setLiveStream] = useState(null);
  const [cameraLoading, setCameraLoading] = useState(true);
  const [calibrating, setCalibrating] = useState(false);
  const [calibrationPointIndex, setCalibrationPointIndex] = useState(-1);
  const [liveCalibration, setLiveCalibration] = useState(null);
  const [selected, setSelected] = useState(null);
  const [workerReady, setWorkerReady] = useState(false);
  const [recording, setRecording] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [playbackPosition, setPlaybackPosition] = useState(0);
  const [playbackDuration, setPlaybackDuration] = useState(0);
  const [playbackPlaying, setPlaybackPlaying] = useState(false);
  const recorderRef = useRef(null);
  const videoRef = useRef(null);
  const liveStartedAtRef = useRef(0);
  const playbackFixControllerRef = useRef(null);

  useEffect(() => {
    let active = true;
    let stream;
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Camera access is not available in this browser.");
      setCameraLoading(false);
      return () => {
        active = false;
      };
    }
    navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      .then((cameraStream) => {
        stream = cameraStream;
        if (!active) {
          cameraStream.getTracks().forEach((track) => track.stop());
          return;
        }
        setLiveStream(cameraStream);
      })
      .catch((requestError) => {
        if (active) setError(`Camera access is required for the live preview: ${requestError.message}`);
      })
      .finally(() => {
        if (active) setCameraLoading(false);
      });
    return () => {
      active = false;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  useEffect(() => {
    if (!liveStream) return undefined;
    return () => liveStream.getTracks().forEach((track) => track.stop());
  }, [liveStream]);

  const refreshSessions = useCallback(async () => {
    const result = await request("/api/sessions");
    setSessions(result.sessions);
  }, []);

  const refreshSelected = useCallback(async (id) => {
    if (!id) {
      setSelected(null);
      return;
    }
    const result = await request(`/api/sessions/${id}`);
    setSelected(result.session);
  }, []);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        await refreshSessions();
        const health = await request("/api/health");
        if (active) setWorkerReady(health.analysis === "ready");
      } catch {
        if (active) setWorkerReady(false);
      }
    };
    load();
    const timer = window.setInterval(load, 5000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [refreshSessions]);

  useEffect(() => {
    if (!selectedId) return undefined;
    let active = true;
    const load = async () => {
      try {
        const result = await request(`/api/sessions/${selectedId}`);
        if (active) setSelected(result.session);
      } catch (requestError) {
        if (active) setError(requestError.message);
      }
    };
    load();
    const timer = window.setInterval(load, 2500);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [selectedId]);

  useEffect(() => {
    playbackFixControllerRef.current?.abort();
    playbackFixControllerRef.current = null;
    setPlaybackPosition(0);
    setPlaybackDuration(0);
    setPlaybackPlaying(false);
  }, [selectedId]);

  useEffect(() => {
    const sessionId = selected?.id;
    if (!recording || !sessionId) return undefined;
    const sendEvent = (event) => {
      const browserEvent = {
        event,
        timestampMs: Math.max(0, Date.now() - liveStartedAtRef.current),
      };
      setSelected((current) => current && current.id === sessionId
        ? { ...current, browserEvents: [...current.browserEvents, browserEvent] }
        : current);
      request(`/api/sessions/${sessionId}/events`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(browserEvent),
      }).catch((requestError) => setError(requestError.message));
    };
    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") sendEvent("tab_hidden");
    };
    const onBlur = () => sendEvent("window_blur");
    document.addEventListener("visibilitychange", onVisibilityChange);
    window.addEventListener("blur", onBlur);
    return () => {
      document.removeEventListener("visibilitychange", onVisibilityChange);
      window.removeEventListener("blur", onBlur);
    };
  }, [recording, selected?.id]);

  useEffect(() => {
    if (!recordedBlob) {
      setPreviewUrl("");
      return undefined;
    }
    const url = URL.createObjectURL(recordedBlob);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [recordedBlob]);

  useEffect(() => {
    if (!fixedPlayback) return undefined;
    return () => URL.revokeObjectURL(fixedPlayback.url);
  }, [fixedPlayback]);

  useEffect(() => {
    if (fixedPlayback && fixedPlayback.sessionId !== selected?.id) setFixedPlayback(null);
  }, [fixedPlayback, selected?.id]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.srcObject = (
        liveStream && !previewUrl && !selected?.videoAvailable
          ? liveStream
          : null
      );
    }
  }, [liveStream, previewUrl, selected?.videoAvailable]);

  useEffect(() => {
    const sessionId = selected?.id;
    if (!recording || !sessionId) return undefined;
    let active = true;
    let inFlight = false;
    let controller;
    const timer = window.setInterval(async () => {
      if (inFlight) return;
      const video = videoRef.current;
      const frame = captureVideoFrame(video);
      if (!frame) return;
      inFlight = true;
      try {
        const jpeg = await frame;
        if (!jpeg || !active) return;
        controller = new AbortController();
        const result = await request(`/api/sessions/${sessionId}/frame?timestampMs=${Math.max(0, Date.now() - liveStartedAtRef.current)}`, {
          method: "POST",
          headers: { "Content-Type": "image/jpeg" },
          body: jpeg,
          signal: controller.signal,
        });
        if (!active) return;
        setSelected((current) => {
          if (!current || current.id !== sessionId) return current;
          return { ...current, flags: result.flags };
        });
      } catch (requestError) {
        if (requestError.name !== "AbortError" && active) setError(requestError.message);
      } finally {
        inFlight = false;
      }
    }, 200);
    return () => {
      active = false;
      window.clearInterval(timer);
      controller?.abort();
    };
  }, [recording, selected?.id]);

  useEffect(() => {
    if (selectedId) refreshSelected(selectedId).catch((requestError) => setError(requestError.message));
    else setSelected(null);
  }, [selectedId, refreshSelected]);

  const createSession = async (calibration) => {
    const result = await request("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: "live",
        consent,
        ...(calibration ? { calibration } : {}),
      }),
    });
    setSelectedId(result.session.id);
    setSelected(result.session);
    await refreshSessions();
    return result.session;
  };

  const uploadRecording = async (sessionId, video, filename) => {
    const formData = new FormData();
    formData.append("video", video, filename);
    const result = await request(`/api/sessions/${sessionId}/video`, { method: "POST", body: formData });
    setSelected((current) => current?.id === sessionId ? result.session : current);
    await refreshSessions();
  };

  const beginGazeTest = async () => {
    setError("");
    setBusy(true);
    try {
      if (!liveStream) throw new Error("Allow camera access before starting the gaze test.");
      setLiveCalibration(null);
      setSelectedId(null);
      setSelected(null);
      setRecordedBlob(null);
      setCalibrating(true);
      await waitForVideoReady(videoRef);

      const calibration = [];
      for (const [index, target] of CALIBRATION_TARGETS.entries()) {
        setCalibrationPointIndex(index);
        await new Promise((resolve) => window.setTimeout(resolve, 600));
        const samples = [];
        for (let sampleIndex = 0; sampleIndex < 3; sampleIndex += 1) {
          const jpeg = await captureVideoFrame(videoRef.current);
          if (!jpeg) throw new Error("Could not capture a camera frame for gaze calibration.");
          const sample = await request("/api/calibration/sample", {
            method: "POST",
            headers: { "Content-Type": "image/jpeg" },
            body: jpeg,
          });
          if (sample.gazeFeatures?.length === 2 && sample.headPose?.length === 3) samples.push(sample);
          if (sampleIndex < 2) await new Promise((resolve) => window.setTimeout(resolve, 180));
        }
        if (samples.length < 2) {
          throw new Error("Both eyes were not detected reliably. Improve lighting, face the camera, and try again.");
        }
        const eyeAspectRatios = samples
          .map((sample) => sample.eyeAspectRatio)
          .filter(Number.isFinite);
        calibration.push({
          screenX: target.x,
          screenY: target.y,
          gazeFeatures: [
            average(samples.map((sample) => sample.gazeFeatures[0])),
            average(samples.map((sample) => sample.gazeFeatures[1])),
          ],
          headPose: [
            average(samples.map((sample) => sample.headPose[0])),
            average(samples.map((sample) => sample.headPose[1])),
            average(samples.map((sample) => sample.headPose[2])),
          ],
          eyeAspectRatio: eyeAspectRatios.length ? average(eyeAspectRatios) : null,
        });
      }

      setLiveCalibration(calibration);
    } catch (requestError) {
      setError(requestError.message || "The gaze calibration test could not be completed.");
    } finally {
      setCalibrating(false);
      setCalibrationPointIndex(-1);
      setBusy(false);
    }
  };

  const startLiveCapture = async () => {
    if (!consent || !liveCalibration) return;
    setError("");
    setBusy(true);
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      setSelectedId(null);
      setSelected(null);
      setRecordedBlob(null);
      setLiveStream(stream);
      await waitForVideoReady(videoRef);
      let session;
      try {
        session = await createSession(liveCalibration);
      } catch (requestError) {
        if (requestError.message.toLowerCase().includes("calibration")) {
          setLiveCalibration(null);
        }
        throw requestError;
      }
      liveStartedAtRef.current = Date.now();
      const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp8,opus")
        ? "video/webm;codecs=vp8,opus"
        : "video/webm";
      const recorder = new MediaRecorder(stream, { mimeType });
      const chunks = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size) chunks.push(event.data);
      };
      recorder.onerror = (event) => setError(event.error?.message || "The recording failed.");
      recorder.onstop = async () => {
        stream.getTracks().forEach((track) => track.stop());
        setLiveStream(null);
        setRecording(false);
        setBusy(true);
        try {
          const recordedBlob = new Blob(chunks, { type: mimeType });
          const durationMs = Math.max(0, Date.now() - liveStartedAtRef.current);
          const blob = await fixWebmDuration(recordedBlob, durationMs, { logger: false });
          setRecordedBlob(blob);
          await uploadRecording(session.id, blob, "live-interview.webm");
        } catch (requestError) {
          setError(requestError.message);
        } finally {
          setLiveCalibration(null);
          setBusy(false);
        }
      };
      recorderRef.current = recorder;
      recorder.start(1000);
      setRecording(true);
    } catch (requestError) {
      if (stream) stream.getTracks().forEach((track) => track.stop());
      setLiveStream(null);
      setError(requestError.message || "Camera and microphone access is required.");
    } finally {
      setBusy(false);
    }
  };

  const stopLiveCapture = () => {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
  };

  const togglePlayback = () => {
    const video = videoRef.current;
    if (!video) return;
    if (video.paused) {
      video.play().catch((playbackError) => setError(`Could not play this recording: ${playbackError.message}`));
    } else {
      video.pause();
    }
  };

  const seekPlayback = (event) => {
    const video = videoRef.current;
    const position = Number(event.target.value);
    if (!video || !Number.isFinite(position)) return;
    video.currentTime = position;
    setPlaybackPosition(position);
  };

  const fixLivePlaybackDuration = async (event) => {
    const video = event.currentTarget;
    if (Number.isFinite(video.duration)) setPlaybackDuration(video.duration);
    const session = selected;
    if (
      !session
      || session.mode !== "live"
      || !session.videoAvailable
      || session.durationMs <= 0
    ) return;

    if (fixedPlayback?.sessionId === session.id) {
      if (video.dataset.durationResumed !== fixedPlayback.url) {
        video.dataset.durationResumed = fixedPlayback.url;
        if (fixedPlayback.resumeAt > 0 && Number.isFinite(video.duration)) {
          video.currentTime = Math.min(fixedPlayback.resumeAt, video.duration);
        }
      }
      return;
    }
    if (video.currentSrc.startsWith("blob:")) return;

    const expectedDuration = session.durationMs / 1000;
    if (Number.isFinite(video.duration) && Math.abs(video.duration - expectedDuration) <= 0.5) return;

    const controller = new AbortController();
    playbackFixControllerRef.current?.abort();
    playbackFixControllerRef.current = controller;
    try {
      const response = await fetch(`/api/sessions/${session.id}/video`, { signal: controller.signal });
      if (!response.ok) throw new Error(`Video request failed (${response.status}).`);
      const recording = await response.blob();
      if (!recording.type.toLowerCase().includes("webm")) return;
      const fixedRecording = await fixWebmDuration(recording, session.durationMs, { logger: false });
      if (selectedId !== session.id || controller.signal.aborted) return;
      setFixedPlayback({
        sessionId: session.id,
        url: URL.createObjectURL(fixedRecording),
        resumeAt: video.currentTime,
      });
    } catch (requestError) {
      if (requestError.name !== "AbortError") {
        setError(`Could not repair video duration metadata: ${requestError.message}`);
      }
    } finally {
      if (playbackFixControllerRef.current === controller) playbackFixControllerRef.current = null;
    }
  };

  const selectSession = (id) => {
    setError("");
    setRecordedBlob(null);
    setLiveCalibration(null);
    setSelectedId(id);
  };

  const videoFlags = (selected?.flags || []).filter((flag) => !NON_REVIEW_FLAG_TYPES.has(flag.type));
  const fixedPlaybackUrl = fixedPlayback && fixedPlayback.sessionId === selected?.id ? fixedPlayback.url : "";
  const previewingCamera = Boolean(liveStream && !previewUrl && !selected?.videoAvailable);
  const liveSessions = sessions.filter((session) => session.mode === "live");
  const timelineEvents = videoFlags
    .map((flag) => ({ ...flag, kind: "flag", timestampMs: flag.startMs }))
    .sort((a, b) => a.timestampMs - b.timestampMs);

  const hasVideo = Boolean(previewingCamera || previewUrl || selected?.videoAvailable);

  return (
    <div className="app-layout">
      {calibrating && calibrationPointIndex >= 0 && (
        <div className="calibration-overlay" role="status" aria-live="polite">
          <span
            className="calibration-target"
            style={{
              left: `${CALIBRATION_TARGETS[calibrationPointIndex].x * 100}%`,
              top: `${CALIBRATION_TARGETS[calibrationPointIndex].y * 100}%`,
            }}
          />
          <span className="calibration-hint">
            Gaze calibration {calibrationPointIndex + 1} of 9 · Follow the dot with your eyes
            <br />
            Wear the glasses you will use in the interview.
          </span>
        </div>
      )}

      <aside className="session-sidebar">
        <a className="brand" href="#" aria-label="Interview Integrity home">
          <span className="brand-mark">ii</span>
          <span>INTERVIEW INTEGRITY</span>
        </a>
        <div className="sidebar-heading">
          <span>RECENT SESSIONS</span>
          <span className="session-count">{liveSessions.length}</span>
        </div>
        <div className="session-list">
          {liveSessions.length === 0 ? (
            <div className="empty-list">No sessions yet.</div>
          ) : liveSessions.map((session) => (
            <button
              className={`session-item ${selectedId === session.id ? "selected" : ""}`}
              type="button"
              key={session.id}
              onClick={() => selectSession(session.id)}
              disabled={recording || calibrating || busy}
            >
              <span className={`status-mark status-${session.status}`} />
              <span className="session-summary">
                <strong>{session.candidateName || "Live capture"}</strong>
                <span>{new Date(session.createdAt).toLocaleString()}</span>
              </span>
            </button>
          ))}
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <span className="page-title">LIVE CAPTURE</span>
          <div className="topbar-meta" title={workerReady ? "Analysis worker connected" : "Worker connecting"}>
            <span className={`service-dot ${workerReady ? "is-ready" : ""}`} />
            <span>{workerReady ? "Connected" : "Connecting"}</span>
          </div>
        </header>

        <section className="capture-area">
          <div className="capture-controls">
            {!recording && (
              <button className="secondary-button" type="button" onClick={beginGazeTest} disabled={!liveStream || !consent || busy}>
                {calibrating ? "Testing…" : "Begin test"}
              </button>
            )}
            {liveCalibration && !recording && (
              <span className="calibration-success" role="status">Follow-the-dot test successful</span>
            )}
            {!recording ? (
              <button className="primary-button" type="button" onClick={startLiveCapture} disabled={!consent || busy || !liveCalibration}>
                {busy ? "Starting…" : "Start capture"}
              </button>
            ) : (
              <button className="stop-button" type="button" onClick={stopLiveCapture}>Stop & save recording</button>
            )}
          </div>

          <ConsentCheckbox checked={consent} onChange={setConsent} />
          {error && <p className="error-message" role="alert">{error}</p>}

          <div className={`video-stage ${hasVideo ? "" : "video-stage-empty"}`}>
            {hasVideo ? (
              <video
                ref={videoRef}
                className="video-player"
                controls={false}
                autoPlay
                muted
                playsInline
                preload="metadata"
                onLoadedMetadata={fixLivePlaybackDuration}
                onDurationChange={(event) => {
                  if (Number.isFinite(event.currentTarget.duration)) setPlaybackDuration(event.currentTarget.duration);
                }}
                onTimeUpdate={(event) => setPlaybackPosition(event.currentTarget.currentTime)}
                onPlay={() => setPlaybackPlaying(true)}
                onPause={() => setPlaybackPlaying(false)}
                onEnded={() => setPlaybackPlaying(false)}
                onError={() => setError("Could not load the saved recording for playback.")}
                src={previewingCamera ? undefined : previewUrl || fixedPlaybackUrl || (selected?.videoAvailable ? `/api/sessions/${selected.id}/video` : undefined)}
              />
            ) : (
              <span className="video-placeholder" aria-live="polite">
                {cameraLoading ? "Requesting camera permission…" : "Camera preview unavailable"}
              </span>
            )}
          </div>

          {!previewingCamera && (previewUrl || selected?.videoAvailable) && (
            <div className="playback-controls" aria-label="Video playback controls">
              <button type="button" className="playback-toggle" onClick={togglePlayback} disabled={!playbackDuration}>
                {playbackPlaying ? "Pause" : "Play"}
              </button>
              <span className="playback-time">{formatTime(playbackPosition * 1000)}</span>
              <input
                className="playback-seek"
                type="range"
                min="0"
                max={playbackDuration || 1}
                step="0.1"
                value={Math.min(playbackPosition, playbackDuration || 0)}
                onChange={seekPlayback}
                disabled={!playbackDuration}
                aria-label="Seek video"
              />
              <span className="playback-time">{formatTime(playbackDuration * 1000)}</span>
            </div>
          )}

          {previewingCamera && <div className="live-status"><span className={`record-dot ${recording ? "pulsing" : ""}`} />{recording ? "Recording · live analysis" : calibrating ? "Follow the dot" : "Camera preview"}</div>}

          <section className="malpractice-log" aria-label="Malpractice log">
            <div className="timeline-heading"><span>FLAGGED EVENTS</span><span>{timelineEvents.length} EVENTS</span></div>
            {selected?.processingError && <p className="error-message">{selected.processingError}</p>}
            {timelineEvents.length === 0 ? (
              <div className="empty-signals">{recording && selected?.id === selectedId ? "Live analysis is running. Persistent review flags appear here when detected." : "No review flags have been detected yet."}</div>
            ) : (
              <div className="signal-list">
                {timelineEvents.map((event, index) => (
                  <div className="signal-row" key={`${event.kind}-${event.timestampMs}-${index}`}>
                    <span className="signal-time">{formatTime(event.timestampMs)}</span>
                    <span className={`signal-marker flag-marker severity-${event.severity}`} />
                    <span className="signal-copy">
                      <strong>{event.label}</strong>
                      <span>
                        {event.evidence.detectedObjects?.length > 0
                          ? `Objects: ${event.evidence.detectedObjects.map((object) => `${object.label} (${Math.round(object.confidence * 100)}%)`).join(", ")} · `
                          : ""}
                        {event.evidence.note} · {formatTime(event.durationMs)} sustained
                      </span>
                    </span>
                    <span className={`signal-badge flag-badge severity-${event.severity}`}>{event.severity} review</span>
                  </div>
                ))}
              </div>
            )}
            <p className="review-disclaimer">No integrity score or candidate verdict is generated. Pose and gaze estimates are approximate; object detections can be wrong or describe ordinary items and are not proof of misuse.</p>
          </section>
        </section>
      </main>
    </div>
  );
}

function ConsentCheckbox({ checked, onChange }) {
  return (
    <label className="consent-row">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span>Participant consent obtained</span>
    </label>
  );
}

export default App;

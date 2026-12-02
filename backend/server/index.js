import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import multer from "multer";
import { finalizeLiveCapture } from "./liveCapture.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DATA_DIR = path.resolve(ROOT, "..", "storage");
const UPLOAD_DIR = path.join(DATA_DIR, "uploads");
const SESSION_FILE = path.join(DATA_DIR, "sessions.json");
const PORT = Number(process.env.PORT || 3000);
const ANALYSIS_URL = process.env.ANALYSIS_URL || "http://127.0.0.1:8000";
const DIST_DIR = path.resolve(ROOT, "..", "frontend", "dist");
const MAX_UPLOAD_BYTES = 500 * 1024 * 1024;
const ALLOWED_EXTENSIONS = new Set([".mp4", ".webm", ".mov", ".mkv"]);
const app = express();
const sessions = new Map();
let persistQueue = Promise.resolve();
let interruptedSessionFound = false;

await fs.mkdir(UPLOAD_DIR, { recursive: true });
try {
  const savedSessions = JSON.parse(await fs.readFile(SESSION_FILE, "utf8"));
  for (const session of savedSessions) {
    if (session.status === "processing" || session.status === "in_progress") {
      session.status = "failed";
      session.processingError = session.mode === "live"
        ? "Live capture was interrupted by a server restart. Start a new session."
        : "Processing was interrupted by a server restart. Upload again to retry.";
      interruptedSessionFound = true;
    }
    sessions.set(session.id, session);
  }
} catch (error) {
  if (error.code !== "ENOENT") throw error;
}

const persistSessions = () => {
  const snapshot = JSON.stringify(
    [...sessions.values()].map(({ gazeCalibration, ...session }) => session),
    null,
    2,
  );
  persistQueue = persistQueue.catch(() => {}).then(() => fs.writeFile(SESSION_FILE, snapshot, "utf8"));
  return persistQueue;
};
if (interruptedSessionFound) await persistSessions();

const upload = multer({
  storage: multer.diskStorage({
    destination: (_request, _file, callback) => callback(null, UPLOAD_DIR),
    filename: (request, file, callback) => {
      const extension = path.extname(file.originalname).toLowerCase();
      callback(null, `${request.params.id}${extension}`);
    },
  }),
  limits: { fileSize: MAX_UPLOAD_BYTES, files: 1 },
  fileFilter: (_request, file, callback) => {
    const extension = path.extname(file.originalname).toLowerCase();
    if (!ALLOWED_EXTENSIONS.has(extension)) {
      callback(new Error("Use an MP4, WebM, MOV, or MKV video file."));
      return;
    }
    callback(null, true);
  },
});

app.use(express.json({ limit: "64kb" }));

app.get("/api/health", async (_request, response) => {
  try {
    const workerResponse = await fetch(`${ANALYSIS_URL}/health`, { signal: AbortSignal.timeout(2000) });
    response.json({ api: "ready", analysis: workerResponse.ok ? "ready" : "unavailable" });
  } catch {
    response.json({ api: "ready", analysis: "unavailable" });
  }
});

app.get("/api/sessions", (_request, response) => {
  const ordered = [...sessions.values()].sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  response.json({ sessions: ordered.map(toPublicSession) });
});

app.post("/api/calibration/sample", express.raw({ type: "image/jpeg", limit: "1mb" }), async (request, response, next) => {
  try {
    if (!Buffer.isBuffer(request.body) || request.body.length === 0) {
      response.status(400).json({ error: "Send a JPEG frame for gaze calibration." });
      return;
    }
    const workerResponse = await fetch(`${ANALYSIS_URL}/gaze-sample`, {
      method: "POST",
      headers: { "Content-Type": "image/jpeg" },
      body: request.body,
    });
    const result = await workerResponse.json().catch(() => ({}));
    if (!workerResponse.ok) {
      response.status(workerResponse.status).json({ error: result.detail || "The worker could not analyze the calibration frame." });
      return;
    }
    response.json(result);
  } catch (error) {
    next(error);
  }
});

app.post("/api/sessions", async (request, response, next) => {
  try {
    const { mode, candidateName = "", consent, calibration } = request.body || {};
    if (!["upload", "live"].includes(mode)) {
      response.status(400).json({ error: "Mode must be upload or live." });
      return;
    }
    if (consent !== true) {
      response.status(400).json({ error: "Participant consent is required before creating a session." });
      return;
    }
    if (typeof candidateName !== "string" || candidateName.length > 100) {
      response.status(400).json({ error: "Candidate label must be 100 characters or fewer." });
      return;
    }
    if (calibration !== undefined && (mode !== "live" || !Array.isArray(calibration))) {
      response.status(400).json({ error: "Gaze calibration is supported only for live sessions." });
      return;
    }
    const session = {
      id: crypto.randomUUID(),
      candidateName: candidateName.trim(),
      mode,
      status: mode === "live" ? "in_progress" : "awaiting_upload",
      createdAt: new Date().toISOString(),
      durationMs: 0,
      videoFileName: null,
      signals: [],
      flags: [],
      analysisComplete: true,
      analyzedUntilMs: 0,
      browserEvents: [],
      processingError: null,
    };
    if (calibration) {
      const workerResponse = await fetch(`${ANALYSIS_URL}/calibrate/${encodeURIComponent(session.id)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ points: calibration }),
      });
      const result = await workerResponse.json().catch(() => ({}));
      if (!workerResponse.ok) {
        response.status(workerResponse.status).json({ error: result.detail || "Gaze calibration could not be applied." });
        return;
      }
      session.gazeCalibration = result.calibration;
    }
    sessions.set(session.id, session);
    await persistSessions();
    response.status(201).json({ session: toPublicSession(session) });
  } catch (error) {
    next(error);
  }
});

app.get("/api/sessions/:id", (request, response) => {
  const session = sessions.get(request.params.id);
  if (!session) {
    response.status(404).json({ error: "Session not found." });
    return;
  }
  response.json({ session: toPublicSession(session) });
});

app.post("/api/sessions/:id/frame", express.raw({ type: "image/jpeg", limit: "1mb" }), async (request, response, next) => {
  try {
    const session = sessions.get(request.params.id);
    if (!session) {
      response.status(404).json({ error: "Session not found." });
      return;
    }
    if (session.mode !== "live" || session.status !== "in_progress") {
      response.status(409).json({ error: "Live frame analysis is only available during an active live session." });
      return;
    }
    if (!Buffer.isBuffer(request.body) || request.body.length === 0) {
      response.status(400).json({ error: "Send a JPEG frame in the request body." });
      return;
    }
    const timestampMs = Number(request.query.timestampMs);
    if (!Number.isSafeInteger(timestampMs) || timestampMs < 0) {
      response.status(400).json({ error: "Frame timestamp must be a non-negative integer." });
      return;
    }

    const workerResponse = await fetch(
      `${ANALYSIS_URL}/analyze-frame/${encodeURIComponent(session.id)}?timestampMs=${timestampMs}`,
      {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: request.body,
      },
    );
    const result = await workerResponse.json().catch(() => ({}));
    if (!workerResponse.ok) {
      response.status(workerResponse.status).json({ error: result.detail || "The analysis worker rejected this frame." });
      return;
    }

    const existingFlags = new Set(session.flags.map((flag) => `${flag.type}:${flag.startMs}`));
    session.flags = result.flags;
    session.durationMs = Math.max(session.durationMs || 0, timestampMs);
    session.analyzedUntilMs = timestampMs;
    const newFlagFound = session.flags.some((flag) => !existingFlags.has(`${flag.type}:${flag.startMs}`));
    if (result.signal || newFlagFound) await persistSessions();
    response.json({ flags: session.flags });
  } catch (error) {
    next(error);
  }
});

app.post("/api/sessions/:id/events", async (request, response, next) => {
  try {
    const session = sessions.get(request.params.id);
    if (!session) {
      response.status(404).json({ error: "Session not found." });
      return;
    }
    const { event, timestampMs } = request.body || {};
    if (session.mode !== "live" || !["tab_hidden", "window_blur"].includes(event)) {
      response.status(400).json({ error: "Unsupported browser context event." });
      return;
    }
    if (!Number.isFinite(timestampMs) || timestampMs < 0) {
      response.status(400).json({ error: "Event timestamp must be a non-negative number." });
      return;
    }
    session.browserEvents.push({ event, timestampMs: Math.round(timestampMs) });
    await persistSessions();
    response.status(201).json({ event: session.browserEvents.at(-1) });
  } catch (error) {
    next(error);
  }
});

app.post("/api/sessions/:id/video", (request, response, next) => {
  const session = sessions.get(request.params.id);
  if (!session) {
    response.status(404).json({ error: "Session not found." });
    return;
  }
  if (!["awaiting_upload", "in_progress", "failed"].includes(session.status)) {
    response.status(409).json({ error: "This session is already processing or complete." });
    return;
  }
  upload.single("video")(request, response, async (uploadError) => {
    if (uploadError) {
      next(uploadError);
      return;
    }
    if (!request.file) {
      response.status(400).json({ error: "Attach a video using the video field." });
      return;
    }
    const isLiveCapture = session.mode === "live";
    session.processingError = null;
    try {
      if (isLiveCapture) {
        finalizeLiveCapture(session, request.file.filename);
        await persistSessions();
        try {
          const workerResponse = await fetch(`${ANALYSIS_URL}/finalize-live/${session.id}`, { method: "POST" });
          if (!workerResponse.ok) {
            throw new Error(`The analysis worker returned ${workerResponse.status}.`);
          }
        } catch (error) {
          console.error(`Could not clear live analysis state for session ${session.id}:`, error);
        }
        response.status(200).json({ session: toPublicSession(session) });
        return;
      }
      session.videoFileName = request.file.filename;
      session.status = "processing";
      session.signals = [];
      session.flags = [];
      await persistSessions();
      response.status(202).json({ session: toPublicSession(session) });
      processVideo(session.id, request.file.filename);
    } catch (error) {
      next(error);
    }
  });
});

app.get("/api/sessions/:id/video", async (request, response, next) => {
  const session = sessions.get(request.params.id);
  if (!session?.videoFileName) {
    response.status(404).json({ error: "Video not found." });
    return;
  }
  const videoPath = path.join(UPLOAD_DIR, session.videoFileName);
  try {
    await fs.access(videoPath);
    response.sendFile(videoPath);
  } catch (error) {
    if (error.code === "ENOENT") {
      response.status(404).json({ error: "Video file is missing." });
      return;
    }
    next(error);
  }
});

app.use(express.static(DIST_DIR));
app.get(/.*/, async (_request, response, next) => {
  try {
    await fs.access(path.join(DIST_DIR, "index.html"));
    response.sendFile(path.join(DIST_DIR, "index.html"));
  } catch (error) {
    if (error.code === "ENOENT") {
      response.status(404).send("Build the React application with npm run build.");
      return;
    }
    next(error);
  }
});

async function processVideo(sessionId, filename) {
  const session = sessions.get(sessionId);
  if (!session) return;
  try {
    const workerResponse = await fetch(`${ANALYSIS_URL}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename, calibration: session.gazeCalibration || null }),
    });
    const result = await workerResponse.json().catch(() => ({}));
    if (!workerResponse.ok) throw new Error(result.detail || "The analysis worker could not process the video.");
    session.durationMs = result.durationMs;
    session.signals = result.signals;
    session.flags = result.flags || [];
    session.analysisComplete = result.analysisComplete !== false;
    session.analyzedUntilMs = result.analyzedUntilMs || result.durationMs;
    session.status = "ready";
    session.processingError = null;
  } catch (error) {
    session.status = "failed";
    session.processingError = error.message || "Video processing failed.";
    session.flags = [];
  }
  try {
    await persistSessions();
  } catch (error) {
    console.error("Could not save processed session:", error);
  }
}

function toPublicSession(session) {
  const { videoFileName, gazeCalibration, ...publicSession } = session;
  return {
    ...publicSession,
    flags: publicSession.flags || [],
    analysisComplete: publicSession.analysisComplete !== false,
    videoAvailable: Boolean(videoFileName),
  };
}

app.use((error, _request, response, _next) => {
  const status = error instanceof multer.MulterError
    ? error.code === "LIMIT_FILE_SIZE" ? 413 : 400
    : 500;
  const message = status === 500 ? "An unexpected server error occurred." : error.message;
  if (status === 500) console.error(error);
  response.status(status).json({ error: message });
});

app.listen(PORT, "127.0.0.1", () => {
  console.log(`Interview Integrity API listening on http://127.0.0.1:${PORT}`);
});

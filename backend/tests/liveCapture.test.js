import assert from "node:assert/strict";
import test from "node:test";
import { finalizeLiveCapture } from "../server/liveCapture.js";

test("finalizing a live capture preserves live flags and discards frame samples", () => {
  const flags = [{ type: "gaze_down", startMs: 1200, endMs: 3200 }];
  const session = {
    status: "in_progress",
    durationMs: 3400,
    signals: [{ timestampMs: 1000 }],
    flags,
  };

  finalizeLiveCapture(session, "live-session.webm");

  assert.equal(session.status, "ready");
  assert.equal(session.videoFileName, "live-session.webm");
  assert.equal(session.analysisComplete, true);
  assert.equal(session.analyzedUntilMs, 3400);
  assert.deepEqual(session.signals, []);
  assert.equal(session.flags, flags);
});

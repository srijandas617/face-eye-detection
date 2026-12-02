export function finalizeLiveCapture(session, videoFileName) {
  session.videoFileName = videoFileName;
  session.status = "ready";
  session.processingError = null;
  session.signals = [];
  session.analysisComplete = true;
  session.analyzedUntilMs = session.durationMs;
}

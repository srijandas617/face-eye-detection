"""Print head pose and available eye-look blendshapes from the webcam.

Run with ``python -m tools.pose_debug`` and press ``q`` to quit.
"""

import cv2

from analysis.app import LANDMARK_DETECTOR, _face_landmark_features


def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Could not open the default webcam.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            result = LANDMARK_DETECTOR.detect(frame)
            text = "no face"
            if result.face_landmarks:
                matrix = (
                    result.facial_transformation_matrixes[0]
                    if result.facial_transformation_matrixes
                    else None
                )
                features = _face_landmark_features(
                    result.face_landmarks[0],
                    frame.shape[1],
                    frame.shape[0],
                    matrix,
                )
                pose = features["head_pose"] or (None, None, None)
                formatted_pose = [
                    f"{angle:.1f}" if angle is not None else "n/a"
                    for angle in pose
                ]
                text = (
                    f"yaw={formatted_pose[0]} "
                    f"pitch={formatted_pose[1]} "
                    f"roll={formatted_pose[2]}"
                )

                blendshapes = getattr(result, "face_blendshapes", None)
                if blendshapes:
                    scores = {
                        category.category_name: category.score
                        for category in blendshapes[0]
                    }
                    eye_scores = {
                        name: round(score, 2)
                        for name, score in scores.items()
                        if name.startswith("eyeLook")
                    }
                    if eye_scores:
                        print(eye_scores)

            cv2.putText(
                frame,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow("pose_debug", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

# Third-party model notices

## Model inventory

The project files confirm the local model assets and their use. License or weights terms are marked `to verify` when they cannot be established from the records in this repository. A software-package license does not by itself establish the license for a separately downloaded model asset.

| Model asset | Source | License | Weights/data terms | Used for |
|---|---|---|---|---|
| `face_landmarker.task` | MediaPipe model storage | to verify (the accuracy guide lists Apache-2.0 for MediaPipe; verify applicability to the model asset) | to verify | Face landmarks, blendshapes and head pose |
| `efficientdet_lite0.tflite` | MediaPipe model storage | to verify | to verify | Object detections and person count |
| `face_detection_yunet.onnx` | OpenCV Zoo | MIT (recorded below) | MIT (upstream notice recorded below) | YuNet face count and partial-face evidence |
| OpenCV Haar cascades | OpenCV distribution | to verify | to verify | Legacy face-state boxes when `FACE_STATE_SOURCE=legacy` |
| Optional deep-gaze model | Not installed | to verify before adoption | to verify before adoption | Not currently used |

## YuNet face detector

- Local file: `backend/analysis/models/face_detection_yunet.onnx`
- Upstream: [OpenCV Zoo YuNet model](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- Upstream file: `face_detection_yunet_2023mar.onnx`
- License: MIT
- Copyright: Copyright (c) 2020 Shiqi Yu

The upstream YuNet model directory states that its files are licensed under
the MIT License. The model was downloaded from the OpenCV Zoo repository.

```text
MIT License

Copyright (c) 2020 Shiqi Yu <shiqi.yu@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

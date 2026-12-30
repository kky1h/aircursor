# Third-party components

- The [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
  uses the [float16 model bundle](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)
  in `assets/hand_landmarker.task`. The MediaPipe library ships with an
  [Apache 2.0 license and additional notices](docs/MediaPipe-LICENSE.txt).
- The WebXR generic hands are copyright 2019 Amazon. The [mesh source](assets/webxr/README.md)
  and [MIT license](assets/webxr/LICENSE.md) accompany both models.
- The Windows build contains Python, PySide6/Qt, NumPy, OpenCV, MediaPipe and
  supporting libraries. The portable ZIP includes notices from the installed
  packages under `licenses` and the WebXR license under `_internal/assets/webxr`.

## MediaPipe Tasks privacy

MediaPipe's bundled notice says images are processed locally and are not sent
to Google. It also describes performance and usage metrics that MediaPipe
Tasks sends to Google. See the [Google privacy policy](https://policies.google.com/privacy)
and `licenses/mediapipe/licenses/NOTICE` in the portable build.

# yolo-stream-detect

Real-time YOLO object detection microservice for a live camera stream, built
with [Ultralytics](https://github.com/ultralytics/ultralytics) + FastAPI.
Targets running standalone on a Mac mini, with an eye toward on-device
deployment (exported ONNX/CoreML) for phones later.

## Run

```bash
uv run yolo-stream-detect
```

Then open http://localhost:8000 for the annotated MJPEG stream, or connect
to `ws://localhost:8000/ws/detections` for structured detection JSON:

```json
{"timestamp": 1731600000.0, "detections": [{"label": "person", "confidence": 0.91, "box": [12.0, 34.0, 200.0, 400.0]}]}
```

## Configuration

Copy `.env.example` to `.env` and adjust as needed:

| Var | Default | Meaning |
|---|---|---|
| `YSD_CAMERA_INDEX` | `0` | OpenCV camera index |
| `YSD_WEIGHTS` | `yolo11n.pt` | Ultralytics weights (swap for `yolov10n.pt`, etc.) |
| `YSD_CONFIDENCE` | `0.4` | Detection confidence threshold |
| `YSD_DEVICE` | `auto` | `auto` \| `cpu` \| `mps` \| `cuda` |
| `YSD_JPEG_QUALITY` | `80` | MJPEG frame quality |
| `YSD_HOST` / `YSD_PORT` | `0.0.0.0` / `8000` | Bind address |

Weights download automatically on first run via Ultralytics.

## Endpoints

- `GET /` — minimal HTML viewer
- `GET /stream` — MJPEG annotated video stream
- `GET /ws/detections` — WebSocket, pushes latest detections every 100ms
- `GET /health` — liveness check

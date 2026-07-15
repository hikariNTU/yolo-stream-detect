import asyncio
import time
from collections.abc import AsyncIterator

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse

from yolo_stream_detect.camera import Camera
from yolo_stream_detect.config import settings
from yolo_stream_detect.detector import Detector

app = FastAPI(title="yolo-stream-detect")

camera: Camera | None = None
detector: Detector | None = None
_latest_detections: list[dict] = []


@app.on_event("startup")
def on_startup() -> None:
    global camera, detector
    camera = Camera(settings.camera_index).start()
    detector = Detector(settings.weights, settings.confidence, settings.device)


@app.on_event("shutdown")
def on_shutdown() -> None:
    if camera is not None:
        camera.stop()


def _mjpeg_frames() -> AsyncIterator[bytes]:
    async def generator() -> AsyncIterator[bytes]:
        global _latest_detections
        while True:
            frame = camera.read() if camera else None
            if frame is None:
                await asyncio.sleep(0.01)
                continue

            annotated, detections = detector.infer(frame)
            _latest_detections = [d.to_dict() for d in detections]

            ok, buf = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality]
            )
            if not ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
            await asyncio.sleep(0)

    return generator()


@app.get("/stream")
def stream() -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_frames(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.websocket("/ws/detections")
async def ws_detections(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(
                {"timestamp": time.time(), "detections": _latest_detections}
            )
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """
    <html>
      <body style="margin:0;background:#111;color:#eee;font-family:sans-serif">
        <h3 style="padding:8px">yolo-stream-detect</h3>
        <img src="/stream" style="max-width:100%" />
      </body>
    </html>
    """


def run() -> None:
    import uvicorn

    uvicorn.run(
        "yolo_stream_detect.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    run()

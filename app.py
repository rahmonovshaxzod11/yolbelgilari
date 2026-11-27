"""
Real vaqt: yo'l belgilari + piyodalar.
Brauzer kamerasi -> WebSocket -> YOLO -> brauzerda chizish.

Ishga tushirish:  python app.py
Telefonda kamera faqat HTTPS bilan ishlaydi (README / javobdagi 2-usulga qarang).
"""
import asyncio
import json
import os

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from ultralytics import YOLO

SIGNS_PATH = "signs.pt"      # train.py natijasi
PERSON_PATH = "yolo11n.pt"   # COCO: 'person' klassi (avtomatik yuklanadi)
IMGSZ = 640

if not os.path.exists(SIGNS_PATH):
    raise SystemExit("signs.pt topilmadi. Avval `python train.py` ni ishga tushiring.")

device = 0 if torch.cuda.is_available() else "cpu"
half = device != "cpu"
signs = YOLO(SIGNS_PATH)
person = YOLO(PERSON_PATH)

_warm = np.zeros((384, 640, 3), np.uint8)
for m in (signs, person):
    m.predict(_warm, device=device, verbose=False)
print("Qurilma:", "GPU" if half else "CPU", "| Belgi sinflari:", len(signs.names))

app = FastAPI()
lock = asyncio.Lock()


def detect(frame, conf):
    out = []
    kw = dict(conf=conf, imgsz=IMGSZ, device=device, half=half, verbose=False)
    for model, kind, classes in ((signs, "sign", None), (person, "person", [0])):
        r = model.predict(frame, classes=classes, **kw)[0]
        for b in r.boxes:
            x1, y1, x2, y2 = (round(v, 1) for v in b.xyxy[0].tolist())
            label = "Piyoda" if kind == "person" else model.names[int(b.cls)]
            out.append({"b": [x1, y1, x2, y2], "l": label,
                        "c": round(float(b.conf), 2), "k": kind})
    return out


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    conf = 0.4
    try:
        while True:
            msg = await sock.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                conf = float(json.loads(msg["text"]).get("conf", conf))
                continue
            frame = cv2.imdecode(np.frombuffer(msg["bytes"], np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            async with lock:
                t = asyncio.get_running_loop().time()
                dets = await asyncio.to_thread(detect, frame, conf)
                ms = int((asyncio.get_running_loop().time() - t) * 1000)
            await sock.send_text(json.dumps({"w": w, "h": h, "ms": ms, "d": dets}))
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    https = os.path.exists("cert.pem") and os.path.exists("key.pem")
    print("Manzil:", "https" if https else "http", "://<kompyuter-IP>:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000,
                ssl_certfile="cert.pem" if https else None,
                ssl_keyfile="key.pem" if https else None)
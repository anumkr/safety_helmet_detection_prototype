import cv2
import numpy as np
import os
import tempfile
import traceback
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import onnxruntime as ort

application = FastAPI()

application.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@application.get("/")
def read_root():
    return {"message": "Backend is running!"}


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

person_model_path = os.path.join(BASE_DIR, "yolov8n.onnx")
helmet_model_path = os.path.join(BASE_DIR, "best.onnx")

if not os.path.exists(person_model_path):
    raise RuntimeError("Missing yolov8n.onnx in project directory")

if not os.path.exists(helmet_model_path):
    raise RuntimeError("Missing best.onnx in project directory")

person_session = ort.InferenceSession(
    person_model_path,
    providers=["CPUExecutionProvider"]
)

helmet_session = ort.InferenceSession(
    helmet_model_path,
    providers=["CPUExecutionProvider"]
)


def preprocess_frame_square(frame, imgsz=640):
    h, w = frame.shape[:2]
    r = min(imgsz / h, imgsz / w)

    nh, nw = int(h * r), int(w * r)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized

    img = canvas[:, :, ::-1].astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, 0)

    return img, r, left, top

def restore_coords(box, scale, left, top):
    x1, y1, x2, y2 = box
    return [
        (x1 - left) / scale,
        (y1 - top) / scale,
        (x2 - left) / scale,
        (y2 - top) / scale
    ]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

def nms(dets, iou_thres=0.5):
    dets = sorted(dets, key=lambda d: d["conf"], reverse=True)
    kept = []

    while dets:
        best = dets.pop(0)
        kept.append(best)
        dets = [d for d in dets if iou(best["box"], d["box"]) < iou_thres]

    return kept


def postprocess_yolov8(outputs, conf_thres=0.1):
    preds = outputs[0]

    if preds.shape[0] == 1 and preds.shape[1] == 84:
        preds = np.transpose(preds, (0, 2, 1))

    preds = np.squeeze(preds)

    results = []
    for row in preds:
        x, y, w, h = row[:4]
        obj = row[4]
        cls_scores = row[5:]

        cls_id = int(np.argmax(cls_scores))
        conf = float(obj * cls_scores[cls_id])

        if conf >= conf_thres:
            results.append({
                "box": [x - w / 2, y - h / 2, x + w / 2, y + h / 2],
                "cls": cls_id,
                "conf": conf
            })

    return nms(results)

def postprocess_binary(outputs, conf_thres=0.01):
    preds = outputs[0]

    if preds.shape[0] == 1 and preds.shape[1] == 6:
        preds = np.transpose(preds, (0, 2, 1))

    preds = np.squeeze(preds)

    results = []
    for row in preds:
        x, y, w, h = row[:4]
        cls_scores = row[4:]
        cls_id = int(np.argmax(cls_scores))
        conf = float(cls_scores[cls_id])

        if conf >= conf_thres:
            results.append({
                "box": [x - w / 2, y - h / 2, x + w / 2, y + h / 2],
                "cls": cls_id,
                "conf": conf
            })

    return nms(results)

@application.post("/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    conf_person: float = 0.1,
    conf_helmet: float = 0.01,
    iou_link: float = 0.2
):
    tmp_path = None

    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)

        with open(tmp_path, "wb") as f:
            f.write(await file.read())

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video")

        total_frames = 0
        total_persons = 0
        with_helmet = 0
        without_helmet = 0
        violations = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            total_frames += 1
            frame_violations = 0

            inp_p, sp, lp, tp = preprocess_frame_square(frame, 640)
            inp_h, sh, lh, th = preprocess_frame_square(frame, 416)

            p_out = person_session.run(
                None, {person_session.get_inputs()[0].name: inp_p}
            )
            h_out = helmet_session.run(
                None, {helmet_session.get_inputs()[0].name: inp_h}
            )

            persons = postprocess_yolov8(p_out, conf_person)
            helmets = postprocess_binary(h_out, conf_helmet)

            person_boxes = [restore_coords(p["box"], sp, lp, tp) for p in persons]
            helmet_boxes = [restore_coords(h["box"], sh, lh, th) for h in helmets]

            total_persons += len(person_boxes)

            for pb in person_boxes:
                if any(iou(pb, hb) >= iou_link for hb in helmet_boxes):
                    with_helmet += 1
                else:
                    without_helmet += 1
                    frame_violations += 1

            if frame_violations > 0:
                violations.append({
                    "frame": total_frames,
                    "count": frame_violations
                })

        cap.release()

        compliance = (with_helmet / total_persons) * 100 if total_persons else 0

        return JSONResponse({
            "frames_processed": total_frames,
            "persons_detected": total_persons,
            "wearing_helmet": with_helmet,
            "not_wearing_helmet": without_helmet,
            "compliance_percent": round(compliance, 2),
            "violations": violations[:50]
        })

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:application",
        host="127.0.0.1",
        port=8000,
        reload=True
    )

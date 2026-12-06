import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

app = FastAPI(title="SENTINEL-AI | Intelligent CCTV Video Analysis System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load lightweight YOLOv8 nano model (auto-downloads on first run/build)
model = YOLO("yolov8n.pt")

PERSON_CLASSES = {"person"}
VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def compute_sha256(file_path: str) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


@app.get("/")
async def serve_homepage():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health_check():
    return {"status": "online", "model": "YOLOv8n + OpenCV Frame-Diff", "ready": True}


@app.post("/api/analyze")
async def analyze_cctv_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No video file provided.")

    suffix = Path(file.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        file_hash = compute_sha256(tmp_path)
        file_size_mb = round(len(content) / (1024 * 1024), 2)

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Unable to decode uploaded video stream.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = round(total_frames / fps, 2) if fps > 0 else 0.0

        # Sample 2 frames per second for fast, accurate timeline indexing
        sample_stride = max(1, int(round(fps / 2)))
        prev_gray = None

        timeline: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []
        class_counts: Dict[str, int] = {}

        peak_motion = 0.0
        max_persons_frame = 0
        max_vehicles_frame = 0
        zone_alerts = 0
        frames_analyzed = 0

        # Define central Restricted Intrusion Zone (normalized 0..1)
        zone = {"x1": 0.30, "y1": 0.35, "x2": 0.70, "y2": 0.85}

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % sample_stride == 0:
                timestamp = round(frame_idx / fps, 2)
                frames_analyzed += 1

                # 1. OpenCV Frame-Differencing Motion Analysis
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (15, 15), 0)
                motion_intensity = 0.0
                if prev_gray is not None:
                    diff = cv2.absdiff(prev_gray, gray)
                    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                    changed_pixels = np.count_nonzero(thresh)
                    motion_intensity = round((changed_pixels / thresh.size) * 100.0, 2)
                prev_gray = gray
                peak_motion = max(peak_motion, motion_intensity)

                # 2. YOLOv8 Object Detection
                results = model.predict(frame, conf=0.35, verbose=False)[0]
                detections = []
                persons_in_frame = 0
                vehicles_in_frame = 0

                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    label = model.names[cls_id]
                    conf = round(float(box.conf[0]), 3)
                    x1, y1, x2, y2 = box.xyxyn[0].tolist()

                    category = (
                        "person"
                        if label in PERSON_CLASSES
                        else "vehicle"
                        if label in VEHICLE_CLASSES
                        else "object"
                    )
                    if category == "person":
                        persons_in_frame += 1
                    elif category == "vehicle":
                        vehicles_in_frame += 1

                    class_counts[label] = class_counts.get(label, 0) + 1

                    # Check Restricted Zone overlap via bounding box center
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    in_zone = zone["x1"] <= cx <= zone["x2"] and zone["y1"] <= cy <= zone["y2"]

                    detections.append(
                        {
                            "label": label,
                            "category": category,
                            "confidence": conf,
                            "bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
                            "in_zone": in_zone,
                        }
                    )

                    if in_zone and category in {"person", "vehicle"}:
                        zone_alerts += 1
                        events.append(
                            {
                                "timestamp": timestamp,
                                "type": "ZONE INTRUSION",
                                "category": category,
                                "detail": f"{label.upper()} entered Restricted Sector ({int(conf*100)}% conf)",
                                "motion": motion_intensity,
                            }
                        )

                if motion_intensity >= 12.0:
                    events.append(
                        {
                            "timestamp": timestamp,
                            "type": "HIGH MOTION",
                            "category": "motion",
                            "detail": f"Rapid pixel displacement spike ({motion_intensity}% frame delta)",
                            "motion": motion_intensity,
                        }
                    )

                max_persons_frame = max(max_persons_frame, persons_in_frame)
                max_vehicles_frame = max(max_vehicles_frame, vehicles_in_frame)

                timeline.append(
                    {
                        "timestamp": timestamp,
                        "motion": motion_intensity,
                        "persons": persons_in_frame,
                        "vehicles": vehicles_in_frame,
                        "detections": detections,
                    }
                )

            frame_idx += 1

        cap.release()

        return {
            "metadata": {
                "filename": file.filename,
                "sha256": file_hash,
                "size_mb": file_size_mb,
                "resolution": f"{width}x{height}",
                "fps": round(fps, 2),
                "duration_sec": duration_sec,
                "frames_analyzed": frames_analyzed,
            },
            "kpis": {
                "frames_analyzed": frames_analyzed,
                "peak_motion": peak_motion,
                "peak_persons": max_persons_frame,
                "peak_vehicles": max_vehicles_frame,
                "zone_alerts": zone_alerts,
            },
            "zone": zone,
            "class_counts": class_counts,
            "timeline": timeline,
            "events": events[:250],
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
import time
import cv2
import numpy as np
from ultralytics import YOLO
import insightface
from collections import Counter

class DualDetector:
    def __init__(self):
        print("Khởi tạo Dual Detection (Face + Object)")
        self.face_model = insightface.app.FaceAnalysis(name="buffalo_l")
        self.face_model.prepare(ctx_id=0)
        self.yolo_model = YOLO("yolov8n.pt")
        self.last_fps_time = time.time()
        self.frame_count = 0
        self.fps = 0.0
        print("Models InsightFace + YOLOv8 sẵn sàng")

    def detect(self, frame):
        results = []

        # --- Nhận diện khuôn mặt ---
        faces = self.face_model.get(frame)
        for f in faces:
            x1, y1, x2, y2 = map(int, f.bbox)
            label = f"Face {f.det_score:.2f}"
            results.append((x1, y1, x2, y2, label, "face", (0, 255, 0)))

        # --- Nhận diện vật thể ---
        res = self.yolo_model(frame, verbose=False)[0]
        for box in res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            name = res.names[int(box.cls[0])]
            conf = float(box.conf[0])
            label = f"{name} {conf:.2f}"
            results.append((x1, y1, x2, y2, label, name, (0, 0, 255)))

        # --- Cập nhật FPS ---
        self.frame_count += 1
        if self.frame_count % 10 == 0:
            now = time.time()
            self.fps = 10 / (now - self.last_fps_time)
            self.last_fps_time = now

        return results

    def draw(self, frame, results):
        for (x1, y1, x2, y2, label, cls, color) in results:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        # Hiển thị FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
        return frame

    def summary(self, results):
        """Tạo thống kê nhanh"""
        classes = [cls for *_, cls, _ in results]
        counts = Counter(classes)
        return {
            "total": len(results),
            "faces": counts.get("face", 0),
            "objects": len(results) - counts.get("face", 0),
            "top5": counts.most_common(5),
            "fps": round(self.fps, 2)
        }

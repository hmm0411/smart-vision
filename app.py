from flask import Flask, render_template, Response, jsonify
import cv2
from camera_csi import open_csi_camera
from detection_dual import DualDetector
import threading
import time

app = Flask(__name__)

cap = open_csi_camera()
detector = DualDetector()
stats = {}

@app.route('/')
def index():
    return render_template('index.html')

def gen_frames():
    global stats
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        results = detector.detect(frame)
        annotated = detector.draw(frame, results)
        stats = detector.summary(results)
        ret2, buffer = cv2.imencode('.jpg', annotated)
        if not ret2:
            continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stats')
def get_stats():
    return jsonify(stats)

if __name__ == '__main__':
    print("Mở dashboard tại: http://<JETSON_IP>:5000")
    app.run(host='0.0.0.0', port=5000)

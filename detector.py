from ultralytics import YOLO
import os

model_path = "runs/detect/fruit_model/weights/best.pt"

if os.path.exists(model_path):
    model = YOLO(model_path)
else:
    model = YOLO("yolov8n.pt")

def detect_objects(frame):
    results = model(frame)

    counts = {}

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            counts[label] = counts.get(label, 0) + 1

    annotated = results[0].plot()

    return annotated, counts
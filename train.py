from ultralytics import YOLO

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")   # lightweight model (fast for CPU)

# Train the model on your fruit dataset
model.train(
    data="dataset/dataset.yaml",  # path to dataset config
    epochs=10,                   # you can reduce to 5 for faster run
    imgsz=416,                  # image size
    batch=4,                    # small batch for CPU
    name="fruit_model",         # output folder name
    device="cpu"                # use CPU (since no GPU)
)

print("Training completed successfully!")
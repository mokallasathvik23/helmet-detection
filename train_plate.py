from ultralytics import YOLO

def train():
    model = YOLO("yolov8n.pt")

    model.train(
        data="plate_dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=0,
        project="training",
        name="plate_model"
    )

if __name__ == "__main__":
    train()
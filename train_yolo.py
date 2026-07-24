from ultralytics import YOLO

def train():
    model = YOLO("yolov8n.pt")

    model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        workers=4,
        device=0,   # RTX 3050
        project="training",
        name="helmet_model"
    )

if __name__ == "__main__":
    train()
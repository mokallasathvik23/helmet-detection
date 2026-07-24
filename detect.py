from ultralytics import YOLO
import cv2
import os

model = YOLO("models/helmet.pt")

input_folder = "test_images"
output_folder = "outputs"

os.makedirs(output_folder, exist_ok=True)

for image_name in os.listdir(input_folder):

    image_path = os.path.join(input_folder, image_name)

    results = model(image_path)

    annotated = results[0].plot()

    save_path = os.path.join(output_folder, image_name)

    cv2.imwrite(save_path, annotated)

    print(f"Saved: {save_path}")
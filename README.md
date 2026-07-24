# 🪖 Helmet Detection System using YOLOv8

A real-time Helmet Detection System built using **YOLOv8**, **OpenCV**, and **Python**. This project detects whether a motorcycle rider is wearing a helmet and can process images, videos, or live webcam/CCTV feeds.

## 📌 Features

- 🚀 Real-time helmet detection
- 🎥 Supports webcam, CCTV, and video files
- 🖼️ Detects helmets in images
- ⚡ Powered by YOLOv8 for fast and accurate object detection
- 📊 Easy to train on custom datasets
- 💻 Simple Python implementation

---

## 🛠️ Tech Stack

- Python 3.x
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy
- PyTorch

---

## 📂 Project Structure

```
Helmet-Detection/
│── detect.py
│── train.py
│── detect_cctv.py
│── plate_reader.py
│── data.yaml
│── requirements.txt
│── README.md
│── utils/
│── models/
```

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Helmet-Detection.git
cd Helmet-Detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python train.py
```

---

## ▶️ Run Detection

### Image Detection

```bash
python detect.py
```

### Live Webcam/CCTV Detection

```bash
python detect_cctv.py
```

---

## 📊 Dataset

The model is trained on a custom Helmet Detection dataset containing two classes:

- Helmet
- No Helmet

You can also use datasets from Roboflow or Kaggle to retrain the model.

---

## 📈 Model

YOLOv8 is used for object detection because of its:

- High accuracy
- Fast inference
- Lightweight architecture
- Real-time performance

---

## 📸 Results

The system detects riders wearing helmets and riders without helmets by drawing bounding boxes around detected objects.

> Add screenshots of your detection results here.

---

## 🚀 Future Improvements

- License Plate Recognition (OCR)
- Automatic Challan Generation
- Traffic Analytics Dashboard
- Multi-camera Support
- Vehicle Tracking using ByteTrack/DeepSORT
- Streamlit Web Dashboard

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a new branch
3. Commit your changes
4. Submit a Pull Request

---

## 📄 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Sathvik**

B.Tech – Computer Science Engineering (AI & DS)

GitHub: https://github.com/YOUR_USERNAME

LinkedIn: Add your LinkedIn profile here.

---

⭐ If you found this project useful, please give it a star!

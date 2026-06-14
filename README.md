# Project 4: Machine Perception Systems (OCR & Object Tracking Infrastructure)

A dual-engine Computer Vision perception architecture that operates concurrent text extraction (Optical Character Recognition) alongside multi-class real-time object tracking utilizing trained deep learning weights.

---

## 🛠️ Core Engineering & Tech Stack
- **Vision Frameworks:** OpenCV, Ultralytics YOLO, EasyOCR Engine.
- **Deep Learning Inferences:** Integrates SSD MobileNet V3 structures with predefined COCO serialization formats (`.pbtxt`).
- **Asynchronous Execution:** Implements parallel multi-threading pipelines ensuring real-time frame rates during intensive spatial analysis.
- **Data Capture Sink:** Operational metadata, identified classification vectors, and performance confidence scores are logged into persistent relational CSV sheets.

---

## 📂 Repository Matrix
- `ocr.py` — The unified operational core orchestrating object classification matrices, video frame transformations, and localized OCR extraction layers.
- `sample_input.jpg` — Verification image asset targeting testing parameters.
- `ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt` — Text configuration model matrix defining deep learning structural layers.
- `validated_reality_logs.csv` — System telemetry logs documenting tracked object coordinates and classification history.

---

## 🚀 Deployment & Installation Matrix

To setup dependencies and initialize the high-performance machine perception cluster locally, execute the following commands in your workspace console:

```bash
# Install core computer vision requirements
pip install opencv-python ultralytics easyocr pandas

# Execute the live multi-threaded tracking pipeline
python "ocr.py"

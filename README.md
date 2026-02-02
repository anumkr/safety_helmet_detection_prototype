# Safety Helmet Detection Prototype

This project is a **prototype dashboard and backend system** for detecting safety helmets in video footage using ONNX models (YOLOv8 for person detection and a binary classifier for helmet detection). It was built as part of my learning journey in computer vision, backend/frontend integration, and data visualization.

---

## 🚀 System Implementation

- **Backend with FastAPI**  
  - Built a REST API (`/analyze`) that accepts video uploads and returns detection results in JSON.  
  - Integrated ONNX models with `onnxruntime` for inference.  
  - Implemented preprocessing, postprocessing, and Non-Maximum Suppression (NMS) for bounding boxes.

- **Frontend Dashboard**  
  - Displays prototype compliance statistics (helmet vs. no helmet).  
  - Visualizes detections and violations per frame.  
  - Provides a clean interface for uploading footage and viewing results.

- **Data Handling & Debugging**  
  - Added debug overlays on sample frames to visualize detections.  
  - Implemented IoU-based linking between persons and helmets.  
  - Structured project folders for clarity (frontend/backend separation).

- **Learning Outcomes**  
  - Hands-on experience with ONNX model outputs and their quirks.  
  - Improved understanding of backend/frontend integration.  
  - Practiced professional documentation and prototype presentation.

---

## 📸 Screenshots

### Overview
![Overview](https://github.com/anumkr/safety_helmet_detection_prototype/blob/main/mainpg.png?raw=true)

### Upload Footage
![Upload Footage](https://github.com/anumkr/safety_helmet_detection_prototype/blob/main/uploadvdo.png?raw=true)

### Prototype Dashboard
![Prototype Dashboard](https://github.com/anumkr/safety_helmet_detection_prototype/blob/main/helmetdashboard.png?raw=true)

---

## 🛠️ Tech Stack 

- **Languages & Frameworks**: Python, FastAPI 
- **Model Inference**: ONNX Runtime, YOLOv8 (person detection), custom binary classifier (helmet detection) 
- **Computer Vision**: OpenCV  
- **Frontend**: HTML/CSS/JavaScript  
- **Environment**: Uvicorn 

---

## ⚠️ Limitations

This is an **early-stage prototype**, so there are important caveats:

- **Model Accuracy**:  
  - Models were used as learning experiments, not fine-tuned production models.  
  - Detection results may be inconsistent or inaccurate across different videos.

- **Prototype Disclaimer**:  
  - The dashboard view is **illustrative** — results are shown for learning and demonstration purposes.  
  - This system should **not** be used for real-world safety compliance monitoring.

- **Performance**:  
  - Inference runs on CPU only, which limits speed.  
  - Larger or longer videos may cause slowdowns.

---

## 🔮 Future Improvements

-Improve model accuracy by fine-tuning on a larger, domain-specific dataset and simplifying the detection pipeline.
-Optimize performance using GPU acceleration, frame sampling, and more efficient inference.
-Add tracking-based logic and better visualizations to improve consistency and interpretability of results.

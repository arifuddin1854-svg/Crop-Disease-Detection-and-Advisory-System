# Crop Disease Detection and Advisory System (CropGuard AI)

An AI-powered full-stack web application that detects plant leaf diseases across **all 38 PlantVillage crop/disease classes** using a TensorFlow/Keras Convolutional Neural Network (CNN) and provides farmer-friendly disease details, Grad-CAM visual heatmaps, treatment methods, pesticide recommendations, organic remedies, downloadable PDF reports, and scan history.

## Features

- **Agricultural Home Page (`/`)**: Green-and-white Bootstrap 5 interface with project overview, live CNN & TFLite model status, supported crop classes, and a **Detect Disease** action button.
- **Upload & Mobile Camera Capture (`/detect`)**: Drag-and-drop or browse JPG, JPEG, and PNG leaf photos, capture directly via smartphone rear camera (`capture="environment"`), preview instantly before prediction, or test with 10 held-out PlantVillage sample images.
- **CNN + Grad-CAM Explainability (`/predict` & `/api/predict`)**: Validates and resizes images with Pillow and OpenCV, checks plant-foliage likelihood, runs TensorFlow/Keras CNN classification, and generates a **Grad-CAM heatmap overlay** highlighting the leaf regions that drove the diagnosis.
- **Honest Uncertainty & Non-Leaf Detection**: Rejects blank/corrupted/unsupported files cleanly, and flags predictions when confidence is below `60%`, normalized entropy is high, or foliage likelihood is low.
- **Diagnosis & Advisory Dashboard**: Displays the uploaded leaf, Grad-CAM heatmap, detected crop & disease, confidence meter, top-3 predictions, symptoms, causes, crop impact, treatment methods, recommended pesticides/fungicides, natural remedies, preventive measures, and watering/crop-care tips.
- **Field Scan History & PDF Export (`/history`, `/report/<id>/pdf`)**: Stores scans in a local SQLite database (`instance/cropguard.db`), displays crop-health summary counts, supports viewing/deleting past scans, and exports formatted **ReportLab PDF advisory reports** with leaf and Grad-CAM images.
- **Multi-Language Support (i18n)**: Built-in navbar language switcher supporting **English (`en`)**, **Hindi (`hi` / हिन्दी)**, **Telugu (`te` / తెలుగు)**, and **Spanish (`es` / Español)**.
- **Crop Disease Guide (`/diseases`)**: Searchable reference catalog of all 38 supported crop/disease classes.
- **Production Deployment Ready**: Includes automatic orphaned-upload cleanup, a quantized **TensorFlow Lite (`.tflite`)** model export (`2.68 MB`), cross-platform **Waitress WSGI** entrypoint (`wsgi.py`), and `Dockerfile`.

## Tech Stack

- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5, Bootstrap Icons
- **Backend**: Python, Flask, Werkzeug, Waitress (WSGI), SQLite, ReportLab (PDF)
- **Machine Learning**: TensorFlow / Keras (MobileNetV2 transfer-learning CNN & optional custom CNN) + TensorFlow Lite
- **Image Processing**: OpenCV (`opencv-python-headless`), Pillow, NumPy
- **Dataset**: [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset) (all 38 classes)

## Project Structure

```text
Crop-Disease-Detection-and-Advisory-System/
├── app.py                  # Flask backend, Grad-CAM, i18n, history, PDF & API routes
├── wsgi.py                 # Production Waitress WSGI server entry point
├── Dockerfile              # Containerized deployment configuration
├── train_model.py          # TensorFlow/Keras CNN training, evaluation & TFLite export
├── download_dataset.py     # PlantVillage dataset downloader & sample test splitter
├── image_utils.py          # Pillow/OpenCV validation, foliage check & Grad-CAM generator
├── disease_info.py         # Agronomic disease database across all 38 PlantVillage classes
├── database.py             # SQLite scan history & stats persistence
├── pdf_report.py           # ReportLab PDF advisory report generator
├── translations.py         # Multi-language UI dictionary (en, hi, te, es)
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── dataset/                # Local training dataset folder (downloaded via script)
├── model/                  # Saved CNN model, TFLite export, class labels & metrics
│   ├── crop_disease_model.h5
│   ├── crop_disease_model.tflite
│   ├── class_names.json
│   ├── model_metadata.json
│   └── training_history.png
├── static/
│   ├── css/style.css       # Custom agricultural theme styles
│   ├── js/main.js          # Drag-and-drop preview, camera capture & search filter
│   ├── samples/            # 10 held-out PlantVillage sample images for quick testing
│   └── uploads/            # Runtime folder for uploaded leaf images & Grad-CAM overlays
├── templates/              # Jinja2 HTML templates (base, index, detect, result, history, diseases, 404)
└── tests/
    └── test_app.py         # Automated pytest suite
```

## Model Performance (Measured on Validation Split)

Trained on **8,291** PlantVillage leaf images across **all 38 crop/disease classes** (6,633 training / 1,658 validation, `160x160` RGB) using `mobilenetv2` CNN (`train_model.py --epochs 7 --img-size 160 --batch-size 12 --arch mobilenetv2`):

- **Validation Accuracy**: `86.73%`
- **Validation Loss**: `0.4575`
- **Macro F1-Score**: `86.94%`
- **Weighted F1-Score**: `86.67%`
- **Keras `.h5` Size**: `17.98 MB`
- **Quantized `.tflite` Size**: `2.68 MB`

## Installation & Running Locally in VS Code

### 1. Clone the Repository

```bash
git clone https://github.com/arifuddin1854-svg/Crop-Disease-Detection-and-Advisory-System.git
cd Crop-Disease-Detection-and-Advisory-System
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **VS Code Tip:** Press `Ctrl+Shift+P` → **Python: Select Interpreter** → select `.venv`.

### 3. Run the Web Application (Development or Production)

Pre-trained Keras + TFLite models (`model/`) and 10 unseen sample images (`static/samples/`) are included:

```bash
# Development mode (auto-reload)
python app.py

# Production mode (Waitress WSGI)
python wsgi.py
```

Open **http://127.0.0.1:5000** in your browser.

### 4. (Optional) Docker Deployment

```bash
docker build -t cropguard-ai .
docker run -p 5000:5000 -e FLASK_SECRET_KEY=your-secret-key cropguard-ai
```

### 5. (Optional) Download the Dataset & Retrain

```bash
# Download all 38 PlantVillage classes
python download_dataset.py --all-classes --max-per-class 220

# Train CNN and export both .h5 and quantized .tflite models
python train_model.py --epochs 10 --img-size 160 --batch-size 12 --arch mobilenetv2
```

### 6. Run Automated Tests

```bash
python -m pytest -v
```

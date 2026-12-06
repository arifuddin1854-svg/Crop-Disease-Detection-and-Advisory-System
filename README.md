# Crop Disease Detection and Advisory System (CropGuard AI)

An AI-powered full-stack web application and installable PWA that detects plant leaf diseases across **all 38 PlantVillage crop/disease classes** using TensorFlow Lite / Keras CNNs and provides Grad-CAM heatmaps, symptomatic leaf area %, weather-aware spray alerts, farmer feedback logging, localized advisories, and Unicode PDF reports.

## Key Features

- **Agricultural Home Page (`/`)**: Clean green-and-white Bootstrap 5 UI with live CNN/TFLite status, supported classes, and a **Detect Disease** CTA.
- **Upload, Camera Capture & Outdoor Context (`/detect`)**: Drag-and-drop JPG/JPEG/PNG uploads, mobile rear camera capture (`capture="environment"`), instant pre-prediction preview, optional **GrabCut outdoor background removal**, optional **city/GPS weather spray alerts**, and 10 held-out PlantVillage sample images.
- **Dual TFLite + Grad-CAM Inference (`/predict` & `/api/predict`)**: Uses quantized **TensorFlow Lite** (`2.68 MB`) by default (`INFERENCE_BACKEND=auto`) for low-RAM inference, plus lazy **Keras** loading for **Grad-CAM focus heatmaps** and OpenCV **symptomatic leaf area %** severity estimation.
- **Honest Non-Leaf & Uncertainty Handling**: Rejects blank/corrupted/unsupported files cleanly and flags uncertain or non-leaf photos using softmax confidence (`< 60%`), normalized Shannon entropy (`> 0.62`), and HSV foliage likelihood (`< 25%`).
- **Live Weather & Spray Timing Alerts**: Optional Open-Meteo integration warns farmers about high fungal spread humidity or upcoming rain that could wash away foliar sprays.
- **Localized Advisories & Unicode PDF Reports (`/report/<id>/pdf`)**: Language switcher (`en`, `hi`, `te`, `es`) translates UI labels, crop names, severity badges, action notes, and **Unicode PDF reports** (with `Nirmala.ttc` / `NotoSans` / `DejaVuSans` font support).
- **Field Scan History & Feedback Loop (`/history`, `/history/<id>/feedback`)**: SQLite log (`instance/cropguard.db`) tracking scans, crop-health summary stats, and farmer accuracy confirmations/corrections.
- **PWA, Security & CI/CD**: Installable Progressive Web App (`manifest.json` + `sw.js`), `Flask-WTF` CSRF protection, `Flask-Limiter` rate limiting, Waitress WSGI (`wsgi.py`), `Dockerfile`, and GitHub Actions CI (`.github/workflows/ci.yml`).

## Project Structure

```text
Crop-Disease-Detection-and-Advisory-System/
├── app.py                     # Flask backend, TFLite/Keras inference, CSRF, rate limiter
├── wsgi.py                    # Production Waitress WSGI server
├── Dockerfile                 # Containerized deployment
├── .github/workflows/ci.yml   # Automated pytest CI pipeline
├── train_model.py             # CNN training, --resume fine-tuning, TFLite & confusion matrix
├── download_dataset.py        # PlantVillage dataset downloader & sample test splitter
├── image_utils.py             # Validation, GrabCut BG removal, severity %, Grad-CAM
├── weather_service.py         # Open-Meteo geocoding & spray-timing advisory
├── disease_info.py            # Agronomic database across all 38 PlantVillage classes
├── database.py                # SQLite scan history & farmer feedback storage
├── pdf_report.py              # Unicode ReportLab PDF advisory generator
├── translations.py            # Multi-language UI & advisory localizer (en, hi, te, es)
├── requirements.txt
├── model/
│   ├── crop_disease_model.h5
│   ├── crop_disease_model.tflite
│   ├── class_names.json
│   ├── model_metadata.json
│   ├── training_history.png
│   └── confusion_matrix.png
├── static/
│   ├── manifest.json / sw.js  # PWA support
│   ├── icons/                 # App icons (192x192, 512x512)
│   ├── css/style.css
│   ├── js/main.js
│   ├── samples/               # 10 held-out PlantVillage sample test images
│   └── uploads/
├── templates/                 # base, index, detect, result, history, diseases, 404
└── tests/
    └── test_app.py            # Automated pytest suite
```

## Model Performance (Measured on Validation Split)

Evaluated on **1,658** held-out validation images across **all 38 PlantVillage classes** (`8,291` total images, `160x160` RGB, `mobilenetv2` CNN fine-tuned with `--resume`):

- **Validation Accuracy**: `93.55%`
- **Validation Loss**: `0.2039`
- **Macro F1-Score**: `93.36%`
- **Weighted F1-Score**: `93.46%`
- **Keras `.h5` Size**: `17.98 MB`
- **Quantized `.tflite` Size**: `2.68 MB`

## Docker & Docker Compose Deployment

The repository includes a production `Dockerfile` (non-root user, `DejaVu` fonts for Unicode PDFs, `/health` probe, and Waitress WSGI) and `docker-compose.yml` with persistent volumes for `static/uploads/` and SQLite `instance/`:

```bash
# Optional: configure secrets via .env
cp .env.example .env

# Build and start in detached mode
docker compose up --build -d

# Or build and run directly with Docker CLI
docker build -t cropguard-ai .
docker run -d -p 5000:5000 -e FLASK_SECRET_KEY=your-secret-key --name cropguard-ai cropguard-ai
```

Verify container health at **http://127.0.0.1:5000/health**.

## Running Locally in VS Code

1. Create and activate virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```
2. Run development or production server:
   ```bash
   python app.py      # Development server
   python wsgi.py     # Production Waitress WSGI server
   ```
3. Open **http://127.0.0.1:5000** in your browser.
4. Run automated tests:
   ```bash
   python -m pytest -v
   ```

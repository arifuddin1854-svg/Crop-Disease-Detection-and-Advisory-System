# Crop Disease Detection and Advisory System

An AI-powered full-stack web application that detects plant leaf diseases from uploaded images using a Convolutional Neural Network (CNN) and provides farmer-friendly disease details, treatment methods, pesticide recommendations, organic remedies, and preventive crop-care advice.

## Features

- **Agricultural Home Page (`/`)**: Clean green-and-white Bootstrap interface with project overview, live CNN model status, supported crop classes, and a **Detect Disease** action button.
- **Leaf Image Upload & Preview (`/detect`)**: Drag-and-drop or browse JPG, JPEG, and PNG leaf photos with instant client-side image preview before prediction, plus 8 unseen PlantVillage sample images for one-click testing.
- **CNN Disease Detection (`/predict` & `/api/predict`)**: Validates and resizes uploaded leaf images using Pillow and OpenCV, then classifies them with a trained TensorFlow/Keras CNN model.
- **Honest Uncertainty Handling**: Rejects corrupted, blank, or unsupported file types cleanly, and flags predictions below **60% confidence** as uncertain instead of guessing.
- **Diagnosis & Advisory Dashboard**: Displays the uploaded leaf image, predicted crop & disease, confidence meter, top-3 predictions, symptoms, causes, crop impact, treatment methods, recommended pesticides/fungicides, natural remedies, preventive measures, and watering/crop-care suggestions.
- **Crop Disease Guide (`/diseases`)**: Searchable reference catalog of supported crop diseases and preventive tips.

## Tech Stack

- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5, Bootstrap Icons
- **Backend**: Python, Flask, Werkzeug
- **Machine Learning**: TensorFlow / Keras (MobileNetV2 transfer-learning CNN & optional custom CNN)
- **Image Processing**: OpenCV (`opencv-python-headless`), Pillow, NumPy
- **Dataset**: [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset)

## Project Structure

```text
Crop-Disease-Detection-and-Advisory-System/
├── app.py                  # Flask backend & prediction routes
├── train_model.py          # TensorFlow/Keras CNN training & evaluation script
├── download_dataset.py     # PlantVillage dataset downloader & sample test splitter
├── image_utils.py          # Pillow & OpenCV image validation & preprocessing
├── disease_info.py         # Agronomic disease database & farmer advisory engine
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── dataset/                # Local training dataset folder (downloaded via script)
├── model/                  # Saved CNN model, class labels, metrics & training plot
│   ├── crop_disease_model.h5
│   ├── class_names.json
│   ├── model_metadata.json
│   └── training_history.png
├── static/
│   ├── css/style.css       # Custom agricultural theme styles
│   ├── js/main.js          # Drag-and-drop preview, validation & search filter
│   ├── samples/            # Held-out PlantVillage sample images for quick testing
│   └── uploads/            # Runtime folder for uploaded leaf images
├── templates/              # Jinja2 HTML templates (base, index, detect, result, diseases, 404)
└── tests/
    └── test_app.py         # Automated pytest suite
```

## Model Performance (Measured on Validation Split)

Trained on **5,401** PlantVillage leaf images across **16 crop/disease classes** (4,321 training / 1,080 validation, `160x160` RGB) using `mobilenetv2` CNN (`train_model.py --epochs 8 --img-size 160 --arch mobilenetv2`):

- **Validation Accuracy**: `94.54%`
- **Validation Loss**: `0.1845`
- **Macro F1-Score**: `94.39%`
- **Weighted F1-Score**: `94.47%`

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

> **Note for VS Code Users:** Press `Ctrl+Shift+P` -> **Python: Select Interpreter** -> choose the `.venv` interpreter.

### 3. Run the Web Application Immediately (Pre-trained Model Included)

A trained model (`model/crop_disease_model.h5`) and unseen sample images (`static/samples/`) are included so you can run the app right away:

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

### 4. (Optional) Download the Dataset & Retrain the Model Yourself

To download the PlantVillage dataset locally into `dataset/` and retrain the CNN from scratch:

```bash
# Download 16 core crop/disease classes (up to 350 images per class)
python download_dataset.py --max-per-class 350

# Or download all 38 PlantVillage classes
# python download_dataset.py --all-classes --max-per-class 300

# Train the CNN model (MobileNetV2 transfer learning or --arch custom)
python train_model.py --epochs 8 --img-size 160 --arch mobilenetv2
```

### 5. Run Automated Tests

```bash
python -m pytest -v
```

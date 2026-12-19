# Waste Classification System

A full-stack web application that classifies waste items into 6 categories (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`) using a fine-tuned **EfficientNet-B0** model exported to **ONNX** and served via **FastAPI** + **ONNX Runtime**.

## Project Structure

```text
├── dataset-resized/          # 6-class image dataset
├── artifacts/                # Generated splits, checkpoints, ONNX model, metrics, confusion matrix
├── src/
│   ├── data_check.py         # SHA-256 duplicate detection & stratified 70/15/15 split
│   ├── train.py              # Two-stage EfficientNet-B0 training & ONNX export
│   └── evaluate.py           # Test-set evaluation & confusion matrix generation
├── app/
│   ├── main.py               # FastAPI server (POST /predict + static frontend)
│   ├── inference.py          # ONNX Runtime inference (EXIF-aware, validation preprocessing)
│   └── static/               # Responsive HTML/CSS/JS frontend
├── tests/
│   └── test_api.py           # FastAPI endpoint & validation tests
├── requirements-train.txt    # Training dependencies (PyTorch, torchvision, scikit-learn, onnx)
└── requirements-serve.txt    # Lightweight serving dependencies (FastAPI, onnxruntime, Pillow)
```

## Setup

Create a virtual environment and install dependencies:

```powershell
uv venv .venv --python 3.11
.venv\Scripts\activate
uv pip install -r requirements-train.txt
uv pip install -r requirements-serve.txt
```

*(Or use standard `python -m venv .venv` and `pip install -r ...`.)*

## 1. Data Checks & Splitting

Detects cross-class duplicate images by SHA-256 hash, excludes conflicting pairs, and creates a stratified 70/15/15 train/val/test split (`artifacts/splits.json`):

```powershell
python src/data_check.py
```

## 2. Model Training & ONNX Export

Trains EfficientNet-B0 with class-weighted cross-entropy (head warmup followed by fine-tuning the last blocks with early stopping on validation macro-F1) and exports `artifacts/waste_classifier.onnx`:

```powershell
python src/train.py
```

## 3. Evaluation

Evaluates the exported ONNX model on the untouched test set and saves `artifacts/confusion_matrix.png` and `artifacts/test_metrics.json`:

```powershell
python src/evaluate.py
```

## 4. Run the Web App

Start the FastAPI server locally:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser.

## 5. Run API Tests

```powershell
pytest tests/test_api.py -v
```

## Deployment Notes (Render Free Tier)

- The serving environment uses `requirements-serve.txt` (ONNX Runtime + FastAPI, no PyTorch), keeping memory usage well below Render's 512 MB free-tier limit.
- Start command for Render: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

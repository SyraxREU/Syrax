# CVM Stage Classification Model - Website Integration Pack

## What Is Included
- `checkpoints/`:
  - `v5_DN_S1.pt` & `v5_DN_S2.pt` (DenseNet-121, 256x256 square pad)
  - `v7_CX_S1.pt` & `v7_CX_S2.pt` (ConvNeXt-Tiny, 320x224 letterbox)
  - `model1_c2_c4_cropper.pt` (YOLO C2-C4 auto-cropper for full lateral X-rays)
- `config.json`: exact temperatures, weights, stage names, and verified metrics.
- `predict.py`: standalone Python inference class (`CVMPredictor`).
- `app.py`: ready-to-run FastAPI server with CORS enabled.
- `sample_images/`: 6 cropped test images (`CS1` through `CS6`) for quick testing.

## Quick Start (Backend)
1. Unzip this folder and open a terminal inside it.
2. Install packages:
   pip install -r requirements.txt
3. Start the API server:
   uvicorn app:app --host 0.0.0.0 --port 8000
4. Check health in your browser:
   http://localhost:8000/health

## Calling the API From Any Frontend
Send a `multipart/form-data` POST request to `http://localhost:8000/predict`:
- `file`: uploaded X-ray image (`.png` / `.jpg`)
- `auto_crop`:
  - `"true"` for full lateral cephalometric X-rays (runs YOLO C2-C4 cropper first)
  - `"false"` for already-cropped C2-C4 images (like the files in `sample_images/`)

Example response JSON:
{
  "predicted_stage": "CS5",
  "confidence": 0.6124,
  "growth_phase": "Post-pubertal",
  "second_likely_stage": "CS4",
  "second_likely_confidence": 0.2811,
  "probabilities": {"CS1": 0.002, "CS2": 0.008, "CS3": 0.025, "CS4": 0.2811, "CS5": 0.6124, "CS6": 0.0715},
  "crop_used": true,
  "crop_box": [210, 340, 420, 680],
  "crop_note": "Auto-cropped C2-C4 region with YOLO."
}

## Honest Metrics to Display on the Website
- Aariz Test (150 untouched images): **68.00% exact accuracy (102/150)**, **98.00% within +/-1 stage**, **84.67% 3-phase accuracy**, **0.837 QWK**.
- Supporting 5-Fold Cross-Validation (`v12`, 1,409 non-test scans): **70.90%** (label clearly as 5-Fold CV, separate from Aariz Test).
- Disclaimer: Educational / clinical decision-support prototype only; not a standalone medical diagnosis.

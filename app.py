from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from predict import CVMPredictor

app = FastAPI(title="CVM Stage Classifier API (v5 + v7 Ensemble)")

# Allow any frontend origin during hackathon/local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = CVMPredictor(load_cropper=True)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(predictor.device),
        "cropper_loaded": predictor.cropper is not None,
        "cropper_error": predictor.cropper_error,
    }


@app.get("/info")
def info():
    return {
        "ensemble_name": predictor.cfg["ensemble_name"],
        "classes": predictor.classes,
        "growth_phases": predictor.growth_phases,
        "metrics": predictor.cfg["metrics"],
        "disclaimer": predictor.cfg["disclaimer"],
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    auto_crop: bool = Form(True),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    try:
        return predictor.predict_bytes(data, auto_crop=auto_crop)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

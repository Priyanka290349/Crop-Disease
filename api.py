from io import BytesIO
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
from model import predict_image

app = FastAPI(title="Crop Disease Detector API")

@app.get("/")
def home():
    return {"message": "Crop Disease Detector API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(status_code=400, detail="Upload a JPG or PNG image.")
    try:
        image = Image.open(BytesIO(await file.read())).convert("RGB")
        prediction, confidence = predict_image(image)
        return {"prediction": prediction, "confidence": confidence}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this image.")

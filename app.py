from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import tensorflow as tf
from PIL import Image
import io

# -----------------------------
# Load model and class names
# -----------------------------
MODEL_PATH = r"C:\Users\MADHAV\OneDrive\Desktop\Frontend\frontend\models\final_model.keras"
CLASS_NAMES_PATH = r"C:\Users\MADHAV\OneDrive\Desktop\Frontend\frontend\models\class_names.npy"

model = tf.keras.models.load_model(MODEL_PATH)
class_names = np.load(CLASS_NAMES_PATH, allow_pickle=True).tolist()

# -----------------------------
# FastAPI setup
# -----------------------------
app = FastAPI()

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read and preprocess image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")  # force RGB
        image = image.resize((224, 224))
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Model prediction
        preds = model.predict(img_array)
        confidence = float(np.max(preds))
        predicted_class = class_names[np.argmax(preds)]

        # Decide healthy/unhealthy
        is_healthy = predicted_class.lower().startswith("healthy") or "healthy" in predicted_class.lower()

        if confidence < 0.7:
            result = {
                "predicted_class": "Uncertain",
                "confidence": confidence,
                "healthy": None,
                "pesticide_needed": None,
                "message": "Model is not confident about this prediction."
            }
        else:
            if is_healthy:
                result = {
                    "predicted_class": predicted_class,
                    "confidence": confidence,
                    "healthy": True,
                    "pesticide_needed": False,
                    "message": "✅ Plant is Healthy. No pesticide required."
                }
            else:
                result = {
                    "predicted_class": predicted_class,
                    "confidence": confidence,
                    "healthy": False,
                    "pesticide_needed": True,
                    "message": f"❌ Plant is Diseased ({predicted_class}). Pesticide treatment recommended."
                }

        return result

    except Exception as e:
        return {"error": str(e)}

from pathlib import Path
import json
import logging

import pandas as pd
from catboost import CatBoostRegressor, Pool
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("riceyield")

# Project structure:
# /frontend/index.html
# /backend/main.py
# /backend/riceyield_model/model_padi.cbm
# /backend/riceyield_model/metadata.json

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
MODEL_DIR = BACKEND_DIR / "riceyield_model"
MODEL_PATH = MODEL_DIR / "model_padi.cbm"
METADATA_PATH = MODEL_DIR / "metadata.json"
INDEX_PATH = PROJECT_DIR / "frontend" / "index.html"

with METADATA_PATH.open("r", encoding="utf-8") as f:
    metadata = json.load(f)

FEATURES = metadata["features"]
CAT_FEATURES = metadata["categorical_features"]
SOIL_VALUES = metadata.get(
    "soil_type_values", ["Clay", "Sandy", "Loam", "Silt", "Peaty", "Chalky"]
)
WEATHER_VALUES = metadata.get(
    "weather_condition_values", ["Sunny", "Rainy", "Cloudy"]
)

model = CatBoostRegressor()
model.load_model(str(MODEL_PATH))

app = FastAPI(title="RiceYield", version="1.0.0")


class PredictionInput(BaseModel):
    Soil_Type: str
    Rainfall_mm: float = Field(ge=0)
    Temperature_Celsius: float
    Fertilizer_Used: bool
    Irrigation_Used: bool
    Weather_Condition: str
    Days_to_Harvest: int = Field(gt=0)


@app.get("/", include_in_schema=False)
def home():
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=500, detail="File dashboard tidak ditemukan.")
    return FileResponse(INDEX_PATH, media_type="text/html")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": MODEL_PATH.exists(),
        "model_name": "RiceYield CatBoost Regressor"
    }


@app.post("/predict")
def predict(data: PredictionInput):
    input_dict = data.model_dump()

    if input_dict["Soil_Type"] not in SOIL_VALUES:
        raise HTTPException(status_code=422, detail="Pilihan jenis tanah tidak dikenali.")
    if input_dict["Weather_Condition"] not in WEATHER_VALUES:
        raise HTTPException(status_code=422, detail="Pilihan kondisi cuaca tidak dikenali.")

    try:
        input_df = pd.DataFrame(
            [[input_dict[feature] for feature in FEATURES]],
            columns=FEATURES
        )

        for feature in CAT_FEATURES:
            input_df[feature] = input_df[feature].astype(str)

        for feature in FEATURES:
            if feature not in CAT_FEATURES:
                input_df[feature] = pd.to_numeric(input_df[feature])

        prediction = float(model.predict(input_df)[0])

        # CatBoost native SHAP values: one row, one explanation per input feature,
        # plus the expected/base value in the final position.
        pool = Pool(input_df, cat_features=CAT_FEATURES)
        shap_values = model.get_feature_importance(pool, type="ShapValues")[0]

        shap_results = []
        for feature, contribution in zip(FEATURES, shap_values[:-1]):
            value = float(contribution)
            shap_results.append({
                "feature": feature,
                "input_value": input_dict[feature],
                "contribution": value,
                "direction": (
                    "positive" if value > 0
                    else "negative" if value < 0
                    else "neutral"
                )
            })

        shap_results.sort(
            key=lambda item: abs(item["contribution"]),
            reverse=True
        )

        base_value = float(shap_values[-1])
        return {
            "prediction": prediction,
            "unit": "ton/ha",
            "base_value": base_value,
            "shap": shap_results,
            "explanation": (
                "Kontribusi positif mendorong estimasi di atas nilai dasar model, "
                "sedangkan kontribusi negatif mendorong estimasi di bawah nilai dasar."
            )
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail=f"Prediksi gagal diproses: {type(exc).__name__}. Periksa Runtime Logs Vercel."
        )


# Vercel's Python runtime imports this ASGI app through pyproject.toml.

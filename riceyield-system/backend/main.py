from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from catboost import CatBoostRegressor, Pool
from pydantic import BaseModel, Field

import pandas as pd
import json
import os

app = FastAPI(title="RiceYield API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "riceyield_model")

MODEL_PATH = os.path.join(MODEL_DIR, "model_padi.cbm")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json")

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

FEATURES = metadata["features"]
CAT_FEATURES = metadata["categorical_features"]

model = CatBoostRegressor()
model.load_model(MODEL_PATH)


class PredictionInput(BaseModel):
    Soil_Type: str
    Rainfall_mm: float = Field(ge=0)
    Temperature_Celsius: float
    Fertilizer_Used: bool
    Irrigation_Used: bool
    Weather_Condition: str
    Days_to_Harvest: int = Field(gt=0)


@app.get("/")
def home():
    return {
        "status": "active",
        "message": "RiceYield API is running"
    }


@app.post("/predict")
def predict(data: PredictionInput):

    try:
        input_dict = data.model_dump()

        input_df = pd.DataFrame(
            [[input_dict[f] for f in FEATURES]],
            columns=FEATURES
        )

        for feature in CAT_FEATURES:
            input_df[feature] = input_df[feature].astype(str)

        for feature in FEATURES:
            if feature not in CAT_FEATURES:
                input_df[feature] = pd.to_numeric(
                    input_df[feature]
                )

        prediction = float(model.predict(input_df)[0])

        pool = Pool(
            input_df,
            cat_features=CAT_FEATURES
        )

        shap_values = model.get_feature_importance(
            pool,
            type="ShapValues"
        )[0]

        shap_results = []

        for feature, value in zip(
            FEATURES,
            shap_values[:-1]
        ):
            shap_results.append({
                "feature": feature,
                "input_value": input_dict[feature],
                "contribution": float(value),
                "direction": (
                    "positive" if value > 0
                    else "negative" if value < 0
                    else "neutral"
                )
            })

        shap_results.sort(
            key=lambda x: abs(x["contribution"]),
            reverse=True
        )

        return {
            "prediction": prediction,
            "unit": "ton/ha",
            "base_value": float(shap_values[-1]),
            "shap": shap_results
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Gagal memproses prediksi."
        )


@app.get("/")
def home():
    project_dir = os.path.dirname(BASE_DIR)

    return FileResponse(
        os.path.join(project_dir, "frontend", "index.html")
    )

from fastapi import FastAPI
from pydantic import BaseModel
from inference import load_artifacts, predict_ckd, predict_diabetes, predict_heart

app = FastAPI(title="MediSight AI Inference API", version="1.0.0")
artifacts = load_artifacts()


class HeartInput(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    thalach: float
    oldpeak: float
    slope: float
    ca: float
    thal: float
    fbs: float = 0.0
    restecg: float = 0.0
    exang: float = 0.0


class DiabetesInput(BaseModel):
    pregnancies: float
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    dpf: float
    age: float


class CKDInput(BaseModel):
    hemo: float
    sg: float
    sc: float
    al: float
    pcv: float
    rc: float
    age: float
    bp: float
    su: float = 0.0
    bgr: float = 99.0
    bu: float = 24.0
    htn: str = "no"
    dm: str = "no"
    pc: str = "normal"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": [k for k, v in artifacts.items() if v is not None],
    }


@app.post("/predict/heart")
def heart_endpoint(payload: HeartInput):
    return predict_heart(artifacts, payload.model_dump())


@app.post("/predict/diabetes")
def diabetes_endpoint(payload: DiabetesInput):
    return predict_diabetes(artifacts, payload.model_dump())


@app.post("/predict/ckd")
def ckd_endpoint(payload: CKDInput):
    return predict_ckd(artifacts, payload.model_dump())
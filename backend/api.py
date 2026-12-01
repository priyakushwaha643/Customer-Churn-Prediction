from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from backend.ml_engine import train_model, predict_one, load_data

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")
model = None
metrics = {}
dataframe = None

class Customer(BaseModel):
    Tenure: float = Field(ge=0, le=120)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    Gender: Literal["Male", "Female"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    PaymentMethod: Literal[
    "Electronic check",
    "Credit card (automatic)",
    "Bank transfer (automatic)",
    "Mailed check"
]

@app.on_event("startup")
def startup():
    global model, metrics, dataframe
    model, metrics, dataframe = train_model()

@app.get("/")
def root():
    return {"message": "Customer Churn Prediction API is running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.get("/metrics")
def get_metrics():
    return metrics

@app.get("/customers")
def customers():
    return dataframe.to_dict(orient="records")

@app.post("/predict")
def predict(customer: Customer):
    try:
        return predict_one(model, customer.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

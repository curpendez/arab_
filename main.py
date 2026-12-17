from typing import Optional
import os
from dotenv import load_dotenv
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ml_model import predictor

load_dotenv()

app = FastAPI(title="API Predictiva RACCS", version="1.0.0")

frontend_url = os.getenv("FRONTEND_URL", "http://localhost:3000")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_url, "http://localhost:3000"],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EnvioRequest(BaseModel):
    municipio: str
    ruta_id: str
    fecha_promesa: str  # YYYY-MM-DD
    tipo_transporte: Optional[str] = None
    peso_kg: Optional[float] = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "raccs-ml-backend"}


@app.get("/api/metrics")
def get_metrics():
    predictor.ensure_trained()
    return predictor.metrics


@app.post("/api/retrain")
def retrain_model():
    metrics = predictor.train()
    return {"status": "retrained", "metrics": metrics}


@app.get("/api/predict/summary")
def get_summary(fecha: str = Query(default="2026-12-20", description="Fecha YYYY-MM-DD")):
    return predictor.predict_summary(fecha_objetivo=fecha)


@app.post("/api/predict")
def predict_shipment(req: EnvioRequest):
    return predictor.predict_one(
        municipio=req.municipio,
        ruta_id=req.ruta_id,
        fecha_promesa=req.fecha_promesa,
        tipo_transporte=req.tipo_transporte,
        peso_kg=req.peso_kg,
    )

import os
from typing import Any, Optional
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from supabase import create_client

MIN_SAMPLES_CONFIABLE = 200

DEMO_DATA = [
    {"municipio": "Bluefields", "ruta_id": "RUTA-CARIBE", "estado": "entregado", "fecha_promesa": "2026-11-05"},
    {"municipio": "Bluefields", "ruta_id": "RUTA-CARIBE", "estado": "entregado", "fecha_promesa": "2026-11-12"},
    {"municipio": "Bluefields", "ruta_id": "RUTA-CARIBE", "estado": "entregado", "fecha_promesa": "2026-12-10"},
    {"municipio": "Bluefields", "ruta_id": "RUTA-CARIBE", "estado": "retrasado", "fecha_promesa": "2026-10-18"},
    {"municipio": "Corn Island", "ruta_id": "RUTA-CARIBE", "estado": "entregado", "fecha_promesa": "2026-12-12"},
    {"municipio": "Corn Island", "ruta_id": "RUTA-CARIBE", "estado": "retrasado", "fecha_promesa": "2026-10-20"},
    {"municipio": "Kukra Hill", "ruta_id": "RUTA-CARIBE", "estado": "retrasado", "fecha_promesa": "2026-12-10"},
    {"municipio": "Kukra Hill", "ruta_id": "RUTA-CARIBE", "estado": "entregado", "fecha_promesa": "2026-11-14"},
    {"municipio": "Laguna de Perlas", "ruta_id": "RUTA-CARIBE", "estado": "entregado", "fecha_promesa": "2026-12-11"},
    {"municipio": "Laguna de Perlas", "ruta_id": "RUTA-CARIBE", "estado": "entregado", "fecha_promesa": "2026-11-22"},
    {"municipio": "El Rama", "ruta_id": "RUTA-CENTRO", "estado": "entregado", "fecha_promesa": "2026-12-10"},
    {"municipio": "El Rama", "ruta_id": "RUTA-CENTRO", "estado": "entregado", "fecha_promesa": "2026-11-15"},
    {"municipio": "El Rama", "ruta_id": "RUTA-CENTRO", "estado": "entregado", "fecha_promesa": "2026-12-01"},
    {"municipio": "Muelle de los Bueyes", "ruta_id": "RUTA-CENTRO", "estado": "entregado", "fecha_promesa": "2026-12-12"},
    {"municipio": "Muelle de los Bueyes", "ruta_id": "RUTA-CENTRO", "estado": "entregado", "fecha_promesa": "2026-11-19"},
    {"municipio": "Nueva Guinea", "ruta_id": "RUTA-SUR", "estado": "retrasado", "fecha_promesa": "2026-12-10"},
    {"municipio": "Nueva Guinea", "ruta_id": "RUTA-SUR", "estado": "entregado", "fecha_promesa": "2026-11-25"},
    {"municipio": "Nueva Guinea", "ruta_id": "RUTA-SUR", "estado": "retrasado", "fecha_promesa": "2026-10-14"},
    {"municipio": "El Ayote", "ruta_id": "RUTA-NORTE", "estado": "entregado", "fecha_promesa": "2026-12-11"},
    {"municipio": "El Ayote", "ruta_id": "RUTA-NORTE", "estado": "retrasado", "fecha_promesa": "2026-10-28"},
    {"municipio": "Paiwas", "ruta_id": "RUTA-NORTE", "estado": "fallido", "fecha_promesa": "2026-12-11"},
    {"municipio": "Paiwas", "ruta_id": "RUTA-NORTE", "estado": "retrasado", "fecha_promesa": "2026-11-08"},
    {"municipio": "La Cruz de Río Grande", "ruta_id": "RUTA-NORTE", "estado": "retrasado", "fecha_promesa": "2026-12-10"},
    {"municipio": "La Cruz de Río Grande", "ruta_id": "RUTA-NORTE", "estado": "fallido", "fecha_promesa": "2026-10-12"},
    {"municipio": "El Tortuguero", "ruta_id": "RUTA-NORTE", "estado": "entregado", "fecha_promesa": "2026-12-12"},
    {"municipio": "Desembocadura de Río Grande", "ruta_id": "RUTA-NORTE", "estado": "entregado", "fecha_promesa": "2026-12-12"},
]


class DelayPredictor:
    def __init__(self) -> None:
        self.pipeline: Optional[Pipeline] = None
        self.df: Optional[pd.DataFrame] = None
        self.source: str = "demo"
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.metrics: dict[str, Any] = {}

    def _load_dataframe(self) -> tuple[pd.DataFrame, str]:
        url = os.getenv("SUPABASE_URL")
        key = os.getenv("SUPABASE_KEY")
        if url and key:
            client = create_client(url, key)
            res = client.table("entregas").select("*").limit(50000).execute()
            if res.data:
                return pd.DataFrame(res.data), "supabase"
        return pd.DataFrame(DEMO_DATA), "demo"

    def _prepare_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
        data = df.copy()
        dt = pd.to_datetime(data["fecha_promesa"], errors="coerce")
        data["dia_semana"] = dt.dt.dayofweek.fillna(0).astype(int)
        data["mes"] = dt.dt.month.fillna(1).astype(int)

        # Detecta automáticamente columnas operativas adicionales si existen en Supabase/Excel
        cat_cols = ["municipio", "ruta_id"]
        num_cols = ["dia_semana", "mes"]

        if "tipo_transporte" in data.columns:
            data["tipo_transporte"] = data["tipo_transporte"].fillna("desconocido").astype(str)
            cat_cols.append("tipo_transporte")

        if "peso_kg" in data.columns:
            data["peso_kg"] = pd.to_numeric(data["peso_kg"], errors="coerce").fillna(0.0)
            num_cols.append("peso_kg")

        return data, cat_cols, num_cols

    def _build_pipeline(self, cat_cols: list[str]) -> Pipeline:
        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ],
            remainder="passthrough",
        )
        return Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced")),
            ]
        )

    def train(self) -> dict[str, Any]:
        raw_df, self.source = self._load_dataframe()
        data, self.cat_cols, self.num_cols = self._prepare_features(raw_df)
        data["es_retraso"] = data["estado"].isin(["retrasado", "fallido"]).astype(int)

        feature_cols = self.cat_cols + self.num_cols
        X = data[feature_cols]
        y = data["es_retraso"]

        eval_metrics: dict[str, Any] = {
            "evaluado": False,
            "nota": "Se requieren al menos 15 registros con ambas clases para evaluar train/test.",
        }

        if len(data) >= 15 and y.nunique() == 2 and y.value_counts().min() >= 2:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.25, random_state=42, stratify=y
            )
            eval_pipe = self._build_pipeline(self.cat_cols)
            eval_pipe.fit(X_train, y_train)
            y_pred = eval_pipe.predict(X_test)

            roc_auc = None
            if y_test.nunique() == 2:
                classes = list(eval_pipe.classes_)
                y_prob = eval_pipe.predict_proba(X_test)[:, classes.index(1)]
                roc_auc = round(float(roc_auc_score(y_test, y_prob)), 3)

            eval_metrics = {
                "evaluado": True,
                "muestras_entrenamiento": len(X_train),
                "muestras_prueba": len(X_test),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 3),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 3),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 3),
                "roc_auc": roc_auc,
            }

        # Entrenamiento final con el 100% de los datos disponibles
        self.pipeline = self._build_pipeline(self.cat_cols)
        self.pipeline.fit(X, y)
        self.df = data

        total = len(data)
        self.metrics = {
            "fuente_datos": self.source,
            "total_registros": total,
            "estadisticamente_confiable": total >= MIN_SAMPLES_CONFIABLE,
            "minimo_recomendado": MIN_SAMPLES_CONFIABLE,
            "variables_activas": feature_cols,
            "tasa_retraso_historica_pct": round(float(y.mean() * 100), 1),
            "validacion_holdout": eval_metrics,
        }
        return self.metrics

    def ensure_trained(self) -> None:
        if self.pipeline is None:
            self.train()

    def predict_one(
        self,
        municipio: str,
        ruta_id: str,
        fecha_promesa: str,
        tipo_transporte: Optional[str] = None,
        peso_kg: Optional[float] = None,
    ) -> dict[str, Any]:
        self.ensure_trained()
        dt = pd.to_datetime(fecha_promesa, errors="coerce")
        row_dict: dict[str, Any] = {
            "municipio": municipio,
            "ruta_id": ruta_id,
            "dia_semana": int(dt.dayofweek) if pd.notna(dt) else 0,
            "mes": int(dt.month) if pd.notna(dt) else 1,
        }
        if "tipo_transporte" in self.cat_cols:
            row_dict["tipo_transporte"] = tipo_transporte or "desconocido"
        if "peso_kg" in self.num_cols:
            row_dict["peso_kg"] = float(peso_kg or 0.0)

        row_df = pd.DataFrame([row_dict])
        classes = list(self.pipeline.classes_)
        probs = self.pipeline.predict_proba(row_df)[0]
        prob_retraso = float(probs[classes.index(1)]) if 1 in classes else 0.0
        pct = round(prob_retraso * 100, 1)

        riesgo = "Alto" if pct >= 60 else "Medio" if pct >= 30 else "Bajo"
        return {
            "municipio": municipio,
            "ruta_id": ruta_id,
            "fecha_promesa": fecha_promesa,
            "probabilidad_retraso_pct": pct,
            "nivel_riesgo": riesgo,
            "fuente_datos": self.source,
            "estadisticamente_confiable": self.metrics.get("estadisticamente_confiable", False),
        }

    def predict_summary(self, fecha_objetivo: str = "2026-12-20") -> dict[str, Any]:
        self.ensure_trained()
        resumen = []
        for (municipio, ruta_id), grp in self.df.groupby(["municipio", "ruta_id"]):
            pred = self.predict_one(str(municipio), str(ruta_id), fecha_objetivo)
            resumen.append({
                "municipio": pred["municipio"],
                "ruta_id": pred["ruta_id"],
                "muestras_historicas": int(len(grp)),
                "probabilidad_retraso_pct": pred["probabilidad_retraso_pct"],
                "nivel_riesgo": pred["nivel_riesgo"],
            })
        resumen.sort(key=lambda x: x["probabilidad_retraso_pct"], reverse=True)
        return {
            "fuente_datos": self.source,
            "fecha_objetivo": fecha_objetivo,
            "estadisticamente_confiable": self.metrics.get("estadisticamente_confiable", False),
            "predicciones": resumen,
        }


predictor = DelayPredictor()

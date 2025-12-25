from fastapi import FastAPI, UploadFile, Form, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from typing import Literal
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io, base64

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix

app = FastAPI()

# ---------------- CORS ----------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- GLOBAL STATE ----------------
model_obj = None
feature_cols = []
task_type = None
y_plot_actual = None
y_plot_pred = None

# ---------------- ROOT ----------------
@app.get("/")
def root():
    return {"status": "ML Playground API running"}

# ---------------- ANALYZE ----------------
@app.post("/analyze")
async def analyze_dataset(file: UploadFile, label: str = Form(...)):
    try:
        try:
            df = pd.read_csv(file.file)
        except:
            file.file.seek(0)
            df = pd.read_csv(file.file, encoding="latin1")

        if label not in df.columns:
            raise ValueError("Label column not found")

        y = df[label].dropna()
        task = "classification" if y.nunique() <= 2 else "regression"

        return {
            "rows": df.shape[0],
            "columns": df.shape[1],
            "missing_values": int(df.isna().sum().sum()),
            "task_type": task,
            "allowed_models": (
                ["logistic", "rf", "knn", "dt_clf"]
                if task == "classification"
                else ["linear", "ridge", "lasso", "dt_reg"]
            ),
            "class_balance": y.value_counts().to_dict() if task == "classification" else None
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ---------------- TRAIN ----------------
@app.post("/train")
async def train(
    file: UploadFile,
    label: str = Form(...),
    model: Literal[
        "linear", "ridge", "lasso", "dt_reg",
        "logistic", "rf", "knn", "dt_clf"
    ] = Form(...)
):
    global model_obj, feature_cols, task_type
    global y_plot_actual, y_plot_pred

    try:
        try:
            df = pd.read_csv(file.file)
        except:
            file.file.seek(0)
            df = pd.read_csv(file.file, encoding="latin1")

        if label not in df.columns:
            raise ValueError("Label column not found")

        y = pd.to_numeric(df[label], errors="coerce")
        X = df.drop(columns=[label]).select_dtypes(include=["number"])
        data = pd.concat([X, y], axis=1).dropna()

        X, y = data.iloc[:, :-1], data.iloc[:, -1]
        feature_cols = list(X.columns)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        models = {
            "linear": LinearRegression(),
            "ridge": Ridge(),
            "lasso": Lasso(),
            "dt_reg": DecisionTreeRegressor(),
            "logistic": LogisticRegression(max_iter=1000),
            "rf": RandomForestClassifier(),
            "knn": KNeighborsClassifier(),
            "dt_clf": DecisionTreeClassifier(),
        }

        model_obj = models[model]
        task_type = "classification" if model in ["logistic", "rf", "knn", "dt_clf"] else "regression"

        model_obj.fit(X_train, y_train)

        y_plot_actual = y
        y_plot_pred = model_obj.predict(X)

        metric = (
            accuracy_score(y_test, model_obj.predict(X_test))
            if task_type == "classification"
            else mean_squared_error(y_test, model_obj.predict(X_test))
        )

        return {
            "status": "Model trained successfully",
            "task": task_type,
            "features": feature_cols,
            "feature_info": {
                col: {"min": float(X[col].min()), "max": float(X[col].max())}
                for col in feature_cols
            },
            "metric_name": "Accuracy" if task_type == "classification" else "MSE",
            "metric_value": round(float(metric), 4)
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ---------------- PREDICT (FIXED) ----------------
@app.post("/predict")
def predict(payload: dict = Body(...)):
    if model_obj is None:
        raise HTTPException(status_code=400, detail="Train model first")

    values = payload.get("values")

    if not isinstance(values, list):
        raise HTTPException(status_code=400, detail="Invalid input format")

    if len(values) != len(feature_cols):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(feature_cols)} feature values"
        )

    arr = np.array(values, dtype=float).reshape(1, -1)
    pred = model_obj.predict(arr)[0]

    if task_type == "classification" and hasattr(model_obj, "predict_proba"):
        prob = model_obj.predict_proba(arr)[0].max()
        return {
            "prediction": int(pred),
            "confidence": round(float(prob), 3)
        }

    return {"prediction": float(pred)}

# ---------------- GRAPH ----------------
@app.get("/graph")
def graph():
    if y_plot_actual is None:
        raise HTTPException(status_code=400, detail="Train model first")

    plt.figure(figsize=(5, 4))

    if task_type == "regression":
        plt.scatter(y_plot_actual, y_plot_pred)
        plt.plot(
            [y_plot_actual.min(), y_plot_actual.max()],
            [y_plot_actual.min(), y_plot_actual.max()],
            linestyle="--"
        )
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
    else:
        cm = confusion_matrix(y_plot_actual, y_plot_pred)
        plt.imshow(cm, cmap="Blues")
        plt.colorbar()

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)

    return {"image": base64.b64encode(buf.read()).decode()}

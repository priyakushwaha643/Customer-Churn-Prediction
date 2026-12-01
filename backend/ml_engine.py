from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

TARGET = "Churn"
DROP_COLUMNS = ["CustomerID", TARGET, "Churn_Yes"]
NUMERIC = ["Tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Gender", "Contract", "InternetService", "PaymentMethod"]

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # Normalize IBM dataset column names
    df = df.rename(columns={
        "customerID": "CustomerID",
        "gender": "Gender",
        "tenure": "Tenure"
    })
    required = set(NUMERIC + CATEGORICAL + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(sorted(missing)))
    df = df.copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().str.title()
    df = df[df[TARGET].isin(["Yes", "No"])]
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL:
        df[col] = df[col].fillna("Unknown").astype(str)
    df = df.dropna(subset=NUMERIC)
    if len(df) < 4 or df[TARGET].nunique() < 2:
        raise ValueError("At least 4 valid rows and both Churn classes (Yes/No) are required.")
    return df

def train_model(path=DATA_PATH):
    df = load_data(path)
    X = df[NUMERIC + CATEGORICAL]
    y = (df[TARGET] == "Yes").astype(int)
    counts = y.value_counts()
    can_split = len(df) >= 10 and counts.min() >= 2
    if can_split:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
    else:
        X_train, y_train = X, y
        X_test, y_test = X, y

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0,1]).tolist(),
        "rows": int(len(df)),
        "churn_count": int((y == 1).sum()),
        "retained_count": int((y == 0).sum()),
        "evaluation_note": (
            "Hold-out evaluation on a very small dataset; metrics are highly unstable."
            if can_split and len(df) < 100 else
            "Training-set metrics only; too few rows/classes for a reliable hold-out split."
            if not can_split else
            "Hold-out evaluation; validate on a larger independent dataset before business use."
        )
    }
    return model, metrics, df

def predict_one(model, customer):
    row = pd.DataFrame([customer])
    probability = float(model.predict_proba(row)[0][1])
    prediction = int(probability >= 0.5)
    return {
        "prediction": "Likely to Churn" if prediction else "Likely to Stay",
        "churn_probability": probability,
        "risk": "High" if probability >= 0.7 else "Medium" if probability >= 0.4 else "Low"
    }

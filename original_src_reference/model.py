import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# =============== ===================== ========================
# 1. LOAD DATA
# =============== ===================== ========================

df = pd.read_csv("FILTER_PATH")


# ============================================================
# 2. FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["Churn", "Churn_Yes"])

y = df["Churn_Yes"]


# ========== =============== ================== =================
# 3. CATEGORICAL COLUMNS
# ========= ================= ================== ================

categorical_cols = [
    "Contract",
    "PaymentMethod"
]


# ============= ====================== =========================
# 4. PREPROCESSING
# ============== ===================== =========================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_cols
        )
    ],
    remainder="passthrough"
)


# ================= ==================== =======================
# 5. TRAIN TEST SPLIT
# ================= ===================== ======================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ================== ===================== =====================
# 6. ENCODE DATA
# ================= ====================== =====================

X_train = preprocessor.fit_transform(X_train)

X_test = preprocessor.transform(X_test)


# ================= ======================= ====================
# 7. CREATE LOGISTIC REGRESSION MODEL
# ================ ======================= =====================

model = LogisticRegression(max_iter=1000)


# ================= ===================== ======================
# 8. TRAIN MODEL
# =============== ====================== =======================

model.fit(X_train, y_train)


# ================ =================== =========================
# 9. PREDICTION
# =============== ===================== ========================

y_pred = model.predict(X_test)


# ================= ===================== ======================
# 10. ACCURACY
# ============== ======================= =======================

accuracy = accuracy_score(y_test, y_pred)

print(
    "Logistic Regression Accuracy:",
    f"{accuracy * 100:.2f}%"
)
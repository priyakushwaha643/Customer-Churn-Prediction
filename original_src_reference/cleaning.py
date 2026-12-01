import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from configure import DATA_PATH, FIGE_SIZE


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)
df = df.rename(columns={
    "customerID": "CustomerID",
    "gender": "Gender",
    "tenure": "Tenure"
})

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df = df.dropna(subset=["TotalCharges"])

df["Churn"] = df["Churn"].astype(str).str.strip().str.title()

df = df[df["Churn"].isin(["Yes", "No"])]

print("Original Data:")
print(df.head())

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# ============================================================
# 2. BASIC DATA CHECK
# ============================================================

print("\nShape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nData Types:")
print(df.dtypes)


# ============================================================
# 3. CHECK CATEGORICAL COLUMNS
# ============================================================

categorical_cols = [
    "Gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]

for col in categorical_cols:
    print("\n", col)
    print(df[col].unique())


# ============================================================
# 4. REMOVE CUSTOMER ID
# ============================================================

df = df.drop("CustomerID", axis=1)

# ============================================================
# 5. EDA — CHURN BY CONTRACT
# ============================================================

churn_by_contract = (
    df.groupby("Contract")["Churn"]
    .value_counts()
)

print("\nChurn By Contract:")
print(churn_by_contract)

# ============================================================
# 6. CONVERT CHURN INTO NUMERICAL VALUE
# ============================================================

df["Churn_Yes"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# ============================================================
# 7. CORRELATION — TENURE VS CHURN
# ============================================================

correlation = df["Tenure"].corr(df["Churn_Yes"])

print("\nTENURE VS CHURN")
print("Correlation:", correlation)

if correlation < 0:
    print("Higher tenure is associated with lower churn.")

elif correlation > 0:
    print("Higher tenure is associated with higher churn.")

else:
    print("No linear relationship between tenure and churn.")


# ============================================================
# 8. BOXPLOT — MONTHLY CHARGES VS CHURN
# ============================================================

# plt.figure(figsize=FIGE_SIZE)

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.savefig("MONTHLY_CHARGES_VS_CHURN_PLOT_PATH")
plt.show()
plt.close()

# ============================================================
# 9. ONE-HOT ENCODING
# ============================================================

df_encoded = pd.get_dummies(
    df,
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

print("\nEncoded Data:")
print(df_encoded.head())

print("\nEncoded Data Types:")
print(df_encoded.dtypes)


# ============================================================
# 10. CREATE X AND Y
# ============================================================

X = df_encoded.drop(columns=["Churn", "Churn_Yes"])
y = df_encoded["Churn_Yes"]


print("\nX Shape:")
print(X.shape)

print("\ny Shape:")
print(y.shape)


# ============================================================
# 11. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:")
print(X_train.shape)

print("\nTesting Data:")
print(X_test.shape)


# ============================================================
# 12. CREATE LOGISTIC REGRESSION MODEL
# ============================================================

model = LogisticRegression(
    max_iter=1000
)


# ============================================================
# 13. TRAIN MODEL
# ============================================================

# ============================================================
# 13. FEATURE SCALING + MODEL TRAINING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(
    max_iter=2000
)

model.fit(
    X_train_scaled,
    y_train
)

print("Model Training Completed!")


# ============================================================
# 14. PREDICTION
# ============================================================

y_pred = model.predict(X_test_scaled)


print("\nActual Values:")
print(y_test.head())

print("\nPredicted Values:")
print(y_pred[:5])


# ============================================================
# 15. MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)


print("\n================================")
print("       MODEL EVALUATION")
print("================================")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)


# ============================================================
# 16. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# 17. CONFUSION MATRIX VISUALIZATION
# ============================================================

plt.figure(figsize=FIGE_SIZE)

sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()


# ============================================================
# 18. SAVE CLEANED DATA
# ============================================================

OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "cleaned_customer_churn.csv"
)




from pathlib import Path

# Project ke andar data folder ka correct path
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Folder nahi hai toh automatically create hoga
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Cleaned dataset save karo
OUTPUT_PATH = DATA_DIR / "cleaned_customer_churn.csv"

df.to_csv(OUTPUT_PATH, index=False)

print("Cleaned dataset saved successfully!")
print("Saved at:", OUTPUT_PATH)

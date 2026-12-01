# Customer Churn Prediction & Revenue Forecasting System

A local full-stack demonstration with:
- Python machine-learning backend (FastAPI + scikit-learn)
- Interactive browser dashboard (Streamlit + Plotly)
- Customer churn prediction form
- Overview charts, confusion matrix, and downloadable customer data

## Requirements
- Windows 10/11
- Python 3.10–3.12 recommended
- Internet connection for the first dependency installation

## Run on Windows (easy method)
1. Extract this ZIP folder.
2. Open the extracted `Customer_Churn_Prediction_Full_Project` folder.
3. Double-click `run.bat`.
4. Wait for installation and startup.
5. Open the dashboard at **http://localhost:8501** in Chrome.
6. API documentation is at **http://127.0.0.1:8000/docs**.

Keep both command windows open while using the dashboard. Close them to stop the app.

## Run manually in VS Code
Open a terminal in this folder and run:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Terminal 1 — start the ML backend:
```powershell
uvicorn backend.api:app --reload
```

Terminal 2 — start the dashboard:
```powershell
streamlit run app.py
```

Then visit http://localhost:8501.

## API endpoints
- `GET /health` — backend status
- `GET /metrics` — model evaluation summary
- `GET /customers` — dataset rows
- `POST /predict` — predict churn for one customer
- `GET /docs` — interactive Swagger API documentation

## Dataset and important limitation
The project preserves the uploaded CSV dataset. It contains only **10 sample customer records**. That is far too little data for reliable model training, evaluation, or business decisions. The displayed scores are only a demonstration. For meaningful evaluation, use a larger, representative dataset with enough examples of both churn classes.

The model uses a scikit-learn Pipeline with numeric imputation/scaling, categorical imputation/one-hot encoding, and Logistic Regression. The target is `Churn` (Yes/No). The prediction threshold is 0.50.

## CSV format
Your replacement dataset should contain these columns:
`CustomerID, Gender, Tenure, MonthlyCharges, TotalCharges, Contract, InternetService, PaymentMethod, Churn`

Expected category values:
- Gender: Male / Female
- Contract: Month-to-month / One year / Two year
- InternetService: DSL / Fiber optic / No
- PaymentMethod: Electronic check / Credit card / Bank transfer / Mailed check
- Churn: Yes / No

Do not include personal customer information in a demo or public deployment.

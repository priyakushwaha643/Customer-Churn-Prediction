@echo off
title Customer Churn Prediction System
echo Starting Customer Churn Prediction System...
if not exist .venv (
  python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
start "Churn ML Backend" cmd /k "call .venv\Scripts\activate && uvicorn backend.api:app --reload"
timeout /t 4 /nobreak >nul
start "Churn Dashboard" cmd /k "call .venv\Scripts\activate && streamlit run app.py"
echo.
echo Backend: http://127.0.0.1:8000
echo API docs: http://127.0.0.1:8000/docs
echo Dashboard: http://localhost:8501
pause

from pathlib import Path 

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FILTER_PATH = BASE_DIR / "data" / "cleaned_customer_churn.csv"
FIGE_SIZE = (8,5)
MONTHLY_CHARGES_VS_CHURN_PLOT_PATH = BASE_DIR / "src"/  "monthly_charges_vs_churn.png"
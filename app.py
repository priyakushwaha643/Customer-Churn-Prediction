import streamlit as st
import pandas as pd
import os
import requests
import plotly.express as px
import plotly.graph_objects as go

API = os.getenv("API_URL")

if not API:
    try:
        API = st.secrets["API_URL"]
    except (KeyError, FileNotFoundError):
        API = "http://127.0.0.1:8000"

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📊", layout="wide")


st.markdown("""
<style>
/* Main dashboard background */
.stApp {
    background-color: #F4F7FC;
    color: #17243A;
}

/* Main content spacing */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Dark sidebar */
[data-testid="stSidebar"] {
    background-color: #17243A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* KPI cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E5EAF2;
    box-shadow: 0 3px 12px rgba(20, 35, 60, 0.05);
}

/* Page headings */
h1, h2, h3 {
    color: #17243A;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 42px;
}

/* Hero section */
.hero {
    background: linear-gradient(110deg, #17243A, #28558A);
    padding: 28px 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    font-size: 2rem;
}

.hero p {
    color: #DCE7F7;
    margin-bottom: 0;
}
</style>
""", unsafe_allow_html=True)


# Sidebar navigation
with st.sidebar:
    st.title("🧠 Churn AI")
    st.caption("Customer Intelligence Platform")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "Analytics",
            "AI Prediction",
            "Customers",
            "Revenue Forecast"
        ]
    )

    st.divider()
    st.caption("AI-Powered Customer Retention")
    st.caption("Version 2.0")



@st.cache_data(ttl=10)
def get_api(path):
    r = requests.get(f"{API}/{path}", timeout=4)
    r.raise_for_status()
    return r.json()

st.markdown('<div class="hero"><h1>Customer Churn Intelligence</h1><p>Machine-learning powered customer retention dashboard</p></div>', unsafe_allow_html=True)
try:
    health = get_api("health")
    if not health.get("model_loaded"):
        st.error("The ML model has not loaded. Start the backend API first.")
        st.stop()
    metrics = get_api("metrics")
    records = get_api("customers")
except Exception:
    st.error("Cannot connect to the Python ML backend. Start the backend first using run.bat or the instructions in README.md.")
    st.code("uvicorn backend.api:app --reload")
    st.stop()

df = pd.DataFrame(records)

churn_rate = (
    metrics["churn_count"] /
    max(metrics["rows"], 1) * 100
)

# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.title("📊 Dashboard Overview")
    st.caption("Your customer retention performance at a glance.")

    a, b, c, d = st.columns(4)

    a.metric("Total Customers", f'{metrics["rows"]:,}')
    b.metric("Churned Customers", f'{metrics["churn_count"]:,}')
    c.metric("Customer Churn Rate", f"{churn_rate:.1f}%")
    d.metric("Model Accuracy", f'{metrics["accuracy"]*100:.1f}%')

    st.caption(metrics["evaluation_note"])

    left, right = st.columns(2)

    with left:
        counts = df["Churn"].value_counts().rename_axis(
            "Customer Status"
        ).reset_index(name="Customers")

        fig = px.pie(
            counts,
            names="Customer Status",
            values="Customers",
            hole=0.55,
            title="Customer Churn Distribution",
            color="Customer Status",
            color_discrete_map={
                "Yes": "#ef6b73",
                "No": "#3b9b83"
            }
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        contract = df.groupby(
            ["Contract", "Churn"]
        ).size().reset_index(name="Customers")

        fig = px.bar(
            contract,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group",
            title="Churn by Contract Type"
        )
        st.plotly_chart(fig, use_container_width=True)


# ==========================================
# PAGE 2: ANALYTICS
# ==========================================


elif page == "Analytics":

    st.title("📈 Customer Analytics")
    st.caption("Explore customer behavior and churn patterns.")

    # STEP 1: Interactive filters
    col1, col2 = st.columns(2)

    with col1:
        selected_contract = st.multiselect(
            "Select Contract Type",
            options=df["Contract"].unique(),
            default=df["Contract"].unique()
        )

    with col2:
        selected_churn = st.multiselect(
            "Select Customer Status",
            options=df["Churn"].unique(),
            default=df["Churn"].unique()
        )

    # STEP 2: Apply filters
    filtered_df = df[
        (df["Contract"].isin(selected_contract)) &
        (df["Churn"].isin(selected_churn))
    ]

    st.write("Filtered Customers:", len(filtered_df))

    # STEP 3: Tenure chart
    fig = px.histogram(
        filtered_df,
        x="Tenure",
        color="Churn",
        nbins=12,
        title="Customer Tenure Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    # STEP 4: Monthly charges chart
    fig = px.box(
        filtered_df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        title="Monthly Charges vs Churn"
    )
    st.plotly_chart(fig, use_container_width=True)

    # STEP 5: Confusion matrix
    cm = metrics["confusion_matrix"]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted Stay", "Predicted Churn"],
            y=["Actual Stay", "Actual Churn"],
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues"
        )
    )

    fig.update_layout(title="Model Confusion Matrix")
    st.plotly_chart(fig, use_container_width=True)

    

# ==========================================
# PAGE 3: AI PREDICTION
# ==========================================

elif page == "AI Prediction":

    st.title("🤖 AI Churn Prediction")
    st.caption("Enter customer information to estimate churn risk.")

    with st.form("prediction_form"):

        x1, x2, x3 = st.columns(3)

        with x1:
            tenure = st.number_input(
                "Tenure (months)",
                min_value=0.0,
                max_value=120.0,
                value=12.0
            )

            monthly = st.number_input(
                "Monthly charges",
                min_value=0.0,
                value=70.0
            )

            total = st.number_input(
                "Total charges",
                min_value=0.0,
                value=840.0
            )

        with x2:
            gender = st.selectbox("Gender", ["Male", "Female"])

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            internet = st.selectbox(
                "Internet service",
                ["Fiber optic", "DSL", "No"]
            )

        with x3:
            payment = st.selectbox(
                "payment_methods" ,[
    "Electronic check",
    "Credit card (automatic)",
    "Bank transfer (automatic)",
    "Mailed check"
]
                
            )
            

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            type="primary",
            use_container_width=True
        )

    
    if submitted:

        payload = {
            "Tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Gender": gender,
            "Contract": contract,
            "InternetService": internet,
            "PaymentMethod": payment
        }

        try:
            result = requests.post(
                f"{API}/predict",
                json=payload,
                timeout=10
            )

            result.raise_for_status()
            out = result.json()

            st.divider()

            p1, p2, p3 = st.columns(3)

            p1.metric("Prediction", out["prediction"])

            p2.metric(
                "Churn Probability",
                f'{out["churn_probability"]*100:.1f}%'
            )

            p3.metric("Risk Level", out["risk"])

            st.progress(out["churn_probability"])

            if out["risk"] == "High":
                st.warning("High churn risk detected.")

            elif out["risk"] == "Medium":
                st.info("Moderate churn risk detected.")

            else:
                st.success("Low churn risk detected.")

        except requests.HTTPError as e:

            try:
                error_detail = e.response.json()
            except (ValueError, AttributeError):
                error_detail = (
                    e.response.text
                    if e.response is not None
                    else str(e)
                )

            st.error(f"API Error: {error_detail}")

        except requests.RequestException as e:

            st.error(f"Prediction failed: {e}")





# ==========================================
# PAGE 4: CUSTOMERS
# ==========================================


elif page == "Customers":

    st.title("👥 Customer Management")
    st.caption("Search, filter and manage customer records.")

    # STEP 1: Search customer
    search = st.text_input(
        "🔍 Search Customer",
        placeholder="Enter customer ID..."
    )

    # STEP 2: Filters
    col1, col2 = st.columns(2)

    with col1:
        churn_filter = st.selectbox(
            "Filter by Churn",
            ["All", "Yes", "No"]
        )

    with col2:
        contract_filter = st.selectbox(
            "Filter by Contract",
            ["All"] + sorted(df["Contract"].dropna().unique().tolist())
        )

    # STEP 3: Apply filters
    customer_df = df.copy()

    if "customerID" in customer_df.columns:
        customer_df = customer_df[
            customer_df["customerID"].astype(str).str.contains(
                search, case=False, na=False
            )
        ]

    if churn_filter != "All":
        customer_df = customer_df[
            customer_df["Churn"] == churn_filter
        ]

    if contract_filter != "All":
        customer_df = customer_df[
            customer_df["Contract"] == contract_filter
        ]

    # STEP 4: Display results
    st.metric("Matching Customers", len(customer_df))

    st.dataframe(
        customer_df,
        use_container_width=True,
        hide_index=True
    )

    # STEP 5: Download filtered data
    st.download_button(
        "📥 Download Filtered CSV",
        customer_df.to_csv(index=False),
        "filtered_customer_data.csv",
        "text/csv"
    )



# ==========================================
# PAGE 5: REVENUE FORECAST
# ==========================================


elif page == "Revenue Forecast":

    st.title("💰 Revenue Analysis")
    st.caption("Understand customer revenue and billing performance.")

    # STEP 1: Calculate revenue metrics

    total_mrr = df["MonthlyCharges"].sum()

    avg_monthly = df["MonthlyCharges"].mean()

    total_revenue = df["TotalCharges"].sum()

    avg_tenure = df["Tenure"].mean()

    # STEP 2: Display KPI cards

    a, b, c, d = st.columns(4)

    a.metric("Total Monthly Revenue", f"${total_mrr:,.2f}")

    b.metric("Average Monthly Charges", f"${avg_monthly:,.2f}")

    c.metric("Total Customer Charges", f"${total_revenue:,.2f}")

    d.metric("Average Tenure", f"{avg_tenure:.1f} months")

    st.divider()

    # STEP 3: Revenue by churn status

    revenue_by_churn = (
        df.groupby("Churn")["MonthlyCharges"]
        .sum()
        .reset_index()
    )

    fig = px.bar(
        revenue_by_churn,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        title="Monthly Revenue by Customer Churn Status",
        labels={
            "Churn": "Customer Status",
            "MonthlyCharges": "Monthly Revenue"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    # STEP 4: Revenue distribution

    fig = px.histogram(
        df,
        x="MonthlyCharges",
        nbins=15,
        title="Monthly Charges Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "This module presents revenue analysis using available "
        "customer billing data. Future revenue forecasting "
        "requires historical time-based revenue records."
    )


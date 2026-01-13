import streamlit as st
import pandas as pd
import joblib
import math

# -------------------------
# Load model assets
# -------------------------
MODEL_PATH = "xgb_model.pkl"
THRESHOLD_PATH = "threshold.pkl"
COLUMNS_PATH = "columns.pkl"

model = joblib.load(MODEL_PATH)
threshold = float(joblib.load(THRESHOLD_PATH))
columns = joblib.load(COLUMNS_PATH)

st.set_page_config(page_title="Loan Default Predictor", page_icon="💰", layout="wide")

# -------------------------
# Helper Functions
# -------------------------
def calculate_emi(principal: float, annual_rate_percent: float, term_months: int) -> float:
    """Calculate EMI using standard formula"""
    if term_months <= 0:
        return 0.0

    r = (annual_rate_percent / 100.0) / 12.0  # monthly rate
    n = term_months

    if r == 0:
        return principal / n

    numerator = principal * r * ((1 + r) ** n)
    denominator = ((1 + r) ** n) - 1

    if denominator == 0:
        return principal / n

    return numerator / denominator


def calculate_dti(loan_amount: float, income_annual: float, annual_rate_percent: float, term_months: int) -> float:
    """Calculate Debt-to-Income ratio"""
    monthly_income = income_annual / 12.0
    emi = calculate_emi(loan_amount, annual_rate_percent, term_months)
    return float(emi / (monthly_income + 1e-9))


def preprocess(data: dict) -> pd.DataFrame:
    """Preprocess input data for model prediction"""
    df = pd.DataFrame([data])

    # Binary encoding
    binary_map = {"Yes": 1, "No": 0}
    for col in ["HasMortgage", "HasDependents", "HasCoSigner"]:
        df[col] = df[col].map(binary_map).fillna(0).astype(int)

    # Auto-calculate DTI if missing
    if pd.isna(df.loc[0, "DTIRatio"]):
        df.loc[0, "DTIRatio"] = calculate_dti(
            loan_amount=float(df.loc[0, "LoanAmount"]),
            income_annual=float(df.loc[0, "Income"]),
            annual_rate_percent=float(df.loc[0, "InterestRate"]),
            term_months=int(df.loc[0, "LoanTerm"]),
        )

    # Feature engineering
    df["Income_per_Loan"] = df["Income"] / (df["LoanAmount"] + 1)
    df["Credit_per_Loan"] = df["CreditScore"] / (df["LoanAmount"] + 1)
    df["Employment_Stability"] = df["MonthsEmployed"] / (df["Age"] * 12 + 1)

    # One-hot encoding
    df = pd.get_dummies(df)

    # Align with training columns
    df = df.reindex(columns=columns, fill_value=0)

    return df


# -------------------------
# Streamlit UI
# -------------------------
st.title("💰 Loan Default Risk Predictor")
st.markdown("Enter borrower details to predict loan default risk")

st.divider()

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Personal Information")
    age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
    income = st.number_input("Annual Income ($)", min_value=1000.0, value=50000.0, step=1000.0)
    education = st.selectbox("Education Level", 
                            ["High School", "Bachelor's", "Master's", "PhD"])
    employment_type = st.selectbox("Employment Type", 
                                   ["Full-time", "Part-time", "Self-employed", "Unemployed"])
    months_employed = st.number_input("Months Employed", min_value=0, max_value=600, value=24, step=1)
    marital_status = st.selectbox("Marital Status", 
                                 ["Single", "Married", "Divorced"])
    has_dependents = st.selectbox("Has Dependents?", ["No", "Yes"])

with col2:
    st.subheader("💳 Loan & Credit Information")
    loan_amount = st.number_input("Loan Amount ($)", min_value=1000.0, value=10000.0, step=1000.0)
    loan_purpose = st.selectbox("Loan Purpose", 
                               ["Auto", "Business", "Education", "Home", "Other"])
    interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=60.0, value=5.0, step=0.1)
    loan_term = st.number_input("Loan Term (months)", min_value=6, max_value=360, value=36, step=1)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650, step=1)
    num_credit_lines = st.number_input("Number of Credit Lines", min_value=0, max_value=50, value=2, step=1)
    has_mortgage = st.selectbox("Has Mortgage?", ["No", "Yes"])
    has_cosigner = st.selectbox("Has Co-Signer?", ["No", "Yes"])

st.divider()

# Calculate EMI and DTI for display
emi = calculate_emi(loan_amount, interest_rate, loan_term)
dti = calculate_dti(loan_amount, income, interest_rate, loan_term)

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.metric("Monthly EMI", f"${emi:,.2f}")
with col_b:
    st.metric("Debt-to-Income Ratio", f"{dti:.2%}")
with col_c:
    st.metric("Monthly Income", f"${income/12:,.2f}")

st.divider()

# Predict button
if st.button("🔍 Predict Default Risk", type="primary", use_container_width=True):
    # Prepare input data
    input_data = {
        "Age": age,
        "Income": income,
        "LoanAmount": loan_amount,
        "CreditScore": credit_score,
        "MonthsEmployed": months_employed,
        "NumCreditLines": num_credit_lines,
        "InterestRate": interest_rate,
        "LoanTerm": loan_term,
        "DTIRatio": dti,
        "Education": education,
        "EmploymentType": employment_type,
        "MaritalStatus": marital_status,
        "HasMortgage": has_mortgage,
        "HasDependents": has_dependents,
        "LoanPurpose": loan_purpose,
        "HasCoSigner": has_cosigner
    }

    # Preprocess and predict
    X = preprocess(input_data)
    prob_default = float(model.predict_proba(X)[0][1])
    
    # Decision
    decision = "❌ REJECT" if prob_default >= threshold else "✅ APPROVE"
    
    # Risk level
    if prob_default >= 0.7:
        risk = "🔴 High Risk"
        risk_color = "red"
    elif prob_default >= 0.4:
        risk = "🟡 Medium Risk"
        risk_color = "orange"
    else:
        risk = "🟢 Low Risk"
        risk_color = "green"

    # Display results
    st.success("Prediction Complete!")
    
    result_col1, result_col2, result_col3 = st.columns(3)
    
    with result_col1:
        st.metric("Default Probability", f"{prob_default:.1%}")
    
    with result_col2:
        st.metric("Decision", decision)
    
    with result_col3:
        st.markdown(f"### {risk}")
    
    # Progress bar for risk visualization
    st.progress(prob_default)
    
    st.info(f"**Threshold Used:** {threshold:.1%} | Probabilities above this threshold result in rejection.")

# Footer
st.divider()
st.caption("💡 This model predicts the likelihood of loan default based on borrower characteristics.")

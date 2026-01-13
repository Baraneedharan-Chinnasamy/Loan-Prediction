from fastapi import FastAPI
from pydantic import BaseModel, Field
from enum import Enum
import pandas as pd
import joblib
import math
from typing import Optional

# -------------------------
# Load model assets
# -------------------------
MODEL_PATH = "xgb_model.pkl"
THRESHOLD_PATH = "threshold.pkl"
COLUMNS_PATH = "columns.pkl"

model = joblib.load(MODEL_PATH)
threshold = float(joblib.load(THRESHOLD_PATH))
columns = joblib.load(COLUMNS_PATH)

app = FastAPI(title="Loan Default Risk API", version="1.0")


# -------------------------
# Dropdown Enums (Swagger)
# -------------------------
class EducationEnum(str, Enum):
    High_School = "High School"
    Bachelors = "Bachelor's"
    Masters = "Master's"
    PhD = "PhD"


class EmploymentTypeEnum(str, Enum):
    Full_time = "Full-time"
    Part_time = "Part-time"
    Self_employed = "Self-employed"
    Unemployed = "Unemployed"


class MaritalStatusEnum(str, Enum):
    Single = "Single"
    Married = "Married"
    Divorced = "Divorced"


class LoanPurposeEnum(str, Enum):
    Auto = "Auto"
    Business = "Business"
    Education = "Education"
    Home = "Home"
    Other = "Other"


class YesNoEnum(str, Enum):
    Yes = "Yes"
    No = "No"
# -------------------------
# Input Schema
# -------------------------
class LoanInput(BaseModel):
    Age: int = Field(..., ge=18, le=100, description="Borrower age in years")
    Income: float = Field(..., gt=0, description="Annual income")
    LoanAmount: float = Field(..., gt=0, description="Loan principal amount")
    CreditScore: int = Field(..., ge=300, le=900, description="Credit bureau score")
    MonthsEmployed: int = Field(..., ge=0, le=600, description="Employment duration in months")
    NumCreditLines: int = Field(..., ge=0, le=50, description="Number of existing credit lines")
    InterestRate: float = Field(..., ge=0, le=60, description="Annual interest rate %")
    LoanTerm: int = Field(..., ge=6, le=360, description="Loan term in months")

    # Optional: if not given, we compute it
    DTIRatio: Optional[float] = Field(
        default=None,
        ge=0,
        le=5,
        description="Debt-to-Income Ratio (monthly debt / monthly income). If omitted, system calculates it."
    )
    Education: EducationEnum = Field(..., description="Highest level of education")
    EmploymentType: EmploymentTypeEnum = Field(..., description="Type of employment")
    MaritalStatus: MaritalStatusEnum = Field(..., description="Marital status")
    HasMortgage: YesNoEnum = Field(..., description="Does borrower have an existing mortgage?")
    HasDependents: YesNoEnum = Field(..., description="Does borrower have dependents?")
    LoanPurpose: LoanPurposeEnum = Field(..., description="Purpose of the loan")
    HasCoSigner: YesNoEnum = Field(..., description="Does the loan have a co-signer?")
# -------------------------
# Helper: EMI + DTI
# -------------------------
def calculate_emi(principal: float, annual_rate_percent: float, term_months: int) -> float:
    """
    Standard EMI formula:
    EMI = P * r * (1+r)^n / ((1+r)^n - 1)
    where r = monthly interest rate
    """
    if term_months <= 0:
        return 0.0

    r = (annual_rate_percent / 100.0) / 12.0  # monthly rate
    n = term_months

    # If interest rate is 0, EMI = principal / n
    if r == 0:
        return principal / n

    numerator = principal * r * ((1 + r) ** n)
    denominator = ((1 + r) ** n) - 1

    if denominator == 0:
        return principal / n

    return numerator / denominator


def calculate_dti(loan_amount: float, income_annual: float, annual_rate_percent: float, term_months: int) -> float:
    """
    Realistic DTI approximation:
    DTI = (estimated EMI) / (monthly income)
    """
    monthly_income = income_annual / 12.0
    emi = calculate_emi(loan_amount, annual_rate_percent, term_months)

    # Avoid division by zero
    return float(emi / (monthly_income + 1e-9))
# -------------------------
# Preprocess
# -------------------------
def preprocess(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])

    # Convert enum objects to strings (safety)
    for col in ["Education", "EmploymentType", "MaritalStatus", "LoanPurpose", "HasMortgage", "HasDependents", "HasCoSigner"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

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
# Routes
# -------------------------
@app.get("/")
def home():
    return {
        "message": "Loan Default Risk API is running",
        "docs": "/docs"
    }


@app.post("/predict")
def predict_loan_default(payload: LoanInput):
    data = payload.model_dump()
    X = preprocess(data)

    prob_default = float(model.predict_proba(X)[0][1])
    decision = "Reject" if prob_default >= threshold else "Approve"

    # Risk bands
    if prob_default >= 0.7:
        risk = "High Risk"
    elif prob_default >= 0.4:
        risk = "Medium Risk"
    else:
        risk = "Low Risk"

    return {
        "default_probability": round(prob_default, 4),
        "threshold_used": round(threshold, 4),
        "decision": decision,
        "risk_level": risk
    }

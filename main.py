#Bank Customer Churn Analytics Platform
from fastapi import FastAPI, Request, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.exception_handlers import http_exception_handler
from starlette.exceptions import HTTPException as StarletteHTTPException
import pandas as pd
import numpy as np
import joblib
import math
import os
import json
import warnings
warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="Churn Analytics Platform", version="2.0")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE, "templates"))

@app.exception_handler(StarletteHTTPException)
async def custom_404_handler(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        return JSONResponse(status_code=404, content={"error": "Not found", "path": str(request.url)})
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": f"Internal server error: {str(exc)}"})


# ── Load data & model once at startup
df_full = pd.read_csv(os.path.join(BASE, "data", "bank_customers_with_predictions.csv"))
model   = joblib.load(os.path.join(BASE, "models", "xgboost_churn_model.pkl"))
feature_names = joblib.load(os.path.join(BASE, "models", "feature_names.pkl"))

RISK_COLORS = {
    "Critical": "#dc2626",
    "High":     "#f97316",
    "Medium":   "#eab308",
    "Low":      "#16a34a",
}


def apply_filters(segments=None, locations=None):
    df = df_full.copy()
    if segments:
        seg_map = {0: "Corporate", 1: "Priority", 2: "Retail", 3: "SME"}
        seg_names = [seg_map.get(int(s), s) if str(s).isdigit() else s for s in segments]
        # handle both encoded and string
        if df['segment'].dtype in [int, float]:
            rev = {"Corporate": 0, "Priority": 1, "Retail": 2, "SME": 3}
            seg_vals = [rev.get(s, s) for s in seg_names]
            df = df[df['segment'].isin(seg_vals)]
        else:
            df = df[df['segment'].isin(seg_names)]
    if locations:
        loc_map = {0: "Barishal", 1: "Chittagong", 2: "Dhaka", 3: "Khulna", 4: "Mymensingh", 5: "Rajshahi", 6: "Sylhet"}
        loc_names = [loc_map.get(int(l), l) if str(l).isdigit() else l for l in locations]
        if df['location'].dtype in [int, float]:
            rev = {v: k for k, v in loc_map.items()}
            loc_vals = [rev.get(l, l) for l in loc_names]
            df = df[df['location'].isin(loc_vals)]
        else:
            df = df[df['location'].isin(loc_names)]
    return df


#PAGES
@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="base.html", context={"page": "dashboard"})

@app.get("/risk-explorer", response_class=HTMLResponse)
async def risk_explorer(request: Request):
    return templates.TemplateResponse(request=request, name="base.html", context={"page": "risk"})

@app.get("/segment-analysis", response_class=HTMLResponse)
async def segment_analysis(request: Request):
    return templates.TemplateResponse(request=request, name="base.html", context={"page": "segment"})

@app.get("/predict", response_class=HTMLResponse)
async def predict_page(request: Request):
    return templates.TemplateResponse(request=request, name="base.html", context={"page": "predict"})


#API 
@app.get("/api/kpis")
async def get_kpis():
    df = df_full.copy()
    total    = len(df)
    churned  = int(df['churned'].sum())
    rate     = round(churned / total * 100, 2)
    rev_risk = round(df[df['risk_tier'].isin(['High', 'Critical'])]['account_balance'].sum(), 2)
    critical = int((df['risk_tier'] == 'Critical').sum())
    high     = int((df['risk_tier'] == 'High').sum())
    avg_prob = round(float(df['churn_probability'].mean()) * 100, 1)
    return {
        "total": total, "churned": churned, "churn_rate": rate,
        "revenue_at_risk": rev_risk, "critical": critical,
        "high": high, "avg_churn_prob": avg_prob,
    }


@app.get("/api/charts/segment-churn")
async def chart_segment_churn():
    df = df_full.copy()
    seg_map = {0: "Corporate", 1: "Priority", 2: "Retail", 3: "SME"}
    if df['segment'].dtype in [int, float, np.int64]:
        df['segment_name'] = df['segment'].map(seg_map)
    else:
        df['segment_name'] = df['segment']
    data = df.groupby('segment_name').agg(total=('churned','count'), churned=('churned','sum')).reset_index()
    data['churn_rate'] = (data['churned'] / data['total'] * 100).round(1)
    return data.rename(columns={'segment_name':'segment'}).to_dict(orient='records')


@app.get("/api/charts/risk-distribution")
async def chart_risk():
    df = df_full.copy()
    data = df['risk_tier'].value_counts().reset_index()
    data.columns = ['risk_tier', 'count']
    order = ['Critical', 'High', 'Medium', 'Low']
    data['risk_tier'] = pd.Categorical(data['risk_tier'], categories=order, ordered=True)
    data = data.sort_values('risk_tier')
    return data.to_dict(orient='records')


@app.get("/api/charts/tenure-churn")
async def chart_tenure():
    df = df_full.copy()
    df['tenure_group'] = pd.cut(df['tenure_months'],
        bins=[0, 12, 24, 48, 72, 200],
        labels=['0–1yr', '1–2yr', '2–4yr', '4–6yr', '6+yr'])
    data = df.groupby('tenure_group', observed=True).agg(
        total=('churned','count'), churned=('churned','sum')).reset_index()
    data['churn_rate'] = (data['churned'] / data['total'] * 100).round(1)
    data['tenure_group'] = data['tenure_group'].astype(str)
    return data.to_dict(orient='records')


@app.get("/api/charts/location-risk")
async def chart_location():
    df = df_full.copy()
    loc_map = {0:"Barishal",1:"Chittagong",2:"Dhaka",3:"Khulna",4:"Mymensingh",5:"Rajshahi",6:"Sylhet"}
    if df['location'].dtype in [int, float, np.int64]:
        df['location_name'] = df['location'].map(loc_map)
    else:
        df['location_name'] = df['location']
    data = df[df['risk_tier'].isin(['High','Critical'])].groupby('location_name').agg(
        revenue=('account_balance','sum')).reset_index().sort_values('revenue')
    return data.rename(columns={'location_name':'location'}).to_dict(orient='records')


@app.get("/api/charts/complaints-churn")
async def chart_complaints():
    df = df_full.copy()
    data = df.groupby('num_complaints').agg(
        total=('churned','count'), churned=('churned','sum')).reset_index()
    data['churn_rate'] = (data['churned'] / data['total'] * 100).round(1)
    return data.to_dict(orient='records')


@app.get("/api/risk-customers")
async def risk_customers(
    risk_levels: str = Query("Critical,High"),
    min_balance: float = Query(0),
    page: int = Query(1),
    per_page: int = Query(50)
):
    df = df_full.copy()
    levels = [r.strip() for r in risk_levels.split(",")]
    df = df[df['risk_tier'].isin(levels) & (df['account_balance'] >= min_balance)]

    loc_map = {0:"Barishal",1:"Chittagong",2:"Dhaka",3:"Khulna",4:"Mymensingh",5:"Rajshahi",6:"Sylhet"}
    seg_map = {0:"Corporate",1:"Priority",2:"Retail",3:"SME"}
    if df['location'].dtype in [int, float, np.int64]:
        df['location'] = df['location'].map(loc_map)
    if df['segment'].dtype in [int, float, np.int64]:
        df['segment'] = df['segment'].map(seg_map)

    total_count   = len(df)
    avg_prob      = round(float(df['churn_probability'].mean()) * 100, 1) if len(df) > 0 else 0
    total_balance = round(float(df['account_balance'].sum()), 2)

    cols = ['customer_id','segment','location','age','tenure_months',
            'account_balance','num_products','num_complaints','churn_probability','risk_tier']
    df_sorted = df[cols].sort_values('churn_probability', ascending=False)
    start = (page - 1) * per_page
    page_df = df_sorted.iloc[start:start+per_page].copy()
    page_df['churn_probability'] = (page_df['churn_probability'] * 100).round(1)
    page_df['account_balance']   = page_df['account_balance'].round(2)

    return {
        "total": total_count,
        "avg_prob": avg_prob,
        "total_balance": total_balance,
        "pages": math.ceil(total_count / per_page) if total_count > 0 else 1,
        "rows": page_df.to_dict(orient='records')
    }


@app.get("/api/charts/digital-churn")
async def chart_digital():
    df = df_full.copy()
    df['digital_tier'] = pd.cut(df['digital_logins_monthly'],
        bins=[-1,0,5,15,30,100], labels=['None','Low','Medium','High','Very High'])
    data = df.groupby('digital_tier', observed=True).agg(
        total=('churned','count'), churned=('churned','sum')).reset_index()
    data['churn_rate'] = (data['churned'] / data['total'] * 100).round(1)
    data['digital_tier'] = data['digital_tier'].astype(str)
    return data.to_dict(orient='records')


@app.get("/api/charts/product-retention")
async def chart_products():
    df = df_full.copy()
    data = df.groupby('num_products').agg(
        total=('churned','count'), churned=('churned','sum')).reset_index()
    data['retained'] = data['total'] - data['churned']
    data['churn_rate'] = (data['churned'] / data['total'] * 100).round(1)
    return data.to_dict(orient='records')


@app.get("/api/charts/age-segment-heatmap")
async def chart_heatmap():
    df = df_full.copy()
    seg_map = {0:"Corporate",1:"Priority",2:"Retail",3:"SME"}
    if df['segment'].dtype in [int, float, np.int64]:
        df['segment'] = df['segment'].map(seg_map)
    df['age_group'] = pd.cut(df['age'], bins=[17,25,35,45,55,70],
                              labels=['18–25','26–35','36–45','46–55','56+'])
    pivot = df.groupby(['age_group','segment'], observed=True)['churned'].mean().unstack() * 100
    pivot = pivot.round(1)
    result = []
    for age_g in pivot.index:
        for seg in pivot.columns:
            val = pivot.loc[age_g, seg]
            result.append({"age_group": str(age_g), "segment": seg, "value": float(val) if not np.isnan(val) else 0})
    return result


@app.get("/api/charts/credit-score")
async def chart_credit():
    df = df_full.copy()
    churned_scores   = df[df['churned']==1]['credit_score'].tolist()
    retained_scores  = df[df['churned']==0]['credit_score'].tolist()
    return {"churned": churned_scores[:2000], "retained": retained_scores[:2000]}


@app.get("/api/scatter/balance-risk")
async def scatter_balance_risk(risk_levels: str = Query("Critical,High")):
    df = df_full.copy()
    levels = [r.strip() for r in risk_levels.split(",")]
    df = df[df['risk_tier'].isin(levels)].sample(min(500, len(df)), random_state=42)
    seg_map = {0:"Corporate",1:"Priority",2:"Retail",3:"SME"}
    if df['segment'].dtype in [int, float, np.int64]:
        df['segment'] = df['segment'].map(seg_map)
    cols = ['customer_id','account_balance','churn_probability','risk_tier','segment','num_complaints']
    result = df[cols].copy()
    result['churn_probability'] = (result['churn_probability'] * 100).round(1)
    return result.to_dict(orient='records')


@app.post("/api/predict")
async def predict(request: Request):
    body = await request.json()
    loc_map = {'Barishal':0,'Chittagong':1,'Dhaka':2,'Khulna':3,'Mymensingh':4,'Rajshahi':5,'Sylhet':6}
    seg_map = {'Corporate':0,'Priority':1,'Retail':2,'SME':3}
    occ_map = {'Business':0,'Homemaker':1,'Professional':2,'Retired':3,'Service':4,'Student':5}

    #Raw inputs 
    gender_enc     = 0 if body.get('gender') == 'Female' else 1
    age            = int(body.get('age', 35))
    location       = loc_map.get(body.get('location', 'Dhaka'), 2)
    segment        = seg_map.get(body.get('segment', 'Retail'), 2)
    occupation     = occ_map.get(body.get('occupation', 'Service'), 4)
    tenure         = int(body.get('tenure_months', 24))
    num_products   = int(body.get('num_products', 2))
    credit_score   = int(body.get('credit_score', 650))
    has_cc         = int(body.get('has_credit_card', True))
    is_active      = int(body.get('is_active', True))
    monthly_fee    = float(body.get('monthly_fee', 300))
    balance        = float(body.get('account_balance', 50000))
    salary         = float(body.get('estimated_salary', 40000))
    loan_amount    = float(body.get('loan_amount', 0))
    num_complaints = int(body.get('num_complaints', 0))
    nps_score      = int(body.get('nps_score', 6))
    digital_logins = int(body.get('digital_logins', 10))
    branch_visits  = int(body.get('branch_visits', 3))
    last_txn_days  = int(body.get('last_txn_days', 30))

    #Derived features (must match training exactly)
    has_loan             = int(loan_amount > 0)
    loan_to_bal_ratio    = loan_amount / (balance + 1)
    bal_sal_ratio        = balance / (salary + 1)
    fee_sal_ratio        = monthly_fee / (salary + 1)
    balance_per_product  = balance / (num_products + 1e-9)
    log_balance          = math.log1p(balance)
    log_salary           = math.log1p(salary)
    is_dormant           = int(last_txn_days > 90)
    is_highly_dormant    = int(last_txn_days > 180)
    is_high_complainer   = int(num_complaints >= 2)
    low_digital          = int(digital_logins < 5)
    is_new_customer      = int(tenure < 12)
    is_single_product    = int(num_products == 1)

    # Composite scores reverse-engineered from training data
    engagement_score = digital_logins * 0.6 + branch_visits * 0.4
    loyalty_score    = tenure * 0.3 + num_products * 10 + has_cc * 5 + has_loan * 5
    financial_stress = has_loan + is_high_complainer + is_highly_dormant   # 0-3 scale
    risk_score       = (num_complaints * 15 + is_high_complainer * 15
                        + is_dormant * 20 + low_digital * 10
                        + (int(nps_score <= 4 and not is_high_complainer)) * 15)


    #Feature vector — order must match feature_names.pkl
    # 0:gender 1:age 2:location 3:segment 4:occupation 5:tenure_months
    # 6:num_products 7:credit_score 8:has_credit_card 9:is_active_member
    # 10:monthly_fee 11:log_balance 12:log_salary 13:has_loan
    # 14:loan_to_balance_ratio 15:balance_salary_ratio 16:fee_salary_ratio
    # 17:balance_per_product 18:num_complaints 19:nps_score
    # 20:digital_logins_monthly 21:branch_visits_yearly 22:last_transaction_days_ago
    # 23:is_dormant 24:is_highly_dormant 25:is_high_complainer 26:low_digital
    # 27:is_new_customer 28:is_single_product 29:engagement_score
    # 30:financial_stress 31:loyalty_score 32:risk_score
    X = [[
        gender_enc, age, location, segment, occupation, tenure,
        num_products, credit_score, has_cc, is_active,
        monthly_fee, log_balance, log_salary, has_loan,
        loan_to_bal_ratio, bal_sal_ratio, fee_sal_ratio,
        balance_per_product, num_complaints, nps_score,
        digital_logins, branch_visits, last_txn_days,
        is_dormant, is_highly_dormant, is_high_complainer, low_digital,
        is_new_customer, is_single_product, engagement_score,
        financial_stress, loyalty_score, risk_score
    ]]

    prob = float(model.predict_proba(X)[0][1])

    if prob >= 0.75:   risk = "Critical"
    elif prob >= 0.50: risk = "High"
    elif prob >= 0.25: risk = "Medium"
    else:              risk = "Low"

    recs = []
    if num_complaints >= 2:  recs.append({"level":"critical","text":"Priority complaint resolution — assign dedicated relationship manager"})
    if last_txn_days > 90:   recs.append({"level":"high","text":"Dormant account — trigger personalised re-engagement campaign"})
    if digital_logins < 5:   recs.append({"level":"medium","text":"Low digital engagement — offer app onboarding session"})
    if num_products == 1:     recs.append({"level":"medium","text":"Cross-sell opportunity — recommend complementary product"})
    if not has_cc:            recs.append({"level":"low","text":"Offer credit card to increase product stickiness"})
    if not is_active:         recs.append({"level":"high","text":"Inactive member flag — schedule outreach call"})
    if not recs:              recs.append({"level":"good","text":"Customer profile looks healthy — maintain regular engagement"})

    return {"probability": round(prob * 100, 1), "risk_level": risk, "recommendations": recs}

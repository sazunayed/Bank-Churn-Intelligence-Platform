# Bank Churn Intelligence Platform

A professional FastAPI-powered analytics dashboard for bank customer churn prediction and risk analysis.

## Features

- **Executive Dashboard** — KPIs, segment churn rates, risk distribution, tenure trends, revenue at risk
- **Customer Risk Explorer** — Filter customers by risk level & balance, paginated table, scatter plots
- **Segment Analysis** — Digital engagement vs churn, multi-product retention, age×segment heatmap, credit score distribution
- **Real-Time Churn Predictor** — Enter customer details and get instant XGBoost model predictions with retention recommendations

## Tech Stack

- **Backend**: FastAPI + Uvicorn
- **Frontend**: Vanilla JS + Plotly.js (no framework dependency)
- **ML Model**: XGBoost (pre-trained, loaded at startup)
- **Templating**: Jinja2

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server
uvicorn main:app --reload --port 8000
```

Then open: http://localhost:8000

## Data Generation and Model Training

To generate a new synthetic dataset and retrain the XGBoost prediction model, you can run the following scripts:

```bash
# Generate synthetic dataset (saved to data/bank_customers.csv)
python scripts/generate_data.py

# Train the model and generate predictions (updates models/ and data/bank_customers_with_predictions.csv)
python scripts/train_model.py
```

## Project Structure

```text
.
├── main.py                  # FastAPI application & API routes
├── requirements.txt
├── README.md                # Project documentation
├── LICENSE                  # Project license
├── scripts/                 # Data and model scripts
│   ├── generate_data.py     # Data generation script
│   ├── hyperopt.py          # Hyperparameter optimization script
│   └── train_model.py       # Model training script
├── templates/               # Jinja2 HTML templates
│   ├── base.html            # Main layout with sidebar/topbar
│   └── partials/
│       ├── dashboard.html
│       ├── predict.html
│       ├── risk_explorer.html
│       └── segment.html
├── static/                  # Static assets
│   ├── css/
│   │   └── app.css          # White theme design system
│   ├── js/
│   │   ├── app.js           # KPIs & prediction result renderer
│   │   └── charts.js        # Plotly chart builders
│   └── images/              # Icons and generated plots
│       ├── churn_by_segment.png
│       ├── favicon.ico
│       ├── favicon.svg
│       ├── model_performance.png
│       ├── shap_importance.png
│       └── shap_summary.png
├── data/                    # Dataset and predictions
│   ├── bank_customers.csv
│   ├── bank_customers_with_predictions.csv
│   └── churn_predictions.csv
└── models/                  # Saved ML models
    ├── feature_names.pkl
    └── xgboost_churn_model.pkl
```

#output

https://github.com/user-attachments/assets/a09c0159-1331-4955-b7b3-50568ee4ede7



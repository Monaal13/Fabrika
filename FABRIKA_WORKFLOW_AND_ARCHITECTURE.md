# FABRIKA — End-to-End System Workflow & Component Importance Guide

This document outlines the complete step-by-step technical workflow of **FABRIKA**, detailing how data flows from CSV ingestion to Machine Learning prediction, financial computation, AI insight generation, and frontend presentation. It also explains the specific role and technical importance of every single element in the system.

---

# 🔄 End-to-End Workflow Diagram

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                PHASE 1: DATA UPLOAD & INGESTION                        │
│ User uploads CSV ──► load_dataset() Normalizes Schema ──► Chronological Date Sorting   │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               PHASE 2: PREPROCESSING & FEATURE ENGINEERING             │
│ aggregate_to_monthly() ──► Computes 16 Features (Lags, Rolling Means, Trends, Costs)   │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               PHASE 3: MODEL TRAINING & SELECTION                      │
│ Time-Aware Split ──► Evaluates 4 Algorithms ──► Selects Best Model ──► Saves model.pkl  │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               PHASE 4: FORECASTING & GUARDRAILS                        │
│ Extract Latest State (Month T) ──► Predict Next Month (T+1) ──► validate_forecast()    │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         PHASE 5: FINANCIAL COMPUTATION ENGINE                          │
│ calculate_financials() ──► Dynamic Cost Detection ──► Asserts Revenue - Cost = Profit│
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               PHASE 6: AI INSIGHTS & FRONTEND PRESENTATION             │
│ Generates AI Summary + 5 WHY Reasons ──► Renders /predict Page (Chart.js + Metric Cards)│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

# 🛠️ Detailed Breakdown & Importance of Each Element

---

## PHASE 1: Data Upload & Schema Normalization

### 1. User CSV Upload (`/upload-csv`)
* **Role**: Accepts raw business data (historical sales, prices, discounts, production, inventory, costs).
* **Importance**: Serves as the primary input for machine learning and business analysis. Supports both **transactional order-level CSVs** (multiple orders per row) and **pre-aggregated monthly time-series CSVs**.

### 2. Schema Normalization (`load_dataset`)
* **Role**: Automatically standardizes headers to lowercase snake_case (`Order Date` $\rightarrow$ `date`, `Qty` $\rightarrow$ `production_quantity`).
* **Importance**: Ensures FABRIKA can ingest CSV files from various ERPs (SAP, Tally, Excel, Shopify) without throwing missing column errors.

### 3. Chronological Date Sorting
* **Role**: Converts text dates/months/years to true timestamps (`parsed_date`) and sorts rows in ascending time order.
* **Importance**: **Critical for Time-Series ML.** Time-series models require data ordered strictly from oldest to newest to generate valid lag features.

---

## PHASE 2: Feature Engineering & Time-Series Aggregation

### 4. Monthly Aggregation (`aggregate_to_monthly`)
* **Role**: Groups transactional rows by month:
  - `sales` & `production_quantity`: `sum`
  - `marketing_budget`, `inventory`, `selling_price`, `costs`: `mean`
* **Importance**: Prevents 100x cost inflation for transactional datasets while keeping monthly datasets 100% accurate.

### 5. Time-Series Feature Generator (16 Features)
* **Role**: Computes historical momentum indicators:
  - **`sales_lag_1`, `sales_lag_2`, `sales_lag_3`**: Sales volume in months $T-1, T-2, T-3$.
  - **`sales_rolling_3`**: 3-month moving average to smooth short-term noise.
  - **`sales_trend_diff`**: Sales velocity acceleration ($\text{Sales}_T - \text{Sales}_{T-1}$).
  - **`month_num` & `time_idx`**: Seasonality and overall trend progression.
  - **Operational Factors**: Selling price, discount, marketing budget, production, inventory, material, manufacturing, and transport costs.
* **Importance**: Machine Learning models cannot predict future sales from static rows alone. Lags and moving averages provide the model with historical trend memory.

---

## PHASE 3: Model Training & Selection

### 6. Candidate Algorithms (`train_and_evaluate`)
* **Role**: Trains 4 distinct regression models simultaneously:
  1. **Gradient Boosting Regressor** (Ensemble boosting)
  2. **Random Forest Regressor** (Ensemble bagging)
  3. **Ridge Regression** (Linear model with L2 regularization)
  4. **Linear Regression** (Baseline linear fit)
* **Importance**: No single ML algorithm works best for all datasets. FABRIKA automatically selects the top-performing model for the specific uploaded CSV.

### 7. Time-Aware Validation Split
* **Role**: Reserves the last 20% of chronological monthly periods for validation ($X_{\text{val}}$) while training on historical periods ($X_{\text{train}}$).
* **Importance**: **Prevents data leakage.** Standard random splits shuffle future data into the past, corrupting time-series evaluation. Time-aware splitting tests the model on unseen future periods.

### 8. Model Evaluation & Artifact Persistence (`model.pkl`)
* **Role**: Evaluates candidates using $R^2$ Score, MAE (Mean Absolute Error), and RMSE (Root Mean Squared Error). Saves the winning pipeline to `backend/model.pkl`.
* **Importance**: Ensures that future forecast requests execute instantly by loading pre-trained weights from disk without retraining from scratch.

---

## PHASE 4: Next Month Sales Forecasting & Guardrails

### 9. Latest State Feature Extraction (`extract_latest_features`)
* **Role**: Extracts feature vector from the most recent historical month ($T$).
* **Importance**: Passes current operational state (latest price, marketing, inventory, and lag sales) into `model.pkl` to predict sales for month $T+1$.

### 10. Forecast Validation Guardrail (`validate_forecast`)
* **Role**: Checks raw ML prediction against physical boundaries:
  - Clips negative predictions to zero.
  - If prediction deviates wildly ($< 40\%$ or $> 250\%$) from latest historical sales, calculates recent momentum ($\Delta \text{Sales}$) to extrapolate a realistic target.
* **Importance**: Acts as a safety net against noisy data or extreme outlier predictions.

---

## PHASE 5: Financial Computation Engine

### 11. Dynamic Unit-vs-Total Cost Detection (`calculate_financials`)
* **Role**: Automatically detects if material/mfg/transport costs are per-unit values or total monthly expenses.
* **Importance**: Eliminates massive false losses by scaling unit costs by sales volume while preserving total monthly batch expenses.

### 12. Mathematical Consistency Engine
* **Role**: Computes:
  $$\text{Revenue} = \text{Forecast Sales} \times (\text{Selling Price} - \text{Discount})$$
  $$\text{Total Cost} = \text{Variable Production Cost} + \text{Marketing Budget}$$
  $$\text{Net Profit} = \text{Revenue} - \text{Total Cost}$$
  $$\text{Profit Margin} = \left(\frac{\text{Net Profit}}{\text{Revenue}}\right) \times 100$$
* **Importance**: Guarantees 100% mathematical harmony across Dashboard, Forecast Page, and Analytics. Programmatically verified via `assert Revenue - Total Cost == Net Profit`.

---

## PHASE 6: Dynamic AI Insights & Presentation

### 13. AI Forecast Summary Generator (`ai_forecast_summary`)
* **Role**: Generates a clear, natural-language executive summary of predicted units, percentage growth/decrease, expected net profit (or loss in ₹), and margin percentage.
* **Importance**: Translates complex ML outputs into plain language that business owners can immediately understand.

### 14. Dynamic 5-Trend "WHY?" Reason Engine (`performance_summary`)
* **Role**: Evaluates historical trends for **Sales, Revenue, Profit, Marketing, and Cost**, generating a data-backed explanation for each:
  - **Sales Trend WHY?**: Explains volume shifts based on historical demand and marketing spend.
  - **Revenue Trend WHY?**: Explains revenue changes based on sales volume vs unit pricing.
  - **Profit Trend WHY?**: Explains margin expansion or compression.
  - **Marketing Trend WHY?**: Explains promotional spend adjustments.
  - **Cost Trend WHY?**: Explains operational expense scaling relative to production.
* **Importance**: Business owners need to know **WHY** trends are occurring, not just whether they are going up or down.

### 15. Key Forecast Insights & Recommendations
* **Role**: Generates 5 styled causal insight cards (Sales Momentum, Marketing Impact, Profitability, Cost Structure, Production Capacity) and 3–5 actionable recommendations.
* **Importance**: Provides guidance on production scaling, inventory holding, and marketing budget optimization.

### 16. Interactive Frontend Presentation (`/predict` & Chart.js)
* **Role**: Renders cards, directional badges (`↑ Increasing`, `↓ Decreasing`, `→ Stable`), and interactive Chart.js trend visualizations using a premium dark SaaS design system (**Outfit** font, glassmorphism, responsive cards).
* **Importance**: Delivers a modern, professional, and visually engaging experience.

---

# 💡 Quick Summary Matrix

| Element | File Location | Primary Purpose | Why It Cannot Be Omitted |
| --- | --- | --- | --- |
| `load_dataset()` | `preprocess.py` | Schema standardization | Prevents crash on different CSV column names |
| `aggregate_to_monthly()` | `preprocess.py` | Monthly time-series grouping | Enables time-series lag feature engineering |
| Time-Series Lags | `preprocess.py` | 16 trend & momentum features | Gives ML models historical memory |
| Time-Aware Split | `train_model.py` | Chronological train/val split | Prevents future data leakage into training |
| `model.pkl` | `backend/` | Saved trained model pipeline | Fast inference without retraining |
| `validate_forecast()` | `predict.py` | Forecast guardrails | Prevents unrealistic outlier predictions |
| `calculate_financials()` | `preprocess.py` | Unified financial engine | Guarantees Revenue - Cost = Net Profit |
| `analyze_dataset_and_generate_insights()` | `predict.py` | Dynamic AI explanation engine | Generates dynamic 5-trend WHY reasons & insights |
| Chart.js & Templates | `frontend/` | UI visualization & navigation | Delivers a premium dark SaaS product experience |

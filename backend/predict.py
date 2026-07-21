from pathlib import Path
import sys
import joblib
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from config import MODEL_PATH, DATASET_PATH
from preprocess import extract_latest_features, create_feature_frame, load_dataset


def generate_dataset_forecast(df=None):
    """
    Automatically generates Next Month Sales Forecast using the trained ML model
    and the latest available historical data from the uploaded CSV dataset.
    """
    if not MODEL_PATH.exists():
        return {
            'error': 'The forecasting model has not been trained yet. Please upload a dataset and click Train Model.'
        }

    try:
        model_data = joblib.load(MODEL_PATH)
        if isinstance(model_data, dict) and 'pipeline' in model_data:
            pipeline = model_data['pipeline']
            metrics = model_data.get('metrics', {})
        else:
            pipeline = model_data
            metrics = {}

        X_latest, latest_rows = extract_latest_features(df if df is not None else DATASET_PATH)

        if len(X_latest) == 0:
            return {'error': 'No historical data available in dataset to generate forecast.'}

        preds = pipeline.predict(X_latest)
        # Ensure non-negative predictions
        preds_clean = np.maximum(0.0, preds)
        
        predicted_sales = round(float(np.sum(preds_clean)), 2)

        # Determine latest historical sales volume
        sales_col = 'sales' if 'sales' in latest_rows.columns else ('previous_month_sales' if 'previous_month_sales' in latest_rows.columns else None)
        if sales_col and latest_rows[sales_col].notna().sum() > 0:
            previous_month_sales = round(float(latest_rows[sales_col].sum()), 2)
        else:
            previous_month_sales = 0.0

        # Calculate sales change and percentage
        sales_change = round(predicted_sales - previous_month_sales, 2)
        if previous_month_sales > 0:
            pct_change = round((sales_change / previous_month_sales) * 100, 2)
        else:
            pct_change = 0.0

        if sales_change > 0:
            change_text = f"Sales are projected to increase by {sales_change:+,} units (+{pct_change}%) next month."
        elif sales_change < 0:
            change_text = f"Sales are projected to decrease by {abs(sales_change):,} units ({pct_change}%) next month."
        else:
            change_text = "Sales are projected to remain stable next month."

        # Financial Metrics computation if columns exist
        has_pricing = 'selling_price' in latest_rows.columns and latest_rows['selling_price'].notna().sum() > 0
        has_costs = any(c in latest_rows.columns for c in ['raw_material_cost', 'manufacturing_cost', 'transportation_cost'])

        expected_revenue = None
        expected_total_cost = None
        expected_profit = None
        profit_margin = None

        if has_pricing:
            selling_price = latest_rows['selling_price'].fillna(0.0).values
            discount = latest_rows['discount'].fillna(0.0).values if 'discount' in latest_rows.columns else np.zeros(len(latest_rows))
            effective_price = np.maximum(0.0, selling_price - discount)
            expected_revenue = round(float(np.sum(preds_clean * effective_price)), 2)

        if has_costs and has_pricing:
            mat = latest_rows['raw_material_cost'].fillna(0.0).values if 'raw_material_cost' in latest_rows.columns else np.zeros(len(latest_rows))
            mfg = latest_rows['manufacturing_cost'].fillna(0.0).values if 'manufacturing_cost' in latest_rows.columns else np.zeros(len(latest_rows))
            trans = latest_rows['transportation_cost'].fillna(0.0).values if 'transportation_cost' in latest_rows.columns else np.zeros(len(latest_rows))
            mkt = latest_rows['marketing_budget'].fillna(0.0).values if 'marketing_budget' in latest_rows.columns else np.zeros(len(latest_rows))

            unit_cost = mat + mfg + trans
            expected_total_cost = round(float(np.sum(preds_clean * unit_cost + mkt)), 2)
            expected_profit = round(expected_revenue - expected_total_cost, 2)
            if expected_revenue > 0:
                profit_margin = round((expected_profit / expected_revenue) * 100, 2)
            else:
                profit_margin = 0.0

        # Prediction Insight
        direction = "increase" if sales_change > 0 else ("decrease" if sales_change < 0 else "stable trend")
        pct_text = f"{abs(pct_change):.2f}%"
        
        insight_parts = [
            f"Based on historical sales patterns in the uploaded dataset, the model forecasts an {direction} in sales next month."
        ]
        
        top_features = metrics.get('top_features', [])
        if top_features:
            feat_names = [f.get('feature', '').replace('_', ' ').title() for f in top_features[:3] if f.get('feature')]
            if feat_names:
                insight_parts.append(f"Key drivers identified by the model include: {', '.join(feat_names)}.")
        prediction_insight = " ".join(insight_parts)

        # Business Recommendations
        recommendations = []
        if sales_change > 0:
            recommendations.append("Demand is expected to increase. Consider moderately increasing production while monitoring inventory.")
        elif sales_change < 0:
            recommendations.append("Demand is expected to decrease. Consider reviewing production levels and marketing strategy.")
        else:
            recommendations.append("Demand is expected to remain relatively stable. Consider maintaining the current production strategy.")

        prod_qty = latest_rows['production_quantity'].sum() if 'production_quantity' in latest_rows.columns else 0
        inv_qty = latest_rows['inventory'].sum() if 'inventory' in latest_rows.columns else 0

        if prod_qty > 0 and predicted_sales > (prod_qty + inv_qty):
            recommendations.append("Capacity alert: Forecasted demand exceeds total available production and inventory stock.")
        elif prod_qty > 0 and predicted_sales < prod_qty:
            recommendations.append("Supply balance: Planned production quantity is currently higher than expected next month demand.")

        if expected_profit is not None and expected_profit < 0:
            recommendations.append("Financial warning: Projected costs exceed revenue. Review material and manufacturing expenses.")

        return {
            'predicted_sales': predicted_sales,
            'previous_month_sales': previous_month_sales,
            'sales_change': sales_change,
            'pct_change': pct_change,
            'change_text': change_text,
            'has_revenue': expected_revenue is not None,
            'expected_revenue': expected_revenue,
            'has_cost': expected_total_cost is not None,
            'expected_total_cost': expected_total_cost,
            'expected_profit': expected_profit,
            'profit_margin': profit_margin,
            'prediction_insight': prediction_insight,
            'top_features': top_features,
            'recommendations': recommendations,
            'model_metrics': metrics
        }
    except Exception as e:
        return {'error': f"Failed to generate dataset forecast: {str(e)}"}


def predict_sales(user_input):
    """Fallback single input predict helper."""
    loaded_data = joblib.load(MODEL_PATH)
    if isinstance(loaded_data, dict) and 'pipeline' in loaded_data:
        pipeline = loaded_data['pipeline']
        top_features = loaded_data.get('metrics', {}).get('top_features', [])
    else:
        pipeline = loaded_data
        top_features = []

    feature_frame = create_feature_frame(user_input)
    predicted_sales = float(pipeline.predict(feature_frame)[0])
    predicted_sales = max(0.0, predicted_sales)
    previous_month_sales = float(feature_frame['previous_month_sales'].iloc[0])

    sales_change = predicted_sales - previous_month_sales
    pct_change = (sales_change / previous_month_sales * 100) if previous_month_sales > 0 else 0.0

    return {
        'predicted_sales': round(predicted_sales, 2),
        'previous_month_sales': round(previous_month_sales, 2),
        'sales_change': round(sales_change, 2),
        'pct_change': round(pct_change, 2),
        'change_text': f"Projected sales: {predicted_sales:,.2f} units.",
        'prediction_insight': f"Model forecast for single record input: {predicted_sales:,.2f} units.",
        'top_features': top_features,
        'recommendations': ["Operational parameters evaluated."]
    }




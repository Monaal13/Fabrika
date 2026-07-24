from pathlib import Path
import pandas as pd
import joblib
import json

from config import DATASET_PATH, MODEL_PATH, BASE_DIR
from preprocess import load_dataset as preprocess_load_dataset, aggregate_to_monthly, calculate_financials

METADATA_PATH = BASE_DIR / "dataset_metadata.json"


def format_inr(number):
    """Formats a number in Indian numbering system with the ₹ symbol (e.g. 250000 -> ₹2,50,000)."""
    if number is None:
        return "N/A"
    try:
        val = float(number)
    except (ValueError, TypeError):
        return "N/A"
    
    val = round(val)
    is_negative = val < 0
    val_str = str(abs(val))
    
    if len(val_str) <= 3:
        formatted = val_str
    else:
        last_three = val_str[-3:]
        remaining = val_str[:-3]
        groups = []
        while len(remaining) > 2:
            groups.append(remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.append(remaining)
        groups.reverse()
        formatted = ",".join(groups) + "," + last_three
        
    return f"-₹{formatted}" if is_negative else f"₹{formatted}"


def save_dataset_metadata(original_filename, num_rows, num_cols):
    """Saves active dataset metadata to json file."""
    try:
        with open(METADATA_PATH, 'w') as f:
            json.dump({
                'original_filename': original_filename,
                'num_rows': num_rows,
                'num_cols': num_cols
            }, f)
    except Exception as e:
        print(f"Failed to save dataset metadata: {e}")


def load_dataset_metadata():
    """Loads active dataset metadata from json file, returning defaults if not found."""
    if METADATA_PATH.exists():
        try:
            with open(METADATA_PATH, 'r') as f:
                return json.load(f)
        except Exception:
            pass
    return {
        'original_filename': 'dataset.csv',
        'num_rows': 0,
        'num_cols': 0
    }


def load_dataset(path=None):
    """Load and normalize dataset using the core preprocessor."""
    return preprocess_load_dataset(path)


def get_dashboard_summary(df):
    df_dataset = load_dataset(df)
    sales_col = 'sales' if 'sales' in df_dataset.columns else ('next_month_sales' if 'next_month_sales' in df_dataset.columns else None)
    
    total_products = df_dataset['product_name'].nunique() if 'product_name' in df_dataset.columns else (df_dataset['category'].nunique() if 'category' in df_dataset.columns else 0)
    total_sales = round(float(df_dataset[sales_col].sum()), 2) if sales_col else 0.0
    inventory = round(float(df_dataset['inventory'].sum()), 2) if 'inventory' in df_dataset.columns else 0.0

    if sales_col and 'selling_price' in df_dataset.columns:
        discount = df_dataset['discount'].fillna(0.0) if 'discount' in df_dataset.columns else 0.0
        revenue = round(float((df_dataset[sales_col] * (df_dataset['selling_price'] - discount)).sum()), 2)
    else:
        revenue = 0.0

    best_category = df_dataset.groupby('category')[sales_col].sum().idxmax() if (sales_col and 'category' in df_dataset.columns and len(df_dataset) > 0) else "N/A"

    return {
        'total_products': total_products,
        'total_sales': total_sales,
        'inventory': inventory,
        'revenue': revenue,
        'best_category': best_category,
    }


def build_analytics_payload(df):
    from preprocess import build_features, extract_latest_features

    df_raw = load_dataset(df)
    df_monthly = aggregate_to_monthly(df_raw)

    sales_col = 'sales'
    labels_ordered = [d.strftime('%b %Y') for d in df_monthly['date']]

    # 1. Historical Monthly Sales
    monthly_sales = {
        'available': True,
        'labels': labels_ordered,
        'values': [round(float(v), 2) for v in df_monthly['sales'].values]
    }

    # 2. Monthly Sales Growth %
    growth_values = []
    sales_vals = monthly_sales['values']
    for idx in range(len(sales_vals)):
        if idx == 0:
            growth_values.append(0.0)
        else:
            prev = sales_vals[idx - 1]
            curr = sales_vals[idx]
            growth = (((curr - prev) / prev) * 100) if prev > 0 else 0.0
            growth_values.append(round(growth, 2))
    monthly_growth = {
        'available': True,
        'labels': labels_ordered,
        'values': growth_values
    }

    # 3. Revenue Trend
    revenue_trend = {
        'available': True,
        'labels': labels_ordered,
        'values': [round(float(v), 2) for v in df_monthly['revenue'].values]
    }

    # 4. Profit Trend
    profit_trend = {
        'available': True,
        'labels': labels_ordered,
        'values': [round(float(v), 2) for v in df_monthly['profit'].values]
    }

    # 5. Actual vs Predicted Sales
    actual_vs_pred = {'available': False}
    forecast_value = 0.0

    if MODEL_PATH.exists():
        try:
            model_data = joblib.load(MODEL_PATH)
            pipeline = model_data['pipeline']

            X, y = build_features(df_raw)
            y_pred = pipeline.predict(X)

            df_train = df_monthly.dropna(subset=['next_month_sales']).reset_index(drop=True).copy()
            df_train['actual'] = y.values
            df_train['predicted'] = [max(0.0, float(v)) for v in y_pred]
            df_train['time_label'] = [d.strftime('%b %Y') for d in df_train['date']]

            actual_vs_pred = {
                'available': True,
                'labels': df_train['time_label'].tolist(),
                'actual': [round(float(v), 2) for v in df_train['actual']],
                'predicted': [round(float(v), 2) for v in df_train['predicted']],
            }

            X_latest, _ = extract_latest_features(df_raw)
            if len(X_latest) > 0:
                preds = pipeline.predict(X_latest)
                forecast_value = float(sum([max(0.0, v) for v in preds]))
        except Exception as e:
            print(f"Error computing model evaluation chart: {e}")

    # Sales Forecast Chart Payload
    forecast_labels = labels_ordered + ['Projected Next Month']
    forecast_values = monthly_sales['values'] + [round(forecast_value, 2)]
    sales_forecast = {
        'available': True,
        'labels': forecast_labels,
        'values': forecast_values
    }

    # 6. Production Quantity vs Sales
    production_vs_sales = {
        'available': True,
        'labels': labels_ordered,
        'production': [round(float(v), 2) for v in df_monthly['production_quantity'].values],
        'sales': [round(float(v), 2) for v in df_monthly['sales'].values]
    }

    # 7. Marketing Budget vs Sales
    marketing_vs_sales = {
        'available': True,
        'labels': labels_ordered,
        'marketing': [round(float(v), 2) for v in df_monthly['marketing_budget'].values],
        'sales': [round(float(v), 2) for v in df_monthly['sales'].values]
    }

    # 8. Category-wise Sales
    if 'category' in df_raw.columns:
        cat_series = df_raw.groupby('category')[sales_col].sum().sort_values(ascending=False)
        category_sales = {
            'available': True,
            'labels': cat_series.index.tolist(),
            'values': [round(float(v), 2) for v in cat_series.values]
        }
    else:
        category_sales = {'available': False}

    # 9. Product-wise Sales
    prod_col = 'product_name' if 'product_name' in df_raw.columns else ('product' if 'product' in df_raw.columns else None)
    if prod_col:
        p_series = df_raw.groupby(prod_col)[sales_col].sum().sort_values(ascending=False).head(10)
        product_sales = {
            'available': True,
            'labels': p_series.index.tolist(),
            'values': [round(float(v), 2) for v in p_series.values]
        }
    else:
        product_sales = {'available': False}

    return {
        'monthly_sales': monthly_sales,
        'monthly_growth': monthly_growth,
        'actual_vs_pred': actual_vs_pred,
        'revenue_trend': revenue_trend,
        'profit_trend': profit_trend,
        'sales_forecast': sales_forecast,
        'production_vs_sales': production_vs_sales,
        'marketing_vs_sales': marketing_vs_sales,
        'category_sales': category_sales,
        'product_sales': product_sales
    }

from pathlib import Path
import pandas as pd
import joblib
import json

from config import DATASET_PATH, MODEL_PATH, BASE_DIR
from preprocess import load_dataset as preprocess_load_dataset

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
    df = load_dataset(df)
    sales_col = 'sales' if 'sales' in df.columns else ('next_month_sales' if 'next_month_sales' in df.columns else None)
    
    total_products = df['product_name'].nunique() if 'product_name' in df.columns else (df['category'].nunique() if 'category' in df.columns else 0)
    total_sales = round(float(df[sales_col].sum()), 2) if sales_col else 0.0
    inventory = round(float(df['inventory'].sum()), 2) if 'inventory' in df.columns else 0.0

    if sales_col and 'selling_price' in df.columns:
        discount = df['discount'].fillna(0.0) if 'discount' in df.columns else 0.0
        revenue = round(float((df[sales_col] * (df['selling_price'] - discount)).sum()), 2)
    else:
        revenue = 0.0

    best_category = df.groupby('category')[sales_col].sum().idxmax() if (sales_col and 'category' in df.columns and len(df) > 0) else "N/A"

    return {
        'total_products': total_products,
        'total_sales': total_sales,
        'inventory': inventory,
        'revenue': revenue,
        'best_category': best_category,
    }


def build_analytics_payload(df):
    from preprocess import aggregate_to_monthly, build_features, extract_latest_features

    df = load_dataset(df)
    sales_col = 'sales' if 'sales' in df.columns else ('next_month_sales' if 'next_month_sales' in df.columns else None)

    # Determine time/month grouping chronologically
    labels_ordered = []

    if 'date' in df.columns:
        df['parsed_date'] = pd.to_datetime(df['date'], errors='coerce')
        if df['parsed_date'].notna().sum() > 0:
            df = df.sort_values('parsed_date').reset_index(drop=True)
            df['month_period'] = df['parsed_date'].dt.to_period('M')
            periods = sorted(df['month_period'].unique())
            period_to_label = {p: p.to_timestamp().strftime('%b %Y') for p in periods}
            df['time_label'] = df['month_period'].map(period_to_label)
            labels_ordered = [period_to_label[p] for p in periods]

    if not labels_ordered and ('year' in df.columns and 'month' in df.columns):
        try:
            df['parsed_date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'].astype(str) + '-01', errors='coerce')
            if df['parsed_date'].notna().sum() > 0:
                df = df.sort_values('parsed_date').reset_index(drop=True)
                df['month_period'] = df['parsed_date'].dt.to_period('M')
                periods = sorted(df['month_period'].unique())
                period_to_label = {p: p.to_timestamp().strftime('%b %Y') for p in periods}
                df['time_label'] = df['month_period'].map(period_to_label)
                labels_ordered = [period_to_label[p] for p in periods]
        except Exception:
            pass

    if not labels_ordered:
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        df['time_label'] = [month_names[i % len(month_names)] for i in range(len(df))]
        labels_ordered = month_names

    # 1. Historical Monthly Sales
    if sales_col:
        monthly_sales_series = df.groupby('time_label')[sales_col].sum().reindex(labels_ordered, fill_value=0)
        monthly_sales = {
            'available': True,
            'labels': monthly_sales_series.index.tolist(),
            'values': [round(float(v), 2) for v in monthly_sales_series.values]
        }
    else:
        monthly_sales = {'available': False}

    # 2. Monthly Sales Growth %
    if monthly_sales.get('available'):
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
            'labels': monthly_sales['labels'],
            'values': growth_values
        }
    else:
        monthly_growth = {'available': False}

    # 3. Revenue Trend
    if sales_col and 'selling_price' in df.columns:
        discount_series = df['discount'].fillna(0.0) if 'discount' in df.columns else 0.0
        df['calc_revenue'] = df[sales_col] * (df['selling_price'] - discount_series)
        rev_series = df.groupby('time_label')['calc_revenue'].sum().reindex(labels_ordered, fill_value=0)
        revenue_trend = {
            'available': True,
            'labels': rev_series.index.tolist(),
            'values': [round(float(v), 2) for v in rev_series.values]
        }
    else:
        revenue_trend = {'available': False}

    # 4. Profit Trend
    if revenue_trend.get('available') and any(c in df.columns for c in ['raw_material_cost', 'manufacturing_cost', 'transportation_cost']):
        mat_cost = df['raw_material_cost'].fillna(0.0) if 'raw_material_cost' in df.columns else 0.0
        mfg_cost = df['manufacturing_cost'].fillna(0.0) if 'manufacturing_cost' in df.columns else 0.0
        trans_cost = df['transportation_cost'].fillna(0.0) if 'transportation_cost' in df.columns else 0.0
        mkt_budget = df['marketing_budget'].fillna(0.0) if 'marketing_budget' in df.columns else 0.0

        df['calc_cost'] = ((mat_cost + mfg_cost + trans_cost) * df[sales_col]) + mkt_budget
        df['calc_profit'] = df['calc_revenue'] - df['calc_cost']
        prof_series = df.groupby('time_label')['calc_profit'].sum().reindex(labels_ordered, fill_value=0)
        profit_trend = {
            'available': True,
            'labels': prof_series.index.tolist(),
            'values': [round(float(v), 2) for v in prof_series.values]
        }
    else:
        profit_trend = {'available': False}

    # 5. Actual vs Predicted Sales
    actual_vs_pred = {'available': False}
    forecast_value = 0.0

    if sales_col and MODEL_PATH.exists():
        try:
            model_data = joblib.load(MODEL_PATH)
            pipeline = model_data['pipeline']

            # Generate aggregated grid for feature matching
            df_grid = aggregate_to_monthly(df)

            X, y = build_features(df)
            y_pred = pipeline.predict(X)

            # Reconstruct training dataframe to match actual and predicted correctly
            df_train = df_grid.dropna(subset=['next_month_sales']).reset_index(drop=True).copy()
            df_train['actual'] = y.values
            df_train['predicted'] = [max(0.0, float(v)) for v in y_pred]

            df_train['month_period'] = df_train['date'].dt.to_period('M')
            periods = sorted(df_train['month_period'].unique())
            period_to_label = {p: p.to_timestamp().strftime('%b %Y') for p in periods}
            df_train['time_label'] = df_train['month_period'].map(period_to_label)

            grouped = df_train.groupby('time_label')[['actual', 'predicted']].sum().reindex(labels_ordered, fill_value=0)
            actual_vs_pred = {
                'available': True,
                'labels': grouped.index.tolist(),
                'actual': [round(float(v), 2) for v in grouped['actual']],
                'predicted': [round(float(v), 2) for v in grouped['predicted']],
            }

            X_latest, _ = extract_latest_features(df)
            if len(X_latest) > 0:
                preds = pipeline.predict(X_latest)
                forecast_value = float(sum([max(0.0, v) for v in preds]))
        except Exception as e:
            print(f"Error computing model evaluation chart: {e}")

    # Sales Forecast
    if monthly_sales.get('available'):
        forecast_labels = labels_ordered + ['Projected Next Month']
        forecast_values = monthly_sales['values'] + [round(forecast_value, 2)]
        sales_forecast = {
            'available': True,
            'labels': forecast_labels,
            'values': forecast_values
        }
    else:
        sales_forecast = {'available': False}

    # 6. Production Quantity vs Sales
    if sales_col and 'production_quantity' in df.columns:
        prod_series = df.groupby('time_label')['production_quantity'].sum().reindex(labels_ordered, fill_value=0)
        sales_series_m = df.groupby('time_label')[sales_col].sum().reindex(labels_ordered, fill_value=0)
        production_vs_sales = {
            'available': True,
            'labels': labels_ordered,
            'production': [round(float(v), 2) for v in prod_series.values],
            'sales': [round(float(v), 2) for v in sales_series_m.values]
        }
    else:
        production_vs_sales = {'available': False}

    # 7. Marketing Budget vs Sales
    if sales_col and 'marketing_budget' in df.columns:
        mkt_series = df.groupby('time_label')['marketing_budget'].sum().reindex(labels_ordered, fill_value=0)
        sales_series_m = df.groupby('time_label')[sales_col].sum().reindex(labels_ordered, fill_value=0)
        marketing_vs_sales = {
            'available': True,
            'labels': labels_ordered,
            'marketing': [round(float(v), 2) for v in mkt_series.values],
            'sales': [round(float(v), 2) for v in sales_series_m.values]
        }
    else:
        marketing_vs_sales = {'available': False}

    # 8. Category-wise Sales
    if sales_col and 'category' in df.columns:
        cat_series = df.groupby('category')[sales_col].sum().sort_values(ascending=False)
        category_sales = {
            'available': True,
            'labels': cat_series.index.tolist(),
            'values': [round(float(v), 2) for v in cat_series.values]
        }
    else:
        category_sales = {'available': False}

    # 9. Product-wise Sales
    prod_col = 'product_name' if 'product_name' in df.columns else ('product' if 'product' in df.columns else None)
    if sales_col and prod_col:
        p_series = df.groupby(prod_col)[sales_col].sum().sort_values(ascending=False).head(10)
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

from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

sys.path.append(str(Path(__file__).resolve().parent))
from config import DATASET_PATH

MONTH_MAP = {
    'january': 1, 'jan': 1, '1': 1,
    'february': 2, 'feb': 2, '2': 2,
    'march': 3, 'mar': 3, '3': 3,
    'april': 4, 'apr': 4, '4': 4,
    'may': 5, '5': 5,
    'june': 6, 'jun': 6, '6': 6,
    'july': 7, 'jul': 7, '7': 7,
    'august': 8, 'aug': 8, '8': 8,
    'september': 9, 'sep': 9, 'sept': 9, '9': 9,
    'october': 10, 'oct': 10, '10': 10,
    'november': 11, 'nov': 11, '11': 11,
    'december': 12, 'dec': 12, '12': 12
}


def calculate_financials(sales_volume, selling_price, discount, raw_material_cost, manufacturing_cost, transportation_cost, marketing_budget, baseline_sales=None):
    """
    Calculates mathematically consistent financial projections for revenue, total cost, net profit, and profit margin.
    Dynamically detects whether material, manufacturing, and transportation costs are per-unit or total monthly costs.
    Guarantees:
      Revenue = Sales Volume * (Selling Price - Discount)
      Total Cost = Variable Production Cost + Marketing Budget
      Net Profit = Revenue - Total Cost
      Profit Margin = (Net Profit / Revenue) * 100
    """
    sales_vol = max(0.0, float(sales_volume or 0.0))
    price = max(0.0, float(selling_price or 0.0))
    disc = max(0.0, float(discount or 0.0))
    effective_price = max(0.0, price - disc)

    mat = max(0.0, float(raw_material_cost or 0.0))
    mfg = max(0.0, float(manufacturing_cost or 0.0))
    trans = max(0.0, float(transportation_cost or 0.0))
    mkt = max(0.0, float(marketing_budget or 0.0))

    unit_cost_sum = mat + mfg + trans

    # Determine if cost components are per-unit or total monthly costs
    is_per_unit = False
    if effective_price > 0:
        if unit_cost_sum <= (effective_price * 1.5):
            is_per_unit = True
    elif unit_cost_sum <= 2000.0:
        is_per_unit = True

    if is_per_unit:
        variable_cost = sales_vol * unit_cost_sum
    else:
        # Scale total monthly costs proportionately by sales ratio if baseline_sales is provided
        b_sales = float(baseline_sales) if (baseline_sales and float(baseline_sales) > 0) else sales_vol
        if b_sales > 0:
            variable_cost = (unit_cost_sum / b_sales) * sales_vol
        else:
            variable_cost = unit_cost_sum

    revenue = round(sales_vol * effective_price, 2)
    total_cost = round(variable_cost + mkt, 2)
    net_profit = round(revenue - total_cost, 2)

    if revenue > 0:
        profit_margin = round((net_profit / revenue) * 100.0, 2)
    else:
        profit_margin = 0.0

    return {
        'revenue': revenue,
        'total_cost': total_cost,
        'net_profit': net_profit,
        'profit_margin': profit_margin,
        'is_per_unit': is_per_unit,
        'effective_price': effective_price,
        'unit_cost_sum': unit_cost_sum
    }


def load_dataset(path=None):
    if isinstance(path, pd.DataFrame):
        df = path.copy()
    else:
        path = Path(path or DATASET_PATH)
        df = pd.read_csv(path)
        df = df.copy()

    # Standardize column headers case-insensitively
    df.columns = [str(col).strip().lower().replace(' ', '_') for col in df.columns]

    # Map common column aliases
    alias_map = {
        'order_date': 'date',
        'product_category': 'category',
        'product': 'product_name',
        'productname': 'product_name',
        'item': 'product_name',
        'current_inventory': 'inventory',
        'qty': 'production_quantity',
        'quantity': 'production_quantity',
        'prev_sales': 'previous_month_sales',
        'last_month_sales': 'previous_month_sales',
        'unit_price': 'selling_price',
        'price': 'selling_price',
        'mfg_cost': 'manufacturing_cost',
        'mat_cost': 'raw_material_cost',
        'trans_cost': 'transportation_cost',
        'promo_budget': 'marketing_budget',
        'marketing': 'marketing_budget',
    }
    for old_col, new_col in alias_map.items():
        if old_col in df.columns and new_col not in df.columns:
            df = df.rename(columns={old_col: new_col})

    numeric_columns = [
        'selling_price',
        'discount',
        'marketing_budget',
        'previous_month_sales',
        'production_quantity',
        'inventory',
        'raw_material_cost',
        'manufacturing_cost',
        'transportation_cost',
        'sales',
        'next_month_sales',
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors='coerce')

    # Convert month column text to numeric month if present
    if 'month' in df.columns and not pd.api.types.is_numeric_dtype(df['month']):
        df['month_num'] = df['month'].astype(str).str.strip().str.lower().map(MONTH_MAP).fillna(1).astype(int)
    elif 'month' in df.columns:
        df['month_num'] = pd.to_numeric(df['month'], errors='coerce').fillna(1).astype(int)
    else:
        df['month_num'] = None

    # Parse date and sort chronologically
    if 'date' in df.columns:
        df['parsed_date'] = pd.to_datetime(df['date'], errors='coerce')

    if ('parsed_date' not in df.columns or df['parsed_date'].isna().all()) and ('year' in df.columns and 'month_num' in df.columns and df['month_num'].notna().any()):
        try:
            year_series = pd.to_numeric(df['year'], errors='coerce').fillna(2024).astype(int)
            df['parsed_date'] = pd.to_datetime(year_series.astype(str) + '-' + df['month_num'].astype(str) + '-01', errors='coerce')
        except Exception:
            pass

    if 'parsed_date' in df.columns and df['parsed_date'].notna().sum() > 0:
        df = df.sort_values('parsed_date').reset_index(drop=True)
    else:
        # Fallback synthetic chronological dates
        df['parsed_date'] = pd.date_range(start='2024-01-01', periods=len(df), freq='MS')
        df = df.sort_values('parsed_date').reset_index(drop=True)

    df['year'] = df['parsed_date'].dt.year
    df['month'] = df['parsed_date'].dt.month

    # Row-level financial calculations
    if 'sales' in df.columns and 'selling_price' in df.columns:
        discount_series = df['discount'].fillna(0.0) if 'discount' in df.columns else 0.0
        df['revenue'] = df['sales'] * (df['selling_price'] - discount_series)

        mat = df['raw_material_cost'].fillna(0.0) if 'raw_material_cost' in df.columns else 0.0
        mfg = df['manufacturing_cost'].fillna(0.0) if 'manufacturing_cost' in df.columns else 0.0
        trans = df['transportation_cost'].fillna(0.0) if 'transportation_cost' in df.columns else 0.0
        mkt = df['marketing_budget'].fillna(0.0) if 'marketing_budget' in df.columns else 0.0

        avg_price = (df['selling_price'] - discount_series).mean()
        unit_cost_sum = (mat + mfg + trans).mean()
        if avg_price > 0 and unit_cost_sum <= (avg_price * 1.5):
            df['cost'] = df['sales'] * (mat + mfg + trans) + mkt
        else:
            df['cost'] = (mat + mfg + trans) + mkt

        df['profit'] = df['revenue'] - df['cost']

    return df


def aggregate_to_monthly(df):
    df = load_dataset(df)

    df['month_period'] = df['parsed_date'].dt.to_period('M')

    # Aggregation mapping for total monthly time-series
    agg_dict = {
        'sales': 'sum',
        'production_quantity': 'sum',
        'inventory': 'mean',
        'marketing_budget': 'mean',
        'selling_price': 'mean',
        'discount': 'mean',
        'raw_material_cost': 'mean',
        'manufacturing_cost': 'mean',
        'transportation_cost': 'mean',
    }
    agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}

    df_monthly = df.groupby('month_period', as_index=False).agg(agg_dict)
    df_monthly['date'] = df_monthly['month_period'].dt.to_timestamp()
    df_monthly = df_monthly.sort_values('date').reset_index(drop=True)

    # Ensure all numeric fields are present and clean
    num_cols = [
        'sales', 'production_quantity', 'inventory', 'marketing_budget',
        'selling_price', 'discount', 'raw_material_cost', 'manufacturing_cost', 'transportation_cost'
    ]
    for col in num_cols:
        if col in df_monthly.columns:
            df_monthly[col] = pd.to_numeric(df_monthly[col], errors='coerce').fillna(0.0)
        else:
            df_monthly[col] = 0.0

    # Calculate monthly revenue, cost, profit consistently
    discount_s = df_monthly['discount'] if 'discount' in df_monthly.columns else 0.0
    eff_price = (df_monthly['selling_price'] - discount_s).clip(lower=0.0)
    df_monthly['revenue'] = df_monthly['sales'] * eff_price

    mat_s = df_monthly['raw_material_cost'] if 'raw_material_cost' in df_monthly.columns else 0.0
    mfg_s = df_monthly['manufacturing_cost'] if 'manufacturing_cost' in df_monthly.columns else 0.0
    trans_s = df_monthly['transportation_cost'] if 'transportation_cost' in df_monthly.columns else 0.0
    mkt_s = df_monthly['marketing_budget'] if 'marketing_budget' in df_monthly.columns else 0.0

    avg_p = eff_price.mean()
    avg_c = (mat_s + mfg_s + trans_s).mean()

    if avg_p > 0 and avg_c <= (avg_p * 1.5):
        df_monthly['cost'] = df_monthly['sales'] * (mat_s + mfg_s + trans_s) + mkt_s
    else:
        df_monthly['cost'] = (mat_s + mfg_s + trans_s) + mkt_s

    df_monthly['profit'] = df_monthly['revenue'] - df_monthly['cost']

    # Build Time-Series Lags and Rolling Features
    df_monthly['sales_lag_1'] = df_monthly['sales'].shift(1).bfill().fillna(0.0)
    df_monthly['sales_lag_2'] = df_monthly['sales'].shift(2).bfill().fillna(0.0)
    df_monthly['sales_lag_3'] = df_monthly['sales'].shift(3).bfill().fillna(0.0)
    df_monthly['sales_rolling_3'] = df_monthly['sales'].rolling(window=3, min_periods=1).mean().fillna(0.0)
    df_monthly['sales_trend_diff'] = df_monthly['sales'] - df_monthly['sales_lag_1']
    df_monthly['month_num'] = df_monthly['date'].dt.month
    df_monthly['time_idx'] = np.arange(len(df_monthly))
    df_monthly['next_month_sales'] = df_monthly['sales'].shift(-1)

    return df_monthly


FEATURE_COLUMNS = [
    'sales',
    'sales_lag_1',
    'sales_lag_2',
    'sales_lag_3',
    'sales_rolling_3',
    'sales_trend_diff',
    'month_num',
    'time_idx',
    'selling_price',
    'discount',
    'marketing_budget',
    'production_quantity',
    'inventory',
    'raw_material_cost',
    'manufacturing_cost',
    'transportation_cost'
]


def build_features(df):
    df_monthly = aggregate_to_monthly(df)

    # Drop rows where target variable (next_month_sales) is missing
    df_train = df_monthly.dropna(subset=['next_month_sales']).copy()

    for col in FEATURE_COLUMNS:
        if col not in df_train.columns:
            df_train[col] = 0.0

    X = df_train[FEATURE_COLUMNS]
    y = df_train['next_month_sales']
    return X, y


def extract_latest_features(df):
    df_monthly = aggregate_to_monthly(df)

    if len(df_monthly) == 0:
        return pd.DataFrame(), pd.DataFrame()

    latest_rows = df_monthly.tail(1).copy()

    for col in FEATURE_COLUMNS:
        if col not in latest_rows.columns:
            latest_rows[col] = 0.0

    X_latest = latest_rows[FEATURE_COLUMNS].copy()
    return X_latest, latest_rows


def get_preprocessor(X):
    numeric_columns = X.select_dtypes(include=['number']).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=['number']).columns.tolist()

    transformers = [
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numeric_columns)
    ]
    if categorical_columns:
        transformers.append(
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), categorical_columns)
        )

    return ColumnTransformer(transformers=transformers)


def safe_float(val, default=0.0):
    try:
        if val is None or str(val).strip() == '':
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


def create_feature_frame(user_input):
    payload = {
        'sales': safe_float(user_input.get('previous_month_sales'), 200.0),
        'sales_lag_1': safe_float(user_input.get('previous_month_sales'), 200.0),
        'sales_lag_2': safe_float(user_input.get('previous_month_sales'), 200.0),
        'sales_lag_3': safe_float(user_input.get('previous_month_sales'), 200.0),
        'sales_rolling_3': safe_float(user_input.get('previous_month_sales'), 200.0),
        'sales_trend_diff': 0.0,
        'month_num': 1,
        'time_idx': 12,
        'selling_price': safe_float(user_input.get('selling_price'), 40.0),
        'discount': safe_float(user_input.get('discount'), 0.0),
        'marketing_budget': safe_float(user_input.get('marketing_budget'), 3000.0),
        'production_quantity': safe_float(user_input.get('production_quantity'), 500.0),
        'inventory': safe_float(user_input.get('inventory'), 120.0),
        'raw_material_cost': safe_float(user_input.get('raw_material_cost'), 15.0),
        'manufacturing_cost': safe_float(user_input.get('manufacturing_cost'), 8.0),
        'transportation_cost': safe_float(user_input.get('transportation_cost'), 3.0),
    }
    df = pd.DataFrame([payload])
    return df[FEATURE_COLUMNS]
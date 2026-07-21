from pathlib import Path
import sys
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.append(str(Path(__file__).resolve().parent))
from config import DATASET_PATH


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

    # Parse date and extract year/month
    if 'date' in df.columns:
        df['parsed_date'] = pd.to_datetime(df['date'], errors='coerce')
        if df['parsed_date'].notna().sum() > 0:
            df = df.sort_values('parsed_date').reset_index(drop=True)
            df['year'] = df['parsed_date'].dt.year
            df['month'] = df['parsed_date'].dt.month
            
    if 'year' not in df.columns or 'month' not in df.columns:
        if 'parsed_date' in df.columns and df['parsed_date'].notna().sum() > 0:
            pass
        else:
            # Fallback if no date columns are found
            df['year'] = 2024
            df['month'] = (df.index % 12) + 1

    # Calculate row-level financial metrics before aggregation
    if 'sales' in df.columns and 'selling_price' in df.columns:
        discount = df['discount'].fillna(0.0) if 'discount' in df.columns else 0.0
        df['revenue'] = df['sales'] * (df['selling_price'] - discount)
        
    if 'revenue' in df.columns and any(c in df.columns for c in ['raw_material_cost', 'manufacturing_cost', 'transportation_cost']):
        mat = df['raw_material_cost'].fillna(0.0) if 'raw_material_cost' in df.columns else 0.0
        mfg = df['manufacturing_cost'].fillna(0.0) if 'manufacturing_cost' in df.columns else 0.0
        trans = df['transportation_cost'].fillna(0.0) if 'transportation_cost' in df.columns else 0.0
        mkt = df['marketing_budget'].fillna(0.0) if 'marketing_budget' in df.columns else 0.0
        
        df['cost'] = df['sales'] * (mat + mfg + trans) + mkt
        df['profit'] = df['revenue'] - df['cost']

    return df


def aggregate_to_monthly(df):
    df = load_dataset(df)
    
    group_cols = [col for col in ['product_name', 'category', 'brand', 'region'] if col in df.columns]
    
    # Check if we have date representation
    if 'parsed_date' in df.columns and df['parsed_date'].notna().sum() > 0:
        min_date = df['parsed_date'].min()
        max_date = df['parsed_date'].max()
    else:
        # Recreate date from year and month
        df['parsed_date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'].astype(str) + '-01')
        min_date = df['parsed_date'].min()
        max_date = df['parsed_date'].max()

    # Define aggregation dictionary
    agg_dict = {
        'sales': 'sum',
        'production_quantity': 'sum',
        'inventory': 'sum',
        'marketing_budget': 'sum',
        'selling_price': 'mean',
        'discount': 'mean',
        'raw_material_cost': 'mean',
        'manufacturing_cost': 'mean',
        'transportation_cost': 'mean',
        'revenue': 'sum',
        'cost': 'sum',
        'profit': 'sum'
    }
    agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}
    
    # Perform aggregation
    df_agg = df.groupby(['year', 'month'] + group_cols).agg(agg_dict).reset_index()
    df_agg['date'] = pd.to_datetime(df_agg['year'].astype(str) + '-' + df_agg['month'].astype(str) + '-01')
    df_agg = df_agg.sort_values('date').reset_index(drop=True)
    
    # Create complete monthly grid to prevent gaps and alignment errors
    all_months = pd.date_range(start=min_date, end=max_date, freq='MS')
    if group_cols:
        groups = df_agg[group_cols].drop_duplicates()
        grid = pd.MultiIndex.from_product([all_months, range(len(groups))], names=['date', 'group_id']).to_frame().reset_index(drop=True)
        groups = groups.reset_index(drop=True)
        grid = grid.merge(groups, left_on='group_id', right_index=True).drop(columns=['group_id'])
    else:
        grid = pd.DataFrame({'date': all_months})
        
    df_grid = grid.merge(df_agg, on=['date'] + group_cols, how='left')
    
    # Re-extract year and month from date
    df_grid['year'] = df_grid['date'].dt.year
    df_grid['month'] = df_grid['date'].dt.month
    
    # Fill missing values gracefully
    if 'sales' in df_grid.columns:
        df_grid['sales'] = df_grid['sales'].fillna(0.0)
    if 'production_quantity' in df_grid.columns:
        df_grid['production_quantity'] = df_grid['production_quantity'].fillna(0.0)
    if 'inventory' in df_grid.columns:
        df_grid['inventory'] = df_grid['inventory'].fillna(0.0)
    if 'marketing_budget' in df_grid.columns:
        df_grid['marketing_budget'] = df_grid['marketing_budget'].fillna(0.0)
        
    # Carry forward prices/costs using ffill and bfill
    fill_cols = ['selling_price', 'discount', 'raw_material_cost', 'manufacturing_cost', 'transportation_cost', 'revenue', 'cost', 'profit']
    for col in fill_cols:
        if col in df_grid.columns:
            if col in ['revenue', 'cost', 'profit']:
                df_grid[col] = df_grid[col].fillna(0.0)
            else:
                df_grid[col] = df_grid.groupby(group_cols)[col].ffill().bfill() if group_cols else df_grid[col].ffill().bfill()
                df_grid[col] = df_grid[col].fillna(0.0)

    # Shift group-wise to create lags and targets
    if 'sales' in df_grid.columns:
        if group_cols:
            df_grid['previous_month_sales'] = df_grid.groupby(group_cols)['sales'].shift(1)
            df_grid['next_month_sales'] = df_grid.groupby(group_cols)['sales'].shift(-1)
        else:
            df_grid['previous_month_sales'] = df_grid['sales'].shift(1)
            df_grid['next_month_sales'] = df_grid['sales'].shift(-1)
        df_grid['previous_month_sales'] = df_grid['previous_month_sales'].fillna(0.0)
        
    return df_grid


def build_features(df):
    df_grid = aggregate_to_monthly(df)

    # Drop rows where target label is missing
    df_train = df_grid.dropna(subset=['next_month_sales']).reset_index(drop=True)

    feature_columns = [
        'product_name',
        'category',
        'region',
        'brand',
        'selling_price',
        'discount',
        'marketing_budget',
        'previous_month_sales',
        'production_quantity',
        'inventory',
        'raw_material_cost',
        'manufacturing_cost',
        'transportation_cost',
    ]

    for column in feature_columns:
        if column not in df_train.columns:
            df_train[column] = 0.0 if column not in ['product_name', 'category', 'region', 'brand'] else ''

    X = df_train[feature_columns]
    y = df_train['next_month_sales']
    return X, y


def extract_latest_features(df):
    """
    Extracts the feature dataframe corresponding to the latest historical period from the CSV dataset.
    This feature frame represents current state and is used by the trained pipeline to predict next month's sales.
    """
    df_grid = aggregate_to_monthly(df)

    # Latest rows are those where next_month_sales is NaN (the latest period needing forecasting)
    latest_rows = df_grid[df_grid['next_month_sales'].isna()].copy()
    if len(latest_rows) == 0:
        # Fallback to last row/period
        latest_rows = df_grid.tail(1).copy()

    feature_columns = [
        'product_name',
        'category',
        'region',
        'brand',
        'selling_price',
        'discount',
        'marketing_budget',
        'previous_month_sales',
        'production_quantity',
        'inventory',
        'raw_material_cost',
        'manufacturing_cost',
        'transportation_cost',
    ]

    for column in feature_columns:
        if column not in latest_rows.columns:
            latest_rows[column] = 0.0 if column not in ['product_name', 'category', 'region', 'brand'] else ''

    X_latest = latest_rows[feature_columns].copy()
    return X_latest, latest_rows


def get_preprocessor(X):
    categorical_columns = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_columns = X.select_dtypes(exclude=['object', 'category']).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), numeric_columns),
            ('cat', Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
            ]), categorical_columns),
        ]
    )


def safe_float(val, default=0.0):
    try:
        if val is None or str(val).strip() == '':
            return default
        return float(val)
    except (ValueError, TypeError):
        return default


def create_feature_frame(user_input):
    payload = {
        'product_name': str(user_input.get('product_name', 'Classic Tee')),
        'category': str(user_input.get('category', 'T-Shirts')),
        'region': str(user_input.get('region', 'North')),
        'brand': str(user_input.get('brand', 'Apex')),
        'selling_price': safe_float(user_input.get('selling_price'), 40.0),
        'discount': safe_float(user_input.get('discount'), 0.0),
        'marketing_budget': safe_float(user_input.get('marketing_budget'), 3000.0),
        'previous_month_sales': safe_float(user_input.get('previous_month_sales'), 200.0),
        'production_quantity': safe_float(user_input.get('production_quantity'), 500.0),
        'inventory': safe_float(user_input.get('inventory'), 120.0),
        'raw_material_cost': safe_float(user_input.get('raw_material_cost'), 15.0),
        'manufacturing_cost': safe_float(user_input.get('manufacturing_cost'), 8.0),
        'transportation_cost': safe_float(user_input.get('transportation_cost'), 3.0),
    }
    feature_order = [
        'product_name', 'category', 'region', 'brand', 'selling_price',
        'discount', 'marketing_budget', 'previous_month_sales',
        'production_quantity', 'inventory', 'raw_material_cost',
        'manufacturing_cost', 'transportation_cost'
    ]
    df = pd.DataFrame([payload])
    return df[feature_order]
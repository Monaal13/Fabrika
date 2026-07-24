from pathlib import Path
import sys
import os
import pandas as pd
from werkzeug.utils import secure_filename

from flask import Flask, render_template, request, redirect, url_for

sys.path.append(str(Path(__file__).resolve().parent))
from predict import generate_dataset_forecast, predict_sales
from utils import build_analytics_payload, get_dashboard_summary, load_dataset, format_inr, load_dataset_metadata, save_dataset_metadata
from train_model import train_and_evaluate
from config import DATASET_PATH, MODEL_PATH

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / 'frontend' / 'templates'),
    static_folder=str(PROJECT_ROOT / 'frontend' / 'static'),
)
app.secret_key = 'fabrika-secret-key-for-upload'

if not MODEL_PATH.exists() and DATASET_PATH.exists():
    try:
        train_and_evaluate()
    except Exception as e:
        print(f"Startup model training notice: {e}")


@app.template_filter('inr')
def inr_filter(number):
    return format_inr(number)


@app.template_filter('format_num')
def format_num_filter(number):
    if number is None:
        return "0"
    try:
        val = int(round(float(number)))
        return f"{val:,}"
    except Exception:
        return str(number)


def validate_and_normalize_csv(filepath):
    try:
        df = pd.read_csv(filepath)
    except Exception:
        return False, "Please upload a valid CSV dataset."
    
    if len(df) == 0:
        return False, "Please upload a valid CSV dataset. The uploaded file is empty."

    # Standardize column headers case-insensitively
    column_mapping = {}
    for col in df.columns:
        clean_col = str(col).strip().lower().replace(' ', '_')
        column_mapping[col] = clean_col
        
    df = df.rename(columns=column_mapping)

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
    
    # Check minimum required sales column
    if 'sales' not in df.columns and 'next_month_sales' not in df.columns:
        return False, "Required sales data is not available in this dataset. CSV must contain a 'sales' or 'next_month_sales' column."
    
    # Convert available numeric fields
    numeric_candidates = [
        'selling_price', 'marketing_budget', 'previous_month_sales',
        'production_quantity', 'raw_material_cost', 'manufacturing_cost',
        'transportation_cost', 'discount', 'inventory', 'sales', 'next_month_sales'
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove rows where essential target column is NaN
    target_col = 'next_month_sales' if 'next_month_sales' in df.columns else 'sales'
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    
    if len(df) == 0:
        return False, "Required sales data is not available in this dataset. No valid sales records remain after cleaning."
        
    df.to_csv(filepath, index=False)
    return True, df


@app.route('/')
def index():
    return redirect(url_for('predict'))


@app.route('/dashboard')
def dashboard():
    df = load_dataset()
    num_rows = len(df)
    num_cols = len(df.columns)
    col_names = list(df.columns)
    first_five = df.head(5).to_dict(orient='records')
    
    upload_success = request.args.get('upload_success') == 'true'
    train_success = request.args.get('train_success') == 'true'
    error_msg = request.args.get('error_msg')
    
    meta = load_dataset_metadata()
    active_dataset_name = meta.get('original_filename', 'dataset.csv')
    
    metrics = None
    forecast_results = None
    model_trained = MODEL_PATH.exists()
    
    if model_trained:
        try:
            import joblib
            model_data = joblib.load(MODEL_PATH)
            metrics = model_data.get('metrics')
            
            # Retrieve forecast for dashboard quick summary cards
            forecast_results = generate_dataset_forecast()
            if 'error' in forecast_results:
                forecast_results = None
        except Exception:
            metrics = None
            forecast_results = None

    return render_template(
        'dashboard.html',
        num_rows=num_rows,
        num_cols=num_cols,
        col_names=col_names,
        first_five=first_five,
        upload_success=upload_success,
        train_success=train_success,
        error_msg=error_msg,
        metrics=metrics,
        model_trained=model_trained,
        active_dataset_name=active_dataset_name,
        forecast_results=forecast_results
    )


@app.route('/upload')
@app.route('/upload-dataset')
def upload():
    df = load_dataset()
    num_rows = len(df)
    num_cols = len(df.columns)
    col_names = list(df.columns)
    first_five = df.head(10).to_dict(orient='records')
    
    upload_success = request.args.get('upload_success') == 'true'
    error_msg = request.args.get('error_msg')
    
    meta = load_dataset_metadata()
    active_dataset_name = meta.get('original_filename', 'dataset.csv')
    model_trained = MODEL_PATH.exists()

    return render_template(
        'upload.html',
        num_rows=num_rows,
        num_cols=num_cols,
        col_names=col_names,
        first_five=first_five,
        upload_success=upload_success,
        error_msg=error_msg,
        active_dataset_name=active_dataset_name,
        model_trained=model_trained
    )


@app.route('/train')
@app.route('/model-training')
def train():
    df = load_dataset()
    num_rows = len(df)
    num_cols = len(df.columns)
    
    train_success = request.args.get('train_success') == 'true'
    error_msg = request.args.get('error_msg')
    
    meta = load_dataset_metadata()
    active_dataset_name = meta.get('original_filename', 'dataset.csv')
    
    metrics = None
    model_trained = MODEL_PATH.exists()
    if model_trained:
        try:
            import joblib
            model_data = joblib.load(MODEL_PATH)
            metrics = model_data.get('metrics')
        except Exception:
            metrics = None

    return render_template(
        'train.html',
        num_rows=num_rows,
        num_cols=num_cols,
        train_success=train_success,
        error_msg=error_msg,
        metrics=metrics,
        model_trained=model_trained,
        active_dataset_name=active_dataset_name
    )


@app.route('/upload-csv', methods=['GET', 'POST'])
def upload_csv():
    if request.method == 'GET':
        return redirect(url_for('upload'))
    if 'csv_file' not in request.files:
        return redirect(url_for('dashboard', error_msg='No file part'))
        
    file = request.files['csv_file']
    if file.filename == '':
        return redirect(url_for('dashboard', error_msg='No file selected'))
        
    if not file.filename.lower().endswith('.csv'):
        return redirect(url_for('dashboard', error_msg='Selected file must be a CSV'))
        
    try:
        temp_path = DATASET_PATH.parent / "temp_dataset.csv"
        file.save(str(temp_path))
        
        success, message_or_df = validate_and_normalize_csv(temp_path)
        if not success:
            if temp_path.exists():
                temp_path.unlink()
            return redirect(url_for('dashboard', error_msg=message_or_df))
            
        # Overwrite current dataset file
        if DATASET_PATH.exists():
            DATASET_PATH.unlink()
        temp_path.rename(DATASET_PATH)

        # Save metadata
        save_dataset_metadata(file.filename, len(message_or_df), len(message_or_df.columns))

        # Clear old trained model so old forecasts are not reused
        if MODEL_PATH.exists():
            try:
                MODEL_PATH.unlink()
            except Exception:
                pass
        
        # Automatically train the model
        try:
            train_and_evaluate()
            return redirect(url_for('predict', train_success='true', upload_success='true'))
        except Exception as e:
            return redirect(url_for('dashboard', error_msg=f"CSV uploaded, but auto-training failed: {str(e)}"))
            
    except Exception as e:
        return redirect(url_for('dashboard', error_msg=f"An error occurred: {str(e)}"))


@app.route('/train-model', methods=['POST'])
def train_model():
    try:
        results = train_and_evaluate()
        return redirect(url_for('predict', train_success='true'))
    except Exception as e:
        return redirect(url_for('dashboard', error_msg=f"Model training failed: {str(e)}"))


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    error_msg = None
    model_metrics = None
    train_success = request.args.get('train_success') == 'true'

    if MODEL_PATH.exists():
        result = generate_dataset_forecast()
        if 'error' in result:
            error_msg = result['error']
            result = None
        else:
            model_metrics = result.get('model_metrics')
    else:
        result = None
        error_msg = "Please train the model before generating a forecast."

    return render_template(
        'predict.html',
        result=result,
        error_msg=error_msg,
        model_metrics=model_metrics,
        train_success=train_success
    )


@app.route('/analytics')
def analytics():
    df = load_dataset()
    chart_data = build_analytics_payload(df)
    return render_template('analytics.html', chart_data=chart_data)


@app.route('/about')
def about():
    return render_template('about.html')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)

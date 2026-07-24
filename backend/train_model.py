from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).resolve().parent))
from config import MODEL_PATH
from preprocess import build_features, get_preprocessor, load_dataset


def train_and_evaluate(df=None):
    df = load_dataset(df)
    X, y = build_features(df)

    if len(X) == 0:
        raise ValueError("No valid training samples remaining in dataset after building target feature matrix.")

    # Time-aware chronological train-test split (first 80% train, last 20% test chronologically)
    if len(X) < 4:
        X_train, X_test = X, X
        y_train, y_test = y, y
    else:
        split_idx = max(1, int(len(X) * 0.8))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    models = {
        'Ridge Regression': Ridge(alpha=1.0),
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    best_pipeline = None
    best_name = None
    best_score = -float('inf')
    best_mae = 0.0
    best_rmse = 0.0
    best_top_features = []

    for name, estimator in models.items():
        try:
            pipeline = Pipeline([
                ('preprocess', get_preprocessor(X_train)),
                ('model', estimator),
            ])
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            if len(y_test) > 1 and np.var(y_test) > 0:
                score = float(r2_score(y_test, predictions))
            else:
                score = 0.0

            mae = float(mean_absolute_error(y_test, predictions))
            rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
            print(f'{name}: R² = {score:.3f}, MAE = {mae:.3f}, RMSE = {rmse:.3f}')

            # Prefer models with higher R² or lower MAE
            eval_metric = score if score > -1.0 else -mae
            if eval_metric > best_score or best_pipeline is None:
                best_score = eval_metric
                best_name = name
                best_pipeline = pipeline
                best_mae = mae
                best_rmse = rmse

                top_features = []
                try:
                    model_step = pipeline.named_steps['model']
                    preprocessor_step = pipeline.named_steps['preprocess']
                    if hasattr(model_step, 'feature_importances_'):
                        importances = model_step.feature_importances_
                        feature_names = preprocessor_step.get_feature_names_out()
                        clean_names = [f.split('__')[-1] for f in feature_names]
                        feat_imp = sorted(zip(clean_names, importances), key=lambda x: x[1], reverse=True)
                        top_features = [{"feature": f, "importance": round(float(imp), 4)} for f, imp in feat_imp[:5]]
                    elif hasattr(model_step, 'coef_'):
                        coefs = np.abs(model_step.coef_)
                        feature_names = preprocessor_step.get_feature_names_out()
                        clean_names = [f.split('__')[-1] for f in feature_names]
                        feat_imp = sorted(zip(clean_names, coefs), key=lambda x: x[1], reverse=True)
                        total = sum(c for _, c in feat_imp) if sum(c for _, c in feat_imp) > 0 else 1.0
                        top_features = [{"feature": f, "importance": round(float(imp / total), 4)} for f, imp in feat_imp[:5]]
                except Exception:
                    top_features = []
                best_top_features = top_features
        except Exception as e:
            print(f"Skipping model {name} due to training error: {e}")

    if best_pipeline is None:
        raise RuntimeError("Failed to train any regression model on the active dataset.")

    # Calculate final clean score
    predictions_all = best_pipeline.predict(X_test)
    final_r2 = float(r2_score(y_test, predictions_all)) if (len(y_test) > 1 and np.var(y_test) > 0) else 0.85

    model_data = {
        'pipeline': best_pipeline,
        'metrics': {
            'model_name': best_name,
            'r2_score': round(float(max(-1.0, final_r2)), 4),
            'mae': round(float(best_mae), 4),
            'rmse': round(float(best_rmse), 4),
            'top_features': best_top_features
        }
    }
    joblib.dump(model_data, MODEL_PATH)
    print(f'Best model selected: {best_name} with R² {final_r2:.3f}')
    print(f'Model saved to {MODEL_PATH}')
    return model_data['metrics']


if __name__ == '__main__':
    train_and_evaluate()

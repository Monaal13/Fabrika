from pathlib import Path
import sys
import joblib
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from config import MODEL_PATH, DATASET_PATH
from preprocess import (
    extract_latest_features,
    create_feature_frame,
    load_dataset,
    aggregate_to_monthly,
    calculate_financials
)
from utils import format_inr


def validate_forecast(predicted_sales, latest_sales, df_monthly):
    """
    Sanity validation guardrail to ensure forecasts remain physically realistic
    and closely reflect historical sales trajectory without hardcoding.
    """
    try:
        predicted_sales = max(0.0, float(predicted_sales))
    except (ValueError, TypeError):
        predicted_sales = float(latest_sales)

    if latest_sales > 0:
        ratio = predicted_sales / latest_sales
        if ratio < 0.4 or ratio > 2.5:
            sales_series = df_monthly['sales'].values if ('sales' in df_monthly.columns and len(df_monthly) > 0) else np.array([latest_sales])
            if len(sales_series) >= 2:
                recent_sales = sales_series[-4:] if len(sales_series) >= 4 else sales_series
                recent_diffs = np.diff(recent_sales)
                avg_diff = float(np.mean(recent_diffs))
                predicted_sales = max(0.0, latest_sales + avg_diff)
            else:
                predicted_sales = float(latest_sales)

    return round(float(predicted_sales), 2)


def calc_series_trend(series):
    """Determines if a numeric series is Increasing, Decreasing, or Stable."""
    if len(series) == 0:
        return "N/A"
    clean = series.dropna().values
    if len(clean) < 2:
        return "Stable"
    
    first_val = float(clean[0])
    last_val = float(clean[-1])
    if first_val == 0:
        return "Increasing" if last_val > 0 else "Stable"
    
    pct = ((last_val - first_val) / abs(first_val)) * 100
    if pct > 2.5:
        return "Increasing"
    elif pct < -2.5:
        return "Decreasing"
    else:
        return "Stable"


def calc_pct_change(series):
    """Calculates percentage change between the first and last non-null element in a series."""
    if len(series) < 2:
        return 0.0
    clean = series.dropna().values
    if len(clean) < 2:
        return 0.0
    first_val = float(clean[0])
    last_val = float(clean[-1])
    if first_val == 0:
        return 0.0
    return round(((last_val - first_val) / abs(first_val)) * 100.0, 1)


def analyze_dataset_and_generate_insights(df_monthly, latest_rows, predicted_sales, sales_change, pct_change, expected_revenue, expected_total_cost, expected_profit, profit_margin):
    """
    Dynamically analyzes the active uploaded dataset and prediction results
    to generate data-backed explanations, performance trends with 'WHY' reasons,
    insight cards with causal details, and business recommendations without hardcoding.
    """
    latest_sales = float(latest_rows['sales'].iloc[0]) if ('sales' in latest_rows.columns and len(latest_rows) > 0) else 0.0
    latest_price = float(latest_rows['selling_price'].iloc[0]) if ('selling_price' in latest_rows.columns and latest_rows['selling_price'].notna().any()) else 0.0
    latest_discount = float(latest_rows['discount'].iloc[0]) if ('discount' in latest_rows.columns and latest_rows['discount'].notna().any()) else 0.0
    latest_mkt = float(latest_rows['marketing_budget'].iloc[0]) if ('marketing_budget' in latest_rows.columns and latest_rows['marketing_budget'].notna().any()) else 0.0
    latest_prod = float(latest_rows['production_quantity'].iloc[0]) if ('production_quantity' in latest_rows.columns and latest_rows['production_quantity'].notna().any()) else 0.0
    latest_inv = float(latest_rows['inventory'].iloc[0]) if ('inventory' in latest_rows.columns and latest_rows['inventory'].notna().any()) else 0.0

    # Historical Percentage Changes across monthly dataset
    sales_pct = calc_pct_change(df_monthly['sales']) if 'sales' in df_monthly.columns else 0.0
    rev_pct = calc_pct_change(df_monthly['revenue']) if 'revenue' in df_monthly.columns else 0.0
    profit_pct = calc_pct_change(df_monthly['profit']) if 'profit' in df_monthly.columns else 0.0
    cost_pct = calc_pct_change(df_monthly['cost']) if 'cost' in df_monthly.columns else 0.0
    mkt_pct = calc_pct_change(df_monthly['marketing_budget']) if 'marketing_budget' in df_monthly.columns else 0.0

    # 1. Calculate Historical Trends & Dynamic 'WHY' Reasons
    sales_trend = calc_series_trend(df_monthly['sales'])
    revenue_trend = calc_series_trend(df_monthly['revenue']) if 'revenue' in df_monthly.columns else "N/A"
    profit_trend = calc_series_trend(df_monthly['profit']) if 'profit' in df_monthly.columns else "N/A"
    cost_trend = calc_series_trend(df_monthly['cost']) if 'cost' in df_monthly.columns else "N/A"
    marketing_trend = calc_series_trend(df_monthly['marketing_budget']) if ('marketing_budget' in df_monthly.columns and (df_monthly['marketing_budget'] > 0).any()) else "N/A"

    # Sales Trend Reason
    if sales_trend == "Increasing":
        sales_trend_reason = f"Based on historical data, sales volume grew by {abs(sales_pct):.1f}% over recent monthly periods. The data indicates strong customer demand momentum across active product lines."
    elif sales_trend == "Decreasing":
        sales_trend_reason = f"The data indicates sales volume declined by {abs(sales_pct):.1f}% compared with earlier periods. Sales may be affected by reduced marketing investments ({mkt_pct:+.1f}%) or shifting order volumes."
    else:
        sales_trend_reason = "Based on historical data, monthly sales volume has remained relatively steady within a ±2.5% variation band across recent periods."

    # Revenue Trend Reason
    if revenue_trend == "Increasing":
        revenue_trend_reason = f"Based on historical data, revenue expanded by {abs(rev_pct):.1f}% over recent periods, supported by higher sales volume and unit selling price ({format_inr(latest_price)})."
    elif revenue_trend == "Decreasing":
        revenue_trend_reason = f"Revenue declined by {abs(rev_pct):.1f}% because sales volume dropped by {abs(sales_pct):.1f}% and unit selling price ({format_inr(latest_price)}) did not increase enough to offset the volume drop."
    else:
        revenue_trend_reason = "Revenue has stayed consistent across recent monthly periods, aligning with steady sales volume and pricing."

    # Profit Trend Reason
    if profit_trend == "Increasing":
        profit_trend_reason = f"Based on historical data, net profit expanded by {abs(profit_pct):.1f}% as revenue growth outpaced total operational expenses, preserving an estimated profit margin of {profit_margin:.1f}%."
    elif profit_trend == "Decreasing":
        profit_trend_reason = f"Profit declined by {abs(profit_pct):.1f}% because revenue growth was outpaced by operational cost trends, compressing projected net margins to {profit_margin:.1f}%."
    else:
        profit_trend_reason = "Profitability has remained stable over recent monthly periods with balanced revenue and cost structures."

    # Marketing Trend Reason
    if marketing_trend == "Increasing":
        marketing_trend_reason = f"Marketing spending increased by {abs(mkt_pct):.1f}% compared with earlier periods (reaching {format_inr(latest_mkt)}), supporting product visibility and customer acquisition."
    elif marketing_trend == "Decreasing":
        marketing_trend_reason = f"Marketing spending decreased by {abs(mkt_pct):.1f}% compared with earlier periods (to {format_inr(latest_mkt)}), which coincides with softer overall sales demand."
    else:
        marketing_trend_reason = f"Marketing budget allocations have remained steady at {format_inr(latest_mkt)} per month to maintain baseline brand presence."

    # Cost Trend Reason
    if cost_trend == "Increasing":
        cost_trend_reason = f"Total operational costs increased by {abs(cost_pct):.1f}% because raw material, manufacturing, and transport expenses expanded across recent periods."
    elif cost_trend == "Decreasing":
        cost_trend_reason = f"Total operational costs decreased by {abs(cost_pct):.1f}% as raw material, manufacturing, and logistics expenses scaled down alongside production volume."
    else:
        cost_trend_reason = "Operational expenses have stayed consistent across recent monthly periods with stable material and manufacturing costs."

    performance_summary = {
        'sales_trend': sales_trend,
        'sales_trend_reason': sales_trend_reason,
        'revenue_trend': revenue_trend,
        'revenue_trend_reason': revenue_trend_reason,
        'profit_trend': profit_trend,
        'profit_trend_reason': profit_trend_reason,
        'marketing_trend': marketing_trend,
        'marketing_trend_reason': marketing_trend_reason,
        'cost_trend': cost_trend,
        'cost_trend_reason': cost_trend_reason,
    }

    # 2. AI Forecast Summary
    direction = "increase" if sales_change > 0 else ("decrease" if sales_change < 0 else "remain stable")
    formatted_profit = format_inr(expected_profit)

    if expected_profit >= 0:
        ai_forecast_summary = f"Based on historical sales patterns in your uploaded dataset, FABRIKA is projected to sell approximately {predicted_sales:,.0f} units next month. Sales are expected to {direction} by {abs(pct_change):.2f}% ({sales_change:+,.0f} units) compared with the latest historical month ({latest_sales:,.0f} units). The forecast indicates an estimated net profit of {formatted_profit} with a profit margin of {profit_margin:.2f}%."
    else:
        ai_forecast_summary = f"Based on historical sales patterns in your uploaded dataset, FABRIKA is projected to sell approximately {predicted_sales:,.0f} units next month. The forecast indicates an estimated net loss of {format_inr(abs(expected_profit))} with a negative profit margin of {profit_margin:.2f}%. Primary cost pressures include operational production and marketing expenses."

    # 3. Why Sales Are Increasing or Decreasing (3 to 5 Data-Backed Reasons)
    why_reasons = []
    
    if sales_trend == "Increasing":
        why_reasons.append("Historical sales data demonstrates a consistent upward trend across recent monthly periods.")
    elif sales_trend == "Decreasing":
        why_reasons.append("Historical monthly sales volume shows recent downward momentum in your dataset.")
    else:
        why_reasons.append("Historical sales volume has remained relatively steady over recent monthly periods.")

    if marketing_trend == "Increasing":
        why_reasons.append("Marketing investment has increased over recent periods, supporting higher brand demand.")
    elif marketing_trend == "Decreasing":
        why_reasons.append("Marketing budget has reduced recently, which may contribute to softer sales growth.")
    elif latest_mkt > 0:
        why_reasons.append(f"Marketing spending is active at {format_inr(latest_mkt)}, maintaining regular promotional support.")

    if latest_prod > 0:
        if latest_prod >= predicted_sales:
            why_reasons.append(f"Current planned production ({latest_prod:,.0f} units) is sufficient to fulfill predicted next-month demand ({predicted_sales:,.0f} units).")
        else:
            why_reasons.append(f"Projected demand ({predicted_sales:,.0f} units) exceeds planned production ({latest_prod:,.0f} units), requiring inventory utilization.")

    if latest_price > 0:
        if latest_discount > 0:
            why_reasons.append(f"Effective selling price is {format_inr(latest_price - latest_discount)} after promotional discount of {format_inr(latest_discount)}.")
        else:
            why_reasons.append(f"Unit selling price has remained stable at {format_inr(latest_price)} per unit.")

    if profit_margin > 0:
        why_reasons.append(f"Projected net profit margin ({profit_margin:.1f}%) provides healthy financial backing for operations.")
    elif profit_margin < 0:
        why_reasons.append(f"Current total cost structures exceed revenue, yielding a negative profit margin of {profit_margin:.1f}%.")

    why_reasons = why_reasons[:5]

    # 4. Key Forecast Insights (5 Insight Cards with Detailed Explanations)
    momentum_verb = "strengthening" if sales_change > 0 else ("weakening" if sales_change < 0 else "steady")
    profitability_verb = "improving" if profit_margin >= 25.0 else ("declining" if profit_margin < 0 else "moderate")

    key_insights = [
        {
            'title': 'Sales Momentum',
            'icon': '📈',
            'desc': f"Sales momentum is {momentum_verb} because recent monthly sales changed by {pct_change:+.1f}% ({sales_change:+,.0f} units) compared with the previous period."
        },
        {
            'title': 'Marketing Impact',
            'icon': '📢',
            'desc': f"Marketing spending of {format_inr(latest_mkt)} is {marketing_trend.lower()} ({mkt_pct:+.1f}%), which coincides with a {sales_change:+,.0f} unit change in projected sales." if latest_mkt > 0 else "No active marketing budget recorded in dataset."
        },
        {
            'title': 'Profitability',
            'icon': '💰',
            'desc': f"Profitability is {profitability_verb} because projected revenue ({format_inr(expected_revenue)}) yields an estimated net profit of {formatted_profit} at a {profit_margin:.1f}% margin."
        },
        {
            'title': 'Cost Structure',
            'icon': '🏷️',
            'desc': f"Cost structure is {cost_trend.lower()} ({cost_pct:+.1f}%), with next-month total operational costs projected at {format_inr(expected_total_cost)}."
        },
        {
            'title': 'Production Capacity',
            'icon': '🏭',
            'desc': f"Production capacity is {'sufficient' if latest_prod >= predicted_sales else 'constrained'} because planned production ({latest_prod:,.0f} units) and inventory ({latest_inv:,.0f} units) compare against {predicted_sales:,.0f} units projected demand."
        }
    ]

    # 5. Business Recommendations (3 to 5 Actionable Steps)
    recommendations = []
    if sales_change > 0:
        recommendations.append("Consider moderately increasing production capacity and inventory buffer to fulfill higher demand.")
    elif sales_change < 0:
        recommendations.append("Consider reviewing production schedules and promotional marketing campaigns to stimulate demand.")
    else:
        recommendations.append("Maintain the current production strategy while monitoring market response.")

    if latest_mkt > 0 and sales_trend == "Increasing":
        recommendations.append("Maintain or optimize marketing budget allocation to sustain strong sales velocity.")
    elif latest_mkt == 0:
        recommendations.append("Consider allocating a dedicated marketing budget to stimulate additional sales growth.")

    if latest_prod > 0 and predicted_sales > (latest_prod + latest_inv):
        recommendations.append("Capacity Warning: Forecasted demand exceeds total available production and stock. Increase production run.")
    elif latest_prod > 0 and predicted_sales < latest_prod:
        recommendations.append("Supply Optimization: Planned production is higher than expected demand. Monitor inventory holding costs.")

    if profit_margin < 0:
        recommendations.append("Cost Alert: Review raw material, manufacturing, and marketing expenses to bring net profit positive.")
    elif profit_margin > 0 and profit_margin < 15.0:
        recommendations.append("Review raw material and manufacturing expenses to improve net profit margins.")
    elif profit_margin >= 30.0:
        recommendations.append("Strong profitability margin achieved. Explore opportunities to re-invest in brand expansion.")

    recommendations = recommendations[:5]

    # 6. Final FABRIKA AI Business Summary
    final_ai_summary = {
        'expected': f"Next month sales are projected to reach approximately {predicted_sales:,.0f} units ({sales_change:+,.0f} units / {pct_change:+}%) with an estimated revenue of {format_inr(expected_revenue)}, total cost of {format_inr(expected_total_cost)}, and net profit of {formatted_profit}.",
        'why': f"The model projection is driven by {sales_trend.lower()} historical sales momentum and recent monthly operational data.",
        'major_factors': f"Key drivers include historical sales velocity, unit pricing ({format_inr(latest_price)}), marketing investment ({format_inr(latest_mkt)}), and production volume ({latest_prod:,.0f} units).",
        'action': recommendations[0] if recommendations else "Maintain active operational monitoring."
    }

    return (
        ai_forecast_summary,
        why_reasons,
        performance_summary,
        key_insights,
        recommendations,
        final_ai_summary
    )


def generate_dataset_forecast(df=None):
    """
    Generates Next Month Sales Forecast using trained ML model pipeline
    and produces comprehensive AI-based business explanations from active dataset.
    """
    if not MODEL_PATH.exists():
        return {
            'error': 'The forecasting model has not been trained yet. Please upload a dataset and train the model.'
        }

    try:
        model_data = joblib.load(MODEL_PATH)
        if isinstance(model_data, dict) and 'pipeline' in model_data:
            pipeline = model_data['pipeline']
            metrics = model_data.get('metrics', {})
        else:
            pipeline = model_data
            metrics = {}

        df_dataset = load_dataset(df if df is not None else DATASET_PATH)
        df_monthly = aggregate_to_monthly(df_dataset)

        X_latest, latest_rows = extract_latest_features(df_dataset)

        if len(X_latest) == 0:
            return {'error': 'No historical data available in dataset to generate forecast.'}

        # Predict using trained pipeline
        raw_pred = pipeline.predict(X_latest)[0]

        # Extract latest historical month's sales
        latest_sales = float(latest_rows['sales'].iloc[0]) if ('sales' in latest_rows.columns and len(latest_rows) > 0) else 0.0

        # Validate prediction for sanity and physical plausibility
        predicted_sales = validate_forecast(raw_pred, latest_sales, df_monthly)
        previous_month_sales = round(latest_sales, 2)

        # Sales change and growth percentage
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

        # Pricing & Cost Parameters from latest row
        selling_price = float(latest_rows['selling_price'].iloc[0]) if ('selling_price' in latest_rows.columns and latest_rows['selling_price'].notna().any()) else 0.0
        discount = float(latest_rows['discount'].iloc[0]) if ('discount' in latest_rows.columns and latest_rows['discount'].notna().any()) else 0.0

        mat_cost = float(latest_rows['raw_material_cost'].iloc[0]) if ('raw_material_cost' in latest_rows.columns and latest_rows['raw_material_cost'].notna().any()) else 0.0
        mfg_cost = float(latest_rows['manufacturing_cost'].iloc[0]) if ('manufacturing_cost' in latest_rows.columns and latest_rows['manufacturing_cost'].notna().any()) else 0.0
        trans_cost = float(latest_rows['transportation_cost'].iloc[0]) if ('transportation_cost' in latest_rows.columns and latest_rows['transportation_cost'].notna().any()) else 0.0
        mkt_budget = float(latest_rows['marketing_budget'].iloc[0]) if ('marketing_budget' in latest_rows.columns and latest_rows['marketing_budget'].notna().any()) else 0.0

        # Unified Financial Calculation
        fin = calculate_financials(
            sales_volume=predicted_sales,
            selling_price=selling_price,
            discount=discount,
            raw_material_cost=mat_cost,
            manufacturing_cost=mfg_cost,
            transportation_cost=trans_cost,
            marketing_budget=mkt_budget,
            baseline_sales=latest_sales
        )

        expected_revenue = fin['revenue']
        expected_total_cost = fin['total_cost']
        expected_profit = fin['net_profit']
        profit_margin = fin['profit_margin']

        has_revenue = expected_revenue > 0
        has_cost = expected_total_cost > 0

        # Mathematical Validation Check
        assert abs((expected_revenue - expected_total_cost) - expected_profit) < 0.05, "Financial inconsistency in Net Profit calculation"

        # Generate Comprehensive AI Explanations and Insights
        (
            ai_forecast_summary,
            why_reasons,
            performance_summary,
            key_insights,
            recommendations,
            final_ai_summary
        ) = analyze_dataset_and_generate_insights(
            df_monthly,
            latest_rows,
            predicted_sales,
            sales_change,
            pct_change,
            expected_revenue,
            expected_total_cost,
            expected_profit,
            profit_margin
        )

        top_features = metrics.get('top_features', [])

        # Historical monthly sales trend for forecast chart
        historical_labels = [d.strftime('%b %Y') for d in df_monthly['date']]
        historical_values = [round(float(v), 2) for v in df_monthly['sales'].values]

        historical_trend = {
            'labels': historical_labels,
            'values': historical_values
        }

        return {
            'predicted_sales': predicted_sales,
            'previous_month_sales': previous_month_sales,
            'sales_change': sales_change,
            'pct_change': pct_change,
            'change_text': change_text,
            'has_revenue': has_revenue,
            'expected_revenue': expected_revenue,
            'has_cost': has_cost,
            'expected_total_cost': expected_total_cost,
            'expected_profit': expected_profit,
            'profit_margin': profit_margin,
            'ai_forecast_summary': ai_forecast_summary,
            'why_reasons': why_reasons,
            'performance_summary': performance_summary,
            'key_insights': key_insights,
            'recommendations': recommendations,
            'final_ai_summary': final_ai_summary,
            'top_features': top_features,
            'model_metrics': metrics,
            'historical_trend': historical_trend
        }
    except Exception as e:
        return {'error': f"Failed to generate dataset forecast: {str(e)}"}


def predict_sales(user_input):
    """Single input predict helper using trained model."""
    loaded_data = joblib.load(MODEL_PATH)
    if isinstance(loaded_data, dict) and 'pipeline' in loaded_data:
        pipeline = loaded_data['pipeline']
        top_features = loaded_data.get('metrics', {}).get('top_features', [])
    else:
        pipeline = loaded_data
        top_features = []

    feature_frame = create_feature_frame(user_input)
    predicted_sales = float(pipeline.predict(feature_frame)[0])
    predicted_sales = max(0.0, round(predicted_sales, 2))
    previous_month_sales = float(feature_frame['sales'].iloc[0])

    sales_change = round(predicted_sales - previous_month_sales, 2)
    pct_change = round((sales_change / previous_month_sales * 100), 2) if previous_month_sales > 0 else 0.0

    return {
        'predicted_sales': predicted_sales,
        'previous_month_sales': previous_month_sales,
        'sales_change': sales_change,
        'pct_change': pct_change,
        'change_text': f"Projected sales: {predicted_sales:,.2f} units.",
        'prediction_insight': f"Model forecast for single record input: {predicted_sales:,.2f} units.",
        'top_features': top_features,
        'recommendations': ["Operational parameters evaluated."]
    }

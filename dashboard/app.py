import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

# Get project root directory (one level above dashboard/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(
    page_title="Enterprise Forecasting Intelligence",
    layout="wide"
)

st.title("🏬 Enterprise Retail Forecasting Intelligence")

st.markdown("Multi-Model AI Forecasting • Confidence Bands • Anomaly Overlay")

@st.cache_data
def load_data():
    forecast_df = pd.read_csv(os.path.join(BASE_DIR, "outputs", "dashboard_ready_data.csv"))
    inventory_df = pd.read_csv(os.path.join(BASE_DIR, "outputs", "inventory_simulation.csv"))
    model_summary = pd.read_csv(os.path.join(BASE_DIR, "outputs", "model_summary.csv"))

    return forecast_df, inventory_df, model_summary


# -----------------------
# Global Formatting Config
# -----------------------

CURRENCY_SYMBOL = "₹"   # Change to "$" if needed

def format_currency(value):
    return f"{CURRENCY_SYMBOL} {value:,.2f}"

def format_percentage(value):
    return f"{value:.1f}%"


forecast_df, inventory_df, model_summary = load_data()
forecast_df["date"] = pd.to_datetime(forecast_df["date"])

# Sidebar
st.sidebar.header("Controls")

selected_store = st.sidebar.selectbox(
    "Store",
    forecast_df["store_id"].unique()
)

selected_product = st.sidebar.selectbox(
    "Product",
    forecast_df["product_id"].unique()
)

forecast_days = st.sidebar.slider(
    "Forecast Horizon",
    30, 90, 90
)

filtered_df = forecast_df[
    (forecast_df["store_id"] == selected_store) &
    (forecast_df["product_id"] == selected_product)
].sort_values("date").tail(forecast_days)

filtered_inventory = inventory_df[
    (inventory_df["store_id"] == selected_store) &
    (inventory_df["product_id"] == selected_product)
]

model_row = model_summary[
    (model_summary["store_id"] == selected_store) &
    (model_summary["product_id"] == selected_product)
]


# -----------------------
# KPI SECTION
# -----------------------
projected_revenue = filtered_df["forecast"].sum()

# Safe previous period comparison
full_series = forecast_df[
    (forecast_df["store_id"] == selected_store) &
    (forecast_df["product_id"] == selected_product)
].sort_values("date")

if len(full_series) >= forecast_days * 2:
    previous_period = full_series.iloc[-(forecast_days*2):-forecast_days]
    previous_revenue = previous_period["actual"].sum()

    delta = projected_revenue - previous_revenue
    delta_percent = (delta / previous_revenue) * 100 if previous_revenue != 0 else 0

    delta_display = f"{format_currency(delta)} ({format_percentage(delta_percent)})"
else:
    delta_display = "N/A"

rmse_value = model_row["rmse"].values[0]
best_model = model_row["best_model"].values[0]

# Risk ratio
demand_volatility = (
    filtered_df["actual"].std() /
    filtered_df["actual"].mean()
)

risk_ratio = (
    filtered_inventory["stock_gap"].sum() /
    filtered_inventory["recommended_stock"].sum()
)

risk_score = risk_ratio * demand_volatility

if risk_score >= 0.25:
    risk_level = "High"
elif risk_score >= 0.10:
    risk_level = "Medium"
else:
    risk_level = "Low"


st.subheader("📊 Executive KPIs")

col1, col2, col3, col4 = st.columns(4)

# ---------------- Revenue ----------------
col1.metric(
    "Projected Revenue",
    format_currency(projected_revenue),
    delta_display
)

# ---------------- RMSE ----------------
col2.metric(
    "Best Model RMSE",
    round(rmse_value,2),
    help="Root Mean Squared Error of selected forecasting model")

# ---------------- Inventory Risk ----------------
if risk_level == "High":
    risk_delta = "⚠ High Risk"
elif risk_level == "Medium":
    risk_delta = "⚠ Moderate Risk"
else:
    risk_delta = "✓ Stable"

col3.metric(
    "Inventory Risk",
    risk_level,
    risk_delta
)

# ---------------- Best Model ----------------
col4.metric(
    "Best Model",
    f"🥇 {best_model}"
)



# -----------------------
# Model Comparison Table
# -----------------------
with st.expander("🔎 Model Performance Comparison"):

    comparison_df = model_row[[
        "holt_winters_rmse",
        "sarima_rmse",
        "prophet_rmse"
    ]].copy()

    comparison_df.columns = [
        "Holt-Winters",
        "SARIMA",
        "Prophet"
    ]

    comparison_df = comparison_df.applymap(lambda x: f"{x:.2f}")

    comparison_df = comparison_df.reset_index(drop=True)

    st.dataframe(
        comparison_df.style.hide(axis="index"),
        use_container_width=True
    )



# -----------------------
# Forecast Chart with Confidence Band
# -----------------------
st.subheader("📈 Forecast vs Actual (Confidence Band)")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=filtered_df["date"],
    y=filtered_df["actual"],
    mode="lines",
    name="Actual"
))

fig.add_trace(go.Scatter(
    x=filtered_df["date"],
    y=filtered_df["forecast"],
    mode="lines",
    name="Forecast"
))

fig.add_trace(go.Scatter(
    x=filtered_df["date"],
    y=filtered_df["upper_ci"],
    line=dict(width=0),
    showlegend=False
))

fig.add_trace(go.Scatter(
    x=filtered_df["date"],
    y=filtered_df["lower_ci"],
    fill='tonexty',
    fillcolor='rgba(0,100,80,0.2)',
    line=dict(width=0),
    name="Confidence Interval"
))

# Anomaly Overlay
anomalies = filtered_df[filtered_df["anomaly"] == 1]

fig.add_trace(go.Scatter(
    x=anomalies["date"],
    y=anomalies["actual"],
    mode="markers",
    marker=dict(color="red", size=12),
    name="Anomaly"
))

st.plotly_chart(
    fig,
    use_container_width=True
)

# -----------------------
# Inventory Section
# -----------------------
st.subheader("📦 Inventory Planning")

total_adjustment = filtered_inventory["stock_gap"].sum()
st.write(f"Total Recommended Stock Adjustment: {format_currency(total_adjustment)}")

display_inventory = filtered_inventory.copy()

# Round only numeric columns to 2 decimals
numeric_cols = display_inventory.select_dtypes(include=["float64", "float32"]).columns
display_inventory[numeric_cols] = display_inventory[numeric_cols].round(2)

display_inventory = display_inventory.reset_index(drop=True)

# Format selected financial columns with currency symbol
currency_cols = [
    "actual",
    "forecast",
    "lower_ci",
    "upper_ci",
    "recommended_stock",
    "stock_gap"
]

for col in currency_cols:
    if col in display_inventory.columns:
        display_inventory[col] = display_inventory[col].apply(lambda x: format_currency(x))


st.dataframe(display_inventory.head(30), use_container_width=True)


# -----------------------
# Strategic Summary
# -----------------------
st.subheader("📄 Strategic Summary")

st.markdown(
    f"""
    **Best Model:** {best_model}  
    
    **RMSE:** {round(rmse_value, 2)}  

    **Projected Revenue ({forecast_days} days):** {format_currency(projected_revenue)}  

    **Revenue Delta vs Previous Period:** {delta_display}  

    **Inventory Gap Ratio:** {format_percentage(risk_ratio * 100)}
    
    **Inventory Risk Level:** {risk_level} ({format_percentage(risk_ratio * 100)})
    
    **Demand Volatility:** {format_percentage(demand_volatility * 100)}

    ### Executive Actions:
    - Align procurement with seasonal demand  
    - Monitor anomaly spikes  
    - Adjust safety stock dynamically  
    """
)

model_file = os.path.join(
    BASE_DIR,
    "models",
    f"store_{selected_store}_product_{selected_product}_{best_model}.pkl"
)


if os.path.exists(model_file):
    last_modified = os.path.getmtime(model_file)

    last_trained = datetime.fromtimestamp(last_modified)

    st.markdown(f"""
    **Model File:** `{model_file}`  
    **Last Trained:** {last_trained.strftime('%Y-%m-%d %H:%M:%S')}
    """)

st.download_button(
    "Download Forecast Data",
    data=filtered_df.to_csv(index=False),
    file_name=f"forecast_store{selected_store}_product{selected_product}.csv",
    mime="text/csv"
)

st.markdown("---")

st.caption(
    "Enterprise Forecasting System "
    "• SARIMA • Prophet • Confidence Bands "
    "• Plotly • Streamlit"
)
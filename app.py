import streamlit as st
import pandas as pd
import plotly.express as px
from src.data import make_demo_data, prepare_data
from src.forecasting import forecast_all_products
from src.optimizer import optimize_replenishment

st.set_page_config(page_title="Supply Chain Intelligence", page_icon="📦", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.4rem;max-width:1450px}
[data-testid="stMetric"]{background:#f4f6fa;padding:16px;border-radius:12px;border:1px solid #e6eaf1}
.hero{padding:22px 24px;border-radius:16px;background:linear-gradient(110deg,#17243a,#284b63);color:white;margin-bottom:18px}
.hero h1{color:white;margin:0}.hero p{color:#dce8f2;margin:6px 0 0}
</style>""", unsafe_allow_html=True)

st.sidebar.title("📦 Supply Chain AI")
st.sidebar.caption("Day 03 • Project Marathon")
source = st.sidebar.radio("Data source", ["Demo dataset", "Upload CSV"])
horizon = st.sidebar.slider("Forecast horizon (days)", 7, 30, 14)
safety_factor = st.sidebar.slider("Safety stock factor", 0.5, 2.5, 1.5, 0.1)
default_capacity = st.sidebar.number_input("Default supplier capacity (units)", 100, 100000, 5000, 100)

if source == "Demo dataset":
    raw = make_demo_data()
else:
    upload = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if upload is None:
        st.markdown('<div class="hero"><h1>Intelligent Supply Chain Optimization</h1><p>Forecast demand. Plan replenishment. Reduce stockouts.</p></div>', unsafe_allow_html=True)
        st.info("Upload a CSV with date, product_id, demand, inventory and lead_time_days columns, or choose Demo dataset.")
        st.stop()
    try:
        raw = pd.read_csv(upload)
    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        st.stop()

try:
    data = prepare_data(raw, default_capacity)
except ValueError as e:
    st.error(str(e))
    st.stop()

st.markdown('<div class="hero"><h1>Intelligent Supply Chain Optimization</h1><p>XGBoost demand forecasting + OR-Tools replenishment planning</p></div>', unsafe_allow_html=True)
latest = data.sort_values("date").groupby("product_id").tail(1)
m1,m2,m3 = st.columns(3)
m1.metric("Products monitored", f"{data.product_id.nunique():,}")
m2.metric("Rows analysed", f"{len(data):,}")
m3.metric("Latest inventory", f"{int(latest.inventory.sum()):,} units")

overview, forecast_tab, plan_tab, dataset_tab = st.tabs(["Overview", "Demand Forecast", "Replenishment Plan", "Dataset"])
with overview:
    daily = data.groupby("date", as_index=False).agg(demand=("demand","sum"), inventory=("inventory","sum"))
    st.plotly_chart(px.line(daily, x="date", y=["demand","inventory"], title="Daily demand vs recorded inventory"), use_container_width=True)
    totals = data.groupby("product_id", as_index=False).demand.sum().sort_values("demand", ascending=False)
    st.plotly_chart(px.bar(totals, x="product_id", y="demand", title="Historical demand by product"), use_container_width=True)

with st.spinner("Training XGBoost and optimizing replenishment..."):
    try:
        forecasts = forecast_all_products(data, horizon)
        plan = optimize_replenishment(data, forecasts, safety_factor)
    except Exception as e:
        st.error(f"Could not complete analysis: {e}")
        st.stop()

with forecast_tab:
    st.subheader(f"Demand forecast · next {horizon} days")
    st.caption("Estimates use historical demand lags, rolling averages and calendar features.")
    st.plotly_chart(px.line(forecasts, x="date", y="forecast_demand", color="product_id", title="Forecast demand by product"), use_container_width=True)
    summary = forecasts.groupby("product_id", as_index=False).forecast_demand.sum().rename(columns={"forecast_demand":"forecast_units"})
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.download_button("Download forecast CSV", forecasts.to_csv(index=False).encode(), "demand_forecast.csv", "text/csv")

with plan_tab:
    st.subheader("Optimized replenishment recommendations")
    st.caption("OR-Tools allocates replenishment while accounting for target stock, lead time and supplier capacity.")
    x,y,z = st.columns(3)
    x.metric("Recommended order", f"{int(plan.recommended_order_units.sum()):,} units")
    y.metric("Uncovered target", f"{int(plan.uncovered_units.sum()):,} units")
    z.metric("Products needing stock", int((plan.recommended_order_units > 0).sum()))
    st.dataframe(plan, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(plan, x="product_id", y=["recommended_order_units","uncovered_units"], barmode="group", title="Order allocation by product"), use_container_width=True)
    st.download_button("Download replenishment plan", plan.to_csv(index=False).encode(), "replenishment_plan.csv", "text/csv")

with dataset_tab:
    st.write(f"{len(data):,} rows · {data.product_id.nunique()} products")
    st.dataframe(data.head(100), use_container_width=True, hide_index=True)
    st.download_button("Download prepared dataset", data.to_csv(index=False).encode(), "prepared_dataset.csv", "text/csv")

st.divider()
st.caption("Day 03 project • Synthetic data is for demonstration; validate forecasts before operational use.")

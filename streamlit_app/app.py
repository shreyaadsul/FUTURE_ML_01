import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="AI Sales Forecast Dashboard",
    layout="wide",
    page_icon="📊"
)

# Load Data
forecast = pd.read_csv("models/forecast.csv")
data = pd.read_csv("data/sales.csv")

forecast['ds'] = pd.to_datetime(forecast['ds'])
data['date'] = pd.to_datetime(data['date'])

# Sidebar
st.sidebar.header("🔧 Dashboard Settings")
show_history = st.sidebar.checkbox("Show Historical Data", value=True)
show_forecast = st.sidebar.checkbox("Show Forecast", value=True)
forecast_days = st.sidebar.slider("Forecast Range (days):", 30, 365, 90)

st.sidebar.markdown("---")
st.sidebar.write("📁 **Dataset Info**")
st.sidebar.write(f"Rows: {len(data)}")
st.sidebar.write(f"Date Range: {data['date'].min().date()} → {data['date'].max().date()}")

# Title
st.title("📈 AI-Powered Sales Forecasting Dashboard")
st.markdown("A beautiful and interactive dashboard generated using **Streamlit + Prophet + Plotly**")

############################
# KPI CARDS
############################
col1, col2, col3 = st.columns(3)

latest_sales = data.tail(30)["sales"].mean()
next_30_sales = forecast.tail(30)["yhat"].mean()
growth = ((next_30_sales - latest_sales) / (latest_sales + 1e-8)) * 100

col1.metric("📦 Avg Sales (Last 30 Days)", f"{latest_sales:.0f}")
col2.metric("🔮 Predicted Sales (Next 30 Days)", f"{next_30_sales:.0f}")
col3.metric("📉 Expected Growth", f"{growth:.2f}%")

st.markdown("---")

############################
# TABS FOR BETTER UI
############################
tab1, tab2, tab3 = st.tabs(["📊 Overview", "🔮 Forecast", "📉 Trend & Seasonality"])

############################
# TAB 1 — OVERVIEW
############################
with tab1:
    st.subheader("📊 Historical Sales Data (Interactive)")

    fig1 = px.line(
        data,
        x="date",
        y="sales",
        title="Sales Over Time",
        template="plotly_white"
    )
    fig1.update_traces(line_color="#4B9CD3", line_width=3)
    st.plotly_chart(fig1, use_container_width=True)

############################
# TAB 2 — FORECAST
############################
with tab2:
    st.subheader("🔮 Forecast Visualization")

    fig2 = go.Figure()

    # Main Prediction Line
    fig2.add_trace(go.Scatter(
        x=forecast["ds"],
        y=forecast["yhat"],
        mode="lines",
        name="Predicted Sales",
        line=dict(color="#E76F51", width=3)
    ))

    # Confidence Interval
    fig2.add_trace(go.Scatter(
        x=forecast["ds"],
        y=forecast["yhat_upper"],
        mode="lines",
        line=dict(width=0),
        showlegend=False
    ))
    fig2.add_trace(go.Scatter(
        x=forecast["ds"],
        y=forecast["yhat_lower"],
        fill="tonexty",
        mode="lines",
        name="Confidence Interval",
        line=dict(width=0),
        fillcolor="rgba(231,111,81,0.2)"
    ))

    fig2.update_layout(
        title="Forecast with Confidence Interval",
        template="plotly_white"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.download_button(
        "⬇️ Download Forecast CSV",
        forecast.to_csv(index=False),
        "forecast.csv"
    )

############################
# TAB 3 — TREND & SEASONALITY
############################
with tab3:
    st.subheader("📉 Trend & Seasonality Analysis")

    trend = forecast[["ds", "trend"]].dropna()
    fig3 = px.line(trend, x="ds", y="trend", title="Trend Component", template="plotly_white")
    st.plotly_chart(fig3, use_container_width=True)

    yearly = forecast[["ds", "yearly"]].dropna()
    fig4 = px.line(yearly, x="ds", y="yearly", title="Yearly Seasonality", template="plotly_white")
    st.plotly_chart(fig4, use_container_width=True)

    weekly = forecast[["ds", "weekly"]].dropna()
    fig5 = px.line(weekly, x="ds", y="weekly", title="Weekly Seasonality", template="plotly_white")
    st.plotly_chart(fig5, use_container_width=True)

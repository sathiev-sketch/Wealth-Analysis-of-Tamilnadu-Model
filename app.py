import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
import forecast_utils as fu

HERE = Path(__file__).parent
st.set_page_config(page_title="TN fiscal forecast", layout="wide")
st.title("Tamil Nadu fiscal forecast")
st.warning("Synthetic data, not for official use. Amounts in Rs crore.")


@st.cache_data
def default_data():
    return fu.validate(pd.read_csv(HERE / "tn_fiscal_synthetic_monthly.csv"))


@st.cache_resource
def saved_bundle():
    try:
        return joblib.load(HERE / "models" / "bundle.joblib")
    except Exception:  # missing file or different library versions: train again
        return fu.train_bundle(default_data())


@st.cache_resource(show_spinner="Backtesting and fitting on your file (a minute or so)...", max_entries=5)
def fit_upload(data):
    return fu.train_bundle(data)


target = st.sidebar.selectbox("Target", fu.TARGETS, format_func=lambda s: s.replace("_", " ").title())
horizon = st.sidebar.slider("Months ahead", 1, 12, 12)
upload = st.sidebar.file_uploader("Upload CSV (same columns)", type="csv")

try:
    if upload is None:
        df, bundle = default_data(), saved_bundle()
    else:
        df = fu.validate(pd.read_csv(upload))
        bundle = fit_upload(df)
except Exception as e:
    st.error(f"Could not use this file: {e}")
    st.stop()

fc = bundle["forecasts"][target].head(horizon)
st.caption(f"Model: {bundle['best'][target]}. Data ends {bundle['data_end']:%B %Y}.")

fig = go.Figure()
fig.add_scatter(x=df.date, y=df[target], name="History")
for lvl, alpha in ((95, 0.15), (80, 0.3)):
    fig.add_scatter(x=fc.date, y=fc[f"high_{lvl}"], line_width=0, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=fc.date, y=fc[f"low_{lvl}"], line_width=0, fill="tonexty",
                    fillcolor=f"rgba(255,127,14,{alpha})", name=f"{lvl}% interval")
fig.add_scatter(x=fc.date, y=fc.forecast, name="Forecast", mode="lines+markers",
                line_color="rgb(255,127,14)")
fig.update_layout(yaxis_title="Rs crore", hovermode="x unified")
st.plotly_chart(fig)

st.subheader("Forecast")
table = fc.assign(date=fc.date.dt.strftime("%b %Y"))
st.dataframe(table, hide_index=True)
st.download_button("Download forecast CSV", table.to_csv(index=False),
                   f"forecast_{target}.csv", "text/csv")

st.subheader("Totals by fiscal year")
both = pd.concat([df[["date", target]].rename(columns={target: "value"}).assign(kind="actual"),
                  fc[["date", "forecast"]].rename(columns={"forecast": "value"}).assign(kind="forecast")])
start = both.date.dt.year - (both.date.dt.month < 4)
both["fiscal_year"] = start.astype(str) + "-" + (start + 1).astype(str).str[2:]
totals = both.groupby(["fiscal_year", "kind"]).agg(total=("value", "sum"), months=("value", "size"))
st.dataframe(totals.round(0).tail(5))

st.subheader("Backtest: how past forecasts did")
bt = bundle["backtest"]
st.dataframe(fu.scores(bt[bt.target == target], ["model"]).sort_values("MAPE"))
st.caption("The last three 12-month blocks, each forecast from earlier data only. "
           "The chosen model's score is somewhat optimistic, as these blocks also picked it.")
st.dataframe(bundle["coverage"].query("target == @target"), hide_index=True)

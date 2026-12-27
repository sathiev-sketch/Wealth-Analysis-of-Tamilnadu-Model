"""Data checks, models, backtest and forecasting. Shared by the notebook and app.py."""
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import lightgbm as lgb

TARGETS = ["revenue_receipts", "own_tax_revenue", "revenue_exp"]
TAXES = ["sgst", "sales_tax", "state_excise", "vehicle_tax", "stamps_reg", "other_own_tax"]
REQUIRED = ["date", "fiscal_year", "fiscal_month", "gsdp_annual", "covid_flag", "gst_regime",
            "union_share", "grants", "non_tax", "capital_exp", "net_lending_other",
            "revenue_deficit", "fiscal_deficit"] + TAXES + TARGETS
BASELINES = ["Seasonal naive", "Seasonal naive + growth"]
MODELS = BASELINES + ["Exponential Smoothing", "SARIMAX", "Ridge", "LightGBM"]


def validate(raw):
    """Return a cleaned copy, or raise ValueError explaining what is wrong."""
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    num = [c for c in REQUIRED if c not in ("date", "fiscal_year")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    bad = df[REQUIRED].isna().sum()
    if bad.any():
        raise ValueError("Blank or unreadable values in: " + ", ".join(bad[bad > 0].index))
    df = df.sort_values("date").reset_index(drop=True)
    expected = pd.date_range(df.date.iloc[0], periods=len(df), freq="MS")
    if not (df.date.values == expected.values).all():
        raise ValueError("Dates must be consecutive month starts with no gaps or repeats.")
    if len(df) < 72:
        raise ValueError("At least 72 months are needed.")
    if (df[TARGETS] <= 0).any().any():
        raise ValueError("Target columns must be greater than zero.")
    checks = {
        "own_tax_revenue": df.own_tax_revenue - df[TAXES].sum(axis=1),
        "revenue_receipts": df.revenue_receipts - df[["own_tax_revenue", "union_share", "grants", "non_tax"]].sum(axis=1),
        "revenue_deficit": df.revenue_deficit - (df.revenue_exp - df.revenue_receipts),
        "fiscal_deficit": df.fiscal_deficit - (df.revenue_deficit + df.capital_exp + df.net_lending_other),
    }
    for name, gap in checks.items():
        if gap.abs().max() > 1:
            raise ValueError(f"{name} does not add up (largest gap {gap.abs().max():.2f}).")
    return df


def _naive(df, target, h, growth):
    y = df[target].to_numpy()
    base = y[-12:][:h]
    return base * (y[-12:].sum() / y[-24:-12].sum()) if growth else base


def _smoothing(df, target, h):
    y = np.log(df[target].to_numpy()).copy()
    covid = df.covid_flag.to_numpy().astype(bool)
    for i in np.where(covid)[0]:
        near = [j for j in (i - 12, i + 12, i - 24, i + 24) if 0 <= j < len(y) and not covid[j]]
        y[i] = np.mean(y[near[:2]])
    s = pd.Series(y, index=pd.DatetimeIndex(df.date, freq="MS"))
    fit = ExponentialSmoothing(s, trend="add", damped_trend=True, seasonal="add",
                               seasonal_periods=12, initialization_method="estimated").fit()
    return np.exp(fit.forecast(h).to_numpy())


def _sarimax(df, target, h):
    y = np.log(df[target].to_numpy())
    X = df[["covid_flag", "gst_regime"]].to_numpy(float)
    future = np.tile([0.0, 1.0], (h, 1))
    best = None
    for order in [(1, 0, 0), (0, 0, 1), (1, 0, 1)]:        # small search, chosen by AIC
        fit = SARIMAX(y, exog=X, order=order, seasonal_order=(0, 1, 1, 12), trend="c",
                      enforce_stationarity=True).fit(disp=False, maxiter=200)
        if best is None or fit.aic < best.aic:
            best = fit
    return np.exp(best.forecast(h, exog=future))


def _features(df, target, t, h):
    """Features for forecasting month t+h using data up to month t (h is 1..12)."""
    y = df[target].to_numpy()
    base = t + h - 12                                      # same month a year earlier
    month = (df.date.iloc[t].month - 1 + h) % 12 + 1
    fy = df.date.dt.year - (df.date.dt.month < 4)
    gsdp = df.gsdp_annual.groupby(fy).first()
    f0 = fy.iloc[t]                                        # only completed years are used
    g = np.log(gsdp[f0 - 1] / gsdp[f0 - 2]) if (f0 - 2) in gsdp.index else 0.0
    return {
        "h": h,
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "is_march": int(month == 3),
        "growth_12m": np.log(y[t-11:t+1].sum() / y[t-23:t-11].sum()),
        "growth_3m": np.log(y[t-2:t+1].sum() / y[t-14:t-11].sum()),
        "season_position": np.log(y[base] / y[t-11:t+1].mean()),
        "gsdp_growth_lagged": g,
        "covid_base": df.covid_flag.iloc[base],
        "covid_target": df.covid_flag.iloc[t + h] if t + h < len(df) else 0,
        "gst_base": df.gst_regime.iloc[base],
    }


def _ml(df, target, h, kind):
    y = df[target].to_numpy()
    n = len(y)
    rows, out = [], []
    for t in range(23, n - 1):
        for k in range(1, 13):
            if t + k < n:
                rows.append(_features(df, target, t, k))
                out.append(np.log(y[t + k] / y[t + k - 12]))  # growth over last year
    X = pd.DataFrame(rows)
    if kind == "Ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    else:
        model = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=7,
                                  min_child_samples=30, random_state=42, verbose=-1,
                                  deterministic=True, force_col_wise=True, n_jobs=1)
    model.fit(X, out)
    Xf = pd.DataFrame([_features(df, target, n - 1, k) for k in range(1, h + 1)])
    return y[n - 12:n - 12 + h] * np.exp(model.predict(Xf))


def predict(df, target, name, h=12):
    """Forecast the h months after the end of df with the named model."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "Seasonal naive":
            return _naive(df, target, h, False)
        if name == "Seasonal naive + growth":
            return _naive(df, target, h, True)
        if name == "Exponential Smoothing":
            return _smoothing(df, target, h)
        if name == "SARIMAX":
            return _sarimax(df, target, h)
        return _ml(df, target, h, name)


def backtest(df, folds=3):
    """Expanding window: hold out each of the last `folds` 12-month blocks in turn."""
    rows = []
    for k in range(folds, 0, -1):
        cut = len(df) - 12 * k
        train, test = df.iloc[:cut], df.iloc[cut:cut + 12]
        label = f"{test.date.iloc[0]:%b %Y} to {test.date.iloc[-1]:%b %Y}"
        for target in TARGETS:
            for name in MODELS:
                pred = predict(train, target, name)
                for h, (d, a, p) in enumerate(zip(test.date, test[target], pred), 1):
                    rows.append((label, target, name, h, d, a, p))
    return pd.DataFrame(rows, columns=["year", "target", "model", "h", "date", "actual", "pred"])


def scores(bt, by):
    e = bt.assign(ae=(bt.actual - bt.pred).abs(), se=(bt.actual - bt.pred) ** 2)
    e["ape"] = e.ae / e.actual * 100
    out = e.groupby(by).agg(MAE=("ae", "mean"), RMSE=("se", "mean"), MAPE=("ape", "mean"))
    out["RMSE"] = np.sqrt(out.RMSE)
    return out.round(1)


def choose(bt):
    """Lowest MAPE per target. A baseline wins unless a model is strictly better."""
    s = scores(bt, ["target", "model"])
    best = {}
    for t in TARGETS:
        m = s.loc[t, "MAPE"]
        base = m[BASELINES].idxmin()
        other = m.drop(BASELINES).idxmin()
        best[t] = other if m[other] < m[base] else base
    return best


def half_widths(errors):
    """Interval half-widths (log scale) from past errors, with a small-sample adjustment."""
    e = np.sort(np.abs(errors))
    n = len(e)
    return {lvl: e[min(int(np.ceil((n + 1) * lvl / 100)), n) - 1] for lvl in (80, 95)}


def log_errors(bt, target, name):
    b = bt[(bt.target == target) & (bt.model == name)]
    return b.year.to_numpy(), np.log(b.actual / b.pred).to_numpy()


def coverage(bt, best):
    """Build intervals from two backtest years and test them on the third."""
    rows = []
    for t, name in best.items():
        year, err = log_errors(bt, t, name)
        hits = {80: [], 95: []}
        for y in np.unique(year):
            w = half_widths(err[year != y])
            for lvl in hits:
                hits[lvl] += list(np.abs(err[year == y]) <= w[lvl])
        rows.append((t, name, 100 * np.mean(hits[80]), 100 * np.mean(hits[95])))
    return pd.DataFrame(rows, columns=["target", "model", "covered_80", "covered_95"]).round(1)


def make_forecast(df, target, name, errors):
    pred = predict(df, target, name, 12)
    out = pd.DataFrame({"date": pd.date_range(df.date.iloc[-1], periods=13, freq="MS")[1:],
                        "forecast": pred})
    for lvl, w in half_widths(errors).items():
        out[f"low_{lvl}"] = pred * np.exp(-w)
        out[f"high_{lvl}"] = pred * np.exp(w)
    cols = out.columns.drop("date")
    out[cols] = out[cols].round(2)
    return out


def train_bundle(df):
    bt = backtest(df)
    best = choose(bt)
    forecasts = {t: make_forecast(df, t, m, log_errors(bt, t, m)[1]) for t, m in best.items()}
    return {"backtest": bt, "best": best, "forecasts": forecasts, "coverage": coverage(bt, best),
            "data_end": df.date.iloc[-1]}

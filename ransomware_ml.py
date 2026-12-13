from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

DATA_URL = "https://huggingface.co/datasets/threatcluster/ransomware-leak-site-victims/resolve/main/data.jsonl"
FEATURES = ["lag_1", "lag_7", "lag_14", "lag_28", "day_of_week", "month"]
TARGET = "daily_listing_count"

def ensure_dataset(path="data.jsonl"):
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": "RansomwareListingML/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as output:
        output.write(response.read())
    return path

def prepare_data(path="data.jsonl"):
    raw_path = ensure_dataset(path)
    df = pd.read_json(raw_path, lines=True)
    required = {"group_name", "victim_name", "country", "sector", "discovered", "is_headline_style"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom dataset tidak ditemukan: {sorted(missing)}")

    clean = df.copy()
    for col in ["group_name", "victim_name", "country", "sector"]:
        clean[col] = clean[col].astype("string").str.strip()
    clean = clean[clean["is_headline_style"] == False].copy()
    clean["country"] = clean["country"].fillna("Unknown")
    clean["sector"] = clean["sector"].fillna("Not Found")

    clean["discovered"] = pd.to_datetime(clean["discovered"], errors="coerce", utc=True)
    clean = clean.dropna(subset=["discovered"])
    start = pd.Timestamp("2024-01-01", tz="UTC")
    end_exclusive = pd.Timestamp("2026-09-07", tz="UTC")
    clean = clean[(clean["discovered"] >= start) & (clean["discovered"] < end_exclusive)].copy()

    daily = clean.groupby(clean["discovered"].dt.floor("D")).size()
    dates = pd.date_range("2024-01-01", "2026-09-06", freq="D", tz="UTC")
    daily = daily.reindex(dates, fill_value=0)
    daily_df = pd.DataFrame({"date": dates, TARGET: daily.values})

    model_df = daily_df.copy()
    for lag in [1, 7, 14, 28]:
        model_df[f"lag_{lag}"] = model_df[TARGET].shift(lag)
    model_df["day_of_week"] = model_df["date"].dt.dayofweek
    model_df["month"] = model_df["date"].dt.month
    model_df = model_df.dropna(subset=["lag_1", "lag_7", "lag_14", "lag_28"]).reset_index(drop=True)
    return df, clean, daily_df, model_df

def evaluate(y_true, y_pred):
    total = np.sum(np.abs(y_true))
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "WAPE (%)": (np.sum(np.abs(y_true - y_pred)) / total * 100) if total else np.nan,
    }

def train_project(data_path="data.jsonl", output_dir="results"):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    raw, clean, daily_df, model_df = prepare_data(data_path)
    X = model_df[FEATURES].astype(float)
    y = model_df[TARGET].astype(float)
    split = int(len(model_df) * .80)
    X_train, X_test = X.iloc[:split].copy(), X.iloc[split:].copy()
    y_train, y_test = y.iloc[:split].copy(), y.iloc[split:].copy()

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=.05, max_depth=2, random_state=42),
    }
    cv = TimeSeriesSplit(n_splits=5); cv_rows=[]
    for name, estimator in candidates.items():
        scores=[]
        for tr, va in cv.split(X_train):
            model=clone(estimator); model.fit(X_train.iloc[tr], y_train.iloc[tr])
            pred=np.maximum(model.predict(X_train.iloc[va]),0)
            scores.append(np.sqrt(mean_squared_error(y_train.iloc[va],pred)))
        cv_rows.append({"Model":name,"Rata-rata RMSE":float(np.mean(scores)),"Standar Deviasi RMSE":float(np.std(scores))})
    cv_df=pd.DataFrame(cv_rows).sort_values("Rata-rata RMSE").reset_index(drop=True)
    best_name=cv_df.loc[0,"Model"]; best_model=clone(candidates[best_name]); best_model.fit(X_train,y_train)
    pred=np.maximum(best_model.predict(X_test),0)
    baseline=X_test["lag_7"].to_numpy(dtype=float)
    dates=model_df["date"].iloc[split:].reset_index(drop=True)
    pred_df=pd.DataFrame({"date":dates,"aktual":y_test.to_numpy(),"prediksi_model":pred,"prediksi_baseline_lag_7":baseline})
    rows=[{"Model":best_name,**evaluate(y_test.to_numpy(),pred)},{"Model":"Baseline lag_7",**evaluate(y_test.to_numpy(),baseline)}]
    eval_df=pd.DataFrame(rows)
    pred_df["residual"]=pred_df["aktual"]-pred_df["prediksi_model"]

    model_df.to_csv(output_dir/"dataset_prepared.csv",index=False)
    cv_df.to_csv(output_dir/"hasil_cross_validation.csv",index=False)
    eval_df.to_csv(output_dir/"hasil_evaluasi_model.csv",index=False)
    pred_df.to_csv(output_dir/"hasil_prediksi_ransomware.csv",index=False)
    joblib.dump(best_model,output_dir/"model_ransomware_terbaik.pkl")
    return {"raw":raw,"clean":clean,"daily":daily_df,"model_data":model_df,"cv":cv_df,"metrics":eval_df,"predictions":pred_df,"model":best_model,"model_name":best_name}

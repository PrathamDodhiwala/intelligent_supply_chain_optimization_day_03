import numpy as np
import pandas as pd
from xgboost import XGBRegressor

FEATURES = ["product_code","lag_1","lag_7","lag_14","rolling_mean_7","rolling_mean_14","dayofweek","month"]

def forecast_all_products(data, horizon=14):
    frame = data[["date","product_id","demand"]].copy().sort_values(["product_id","date"])
    frame["product_code"] = frame["product_id"].astype("category").cat.codes
    grouped = frame.groupby("product_id")["demand"]
    frame["lag_1"] = grouped.shift(1)
    frame["lag_7"] = grouped.shift(7)
    frame["lag_14"] = grouped.shift(14)
    frame["rolling_mean_7"] = grouped.transform(lambda s:s.shift(1).rolling(7).mean())
    frame["rolling_mean_14"] = grouped.transform(lambda s:s.shift(1).rolling(14).mean())
    frame["dayofweek"] = frame["date"].dt.dayofweek
    frame["month"] = frame["date"].dt.month
    train = frame.dropna(subset=FEATURES+["demand"])
    if len(train) < 30:
        raise ValueError("At least 30 valid daily observations are required; 30+ per product is recommended.")
    model = XGBRegressor(n_estimators=180,max_depth=4,learning_rate=0.04,
                         subsample=0.9,colsample_bytree=0.9,objective="reg:squarederror",
                         random_state=42,n_jobs=2)
    model.fit(train[FEATURES],train["demand"])
    history = {p:g.sort_values("date").demand.astype(float).tolist() for p,g in frame.groupby("product_id")}
    last_dates = frame.groupby("product_id").date.max().to_dict()
    codes = {p:i for i,p in enumerate(sorted(history))}
    output = []
    for step in range(1,horizon+1):
        for sku, values in history.items():
            next_date = last_dates[sku] + pd.Timedelta(days=step)
            a = np.asarray(values,dtype=float)
            row = pd.DataFrame([{"product_code":codes[sku],"lag_1":a[-1],
                "lag_7":a[-7] if len(a)>=7 else a.mean(),
                "lag_14":a[-14] if len(a)>=14 else a.mean(),
                "rolling_mean_7":a[-7:].mean(),"rolling_mean_14":a[-14:].mean(),
                "dayofweek":next_date.dayofweek,"month":next_date.month}])
            prediction = max(0.0,float(model.predict(row[FEATURES])[0]))
            output.append({"date":next_date,"product_id":sku,"forecast_demand":round(prediction,2)})
            values.append(prediction)
    return pd.DataFrame(output)

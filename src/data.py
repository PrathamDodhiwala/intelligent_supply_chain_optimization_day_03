import numpy as np
import pandas as pd

REQUIRED = ["date", "product_id", "demand", "inventory", "lead_time_days"]

def make_demo_data(seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=210, freq="D")
    products = ["SKU-1001","SKU-1002","SKU-1003","SKU-1004","SKU-1005","SKU-1006"]
    base = [42,65,28,80,35,54]
    lead = [5,8,4,10,6,7]
    rows = []
    for i, sku in enumerate(products):
        noise = rng.normal(0, base[i]*0.12, len(dates))
        weekly = 1 + 0.18*np.sin(np.arange(len(dates))*2*np.pi/7)
        trend = np.linspace(0.9,1.15,len(dates))
        demand = np.maximum(1,np.round(base[i]*weekly*trend+noise)).astype(int)
        for idx in rng.choice(np.arange(20,len(dates)-5), size=4, replace=False):
            demand[idx] = int(demand[idx]*rng.uniform(1.7,2.3))
        inventory = np.maximum(0,np.round(base[i]*9+rng.normal(0,base[i],len(dates))).astype(int))
        for j, date in enumerate(dates):
            rows.append({"date":date,"product_id":sku,"demand":int(demand[j]),
                         "inventory":int(inventory[j]),"lead_time_days":lead[i],
                         "supplier_capacity_units":900})
    return pd.DataFrame(rows)

def prepare_data(df, default_capacity=5000):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required CSV columns: " + ", ".join(missing))
    if df.empty:
        raise ValueError("The dataset is empty.")
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for c in ["demand","inventory","lead_time_days"]:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = data.dropna(subset=REQUIRED)
    if data.empty:
        raise ValueError("No valid rows remain after parsing dates and numeric values.")
    if (data[["demand","inventory","lead_time_days"]] < 0).any().any():
        raise ValueError("Demand, inventory and lead time cannot be negative.")
    if "supplier_capacity_units" not in data:
        data["supplier_capacity_units"] = default_capacity
    data["supplier_capacity_units"] = pd.to_numeric(data["supplier_capacity_units"], errors="coerce").fillna(default_capacity).clip(lower=0)
    data["product_id"] = data["product_id"].astype(str)
    data = data.sort_values(["product_id","date"]).drop_duplicates(["product_id","date"], keep="last")
    return data.reset_index(drop=True)

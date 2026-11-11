# Day 03 — Intelligent Supply Chain Optimization

A Streamlit application combining XGBoost demand forecasting with Google OR-Tools inventory replenishment optimization.

## Features
- Synthetic demo dataset (no separate download required)
- CSV upload and schema validation
- Product-level demand forecasts using lag and rolling-window features
- Forecast horizon from 7 to 30 days
- Safety stock estimate using recent demand variability and supplier lead time
- OR-Tools constraint-based replenishment plan
- Interactive charts and downloadable CSV outputs

## CSV format

Required columns: `date`, `product_id`, `demand`, `inventory`, `lead_time_days`.
Optional column: `supplier_capacity_units`.

Example:
```csv
date,product_id,demand,inventory,lead_time_days,supplier_capacity_units
2026-10-01,SKU-1001,42,350,5,900
2026-10-02,SKU-1001,45,330,5,900
```

Use daily data. At least 30 valid observations overall are required; 30+ observations per product are recommended.

## Windows / VS Code setup

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip --timeout 600 --retries 10
python -m pip install -r requirements.txt --no-cache-dir --timeout 600 --retries 10
streamlit run app.py
```

If activation is blocked:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Run tests:
```powershell
pytest -q
```

## Structure
```text
day_03_intelligent_supply_chain_optimization/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── forecasting.py
│   └── optimizer.py
└── tests/
    └── test_core.py
```

## Workflow
1. Load demo data or upload a CSV.
2. Validate and prepare daily product records.
3. Train XGBoost using historical demand lags, rolling averages and calendar features.
4. Forecast demand for the selected horizon.
5. Estimate safety stock from demand variability and supplier lead time.
6. Use OR-Tools CP-SAT to recommend replenishment quantities under supplier-capacity constraints.
7. Review and download the forecast and replenishment plan.

## Limitations
The demo data is synthetic. This is a simplified planning model: it does not model multiple warehouses, shipping routes, expiry, minimum order quantities or uncertain supplier lead times. Validate recommendations before operational use.

## GitHub description
An interactive supply-chain planning application combining XGBoost demand forecasting with OR-Tools inventory replenishment optimization.

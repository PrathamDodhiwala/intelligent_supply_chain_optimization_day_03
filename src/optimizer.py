import pandas as pd
from ortools.sat.python import cp_model

def optimize_replenishment(data, forecasts, safety_factor=1.5):
    latest = data.sort_values("date").groupby("product_id").tail(1).set_index("product_id")
    totals = forecasts.groupby("product_id").forecast_demand.sum()
    model = cp_model.CpModel()
    variables, rows = {}, []
    for sku, forecast_total in totals.items():
        current = int(round(float(latest.loc[sku,"inventory"])))
        lead = max(1,int(round(float(latest.loc[sku,"lead_time_days"]))))
        recent = data.loc[data.product_id==sku,"demand"].tail(30)
        std = float(recent.std()) if len(recent)>1 else 0.0
        safety = int(round(safety_factor*std*(lead**0.5)))
        target = int(round(float(forecast_total))) + safety
        cap = max(0,int(round(float(latest.loc[sku,"supplier_capacity_units"]))))
        order = model.NewIntVar(0,cap,f"order_{len(variables)}")
        shortage = model.NewIntVar(0,max(0,target),f"shortage_{len(variables)}")
        model.Add(current+order+shortage>=target)
        variables[sku]=(order,shortage)
        rows.append({"product_id":sku,"current_inventory_units":current,
          "forecast_demand_units":int(round(forecast_total)),"safety_stock_units":safety,
          "target_inventory_units":target,"supplier_capacity_units":cap,"lead_time_days":lead})
    model.Minimize(sum(100*short+order for order,short in variables.values()))
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=5.0
    status=solver.Solve(model)
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        raise RuntimeError("OR-Tools could not find a feasible replenishment plan.")
    for row in rows:
        order,short=variables[row["product_id"]]
        row["recommended_order_units"]=solver.Value(order)
        row["uncovered_units"]=solver.Value(short)
    return pd.DataFrame(rows).sort_values("recommended_order_units",ascending=False).reset_index(drop=True)

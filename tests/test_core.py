from src.data import make_demo_data, prepare_data
from src.forecasting import forecast_all_products
from src.optimizer import optimize_replenishment

def test_demo_dataset():
    data=prepare_data(make_demo_data())
    assert data.product_id.nunique() == 6
    assert len(data) > 500

def test_forecast_and_plan():
    data=prepare_data(make_demo_data())
    forecast=forecast_all_products(data,7)
    assert len(forecast)==data.product_id.nunique()*7
    plan=optimize_replenishment(data,forecast)
    assert (plan.recommended_order_units>=0).all()

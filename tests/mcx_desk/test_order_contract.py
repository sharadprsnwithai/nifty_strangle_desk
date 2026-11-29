import inspect
from strategy.mcx_desk.order_manager import McxOrderManager


def test_mcx_order_manager_has_place_limit_with_retries_contract():
    sig = inspect.signature(McxOrderManager.place_limit_with_retries)
    params = list(sig.parameters.keys())
    for expected in ("tradingsymbol", "exchange", "side", "quantity", "product", "price_ladder", "tick_size"):
        assert expected in params

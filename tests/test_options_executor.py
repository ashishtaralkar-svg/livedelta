"""OptionsExecutor: side-aware (sell/buy) direction mapping, order side on open
and close, and that default (sell) behavior is byte-for-byte unchanged."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from deltabot.config import Settings
from deltabot.core.options_executor import OptionsExecutor
from deltabot.enums import OptionType, Side, SignalDir
from deltabot.exchange.rest_client import DeltaRestError
from deltabot.models import OrderResult


def _settings(**kw) -> Settings:
    base = dict(option_contracts=25, option_min_available_balance=0.0, option_leverage=0)
    base.update(kw)
    return Settings(_env_file=None, **base)


def _fake_rest(fill_price=900.0):
    chain = {
        OptionType.CALL: [{"symbol": "C-BTC-64000-180726", "strike": 64000, "product_id": 111, "mark_price": fill_price}],
        OptionType.PUT: [{"symbol": "P-BTC-64000-180726", "strike": 64000, "product_id": 222, "mark_price": fill_price}],
    }
    rest = MagicMock()
    rest.get_option_chain = MagicMock(side_effect=lambda underlying, expiry, otype: chain[otype])
    rest.place_market_order = MagicMock(return_value=OrderResult(
        order_id=1, product_id=111, side=Side.SELL, size=25, average_fill_price=fill_price,
    ))
    return rest


async def test_sell_side_bull_signal_sells_put_default_unchanged() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings())   # option_side defaults to "sell"
    fill, symbol = await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    assert symbol == "P-BTC-64000-180726"
    order_side = ex._rest.place_market_order.call_args.args[2]
    assert order_side == Side.SELL


async def test_sell_side_bear_signal_sells_call() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="sell"))
    fill, symbol = await ex.open_option_by_premium(SignalDir.SHORT.value, 900.0)
    assert symbol == "C-BTC-64000-180726"
    assert ex._rest.place_market_order.call_args.args[2] == Side.SELL


async def test_buy_side_bull_signal_buys_call() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="buy"))
    fill, symbol = await ex.open_option_by_premium(SignalDir.LONG.value, 500.0)
    assert symbol == "C-BTC-64000-180726"          # bullish -> CALL (mirror of sell side)
    assert ex._rest.place_market_order.call_args.args[2] == Side.BUY


async def test_buy_side_bear_signal_buys_put() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="buy"))
    fill, symbol = await ex.open_option_by_premium(SignalDir.SHORT.value, 500.0)
    assert symbol == "P-BTC-64000-180726"
    assert ex._rest.place_market_order.call_args.args[2] == Side.BUY


async def test_sell_side_close_buys_back_reduce_only() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="sell"))
    await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    ex._rest.place_market_order.reset_mock()
    await ex.close_option()
    args = ex._rest.place_market_order.call_args
    assert args.args[2] == Side.BUY and args.args[3] is True   # reduce_only


async def test_close_when_position_already_gone_clears_tracking() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="sell"))
    await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    ex._rest.place_market_order = MagicMock(side_effect=DeltaRestError(
        'POST /v2/orders -> 400: {"error":{"code":"no_position_for_reduce_only"},"success":false}'))
    assert await ex.close_option() is None
    assert not ex.has_open_position


async def test_close_other_errors_still_raise_and_keep_tracking() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="sell"))
    await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    ex._rest.place_market_order = MagicMock(side_effect=DeltaRestError("POST /v2/orders -> 500: boom"))
    with pytest.raises(DeltaRestError):
        await ex.close_option()
    assert ex.has_open_position


async def test_side_override_buys_at_strike_and_closes_by_selling() -> None:
    from datetime import date
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="sell"), side="buy")
    fill, symbol = await ex.open_option_at_strike(OptionType.CALL, date(2026, 7, 18), 64100)
    assert symbol == "C-BTC-64000-180726" and ex.tracked_strike == 64000
    assert ex._rest.place_market_order.call_args.args[2] == Side.BUY
    await ex.close_option()
    args = ex._rest.place_market_order.call_args
    assert args.args[2] == Side.SELL and args.args[3] is True


async def test_buy_side_close_sells_reduce_only() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="buy"))
    await ex.open_option_by_premium(SignalDir.LONG.value, 500.0)
    ex._rest.place_market_order.reset_mock()
    await ex.close_option()
    args = ex._rest.place_market_order.call_args
    assert args.args[2] == Side.SELL and args.args[3] is True


async def test_buy_side_skips_leverage_call() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="buy", option_leverage=5))
    await ex.open_option_by_premium(SignalDir.LONG.value, 500.0)
    ex._rest.set_leverage.assert_not_called()
    assert ex.last_leverage_ok is None   # never attempted -- buy-side


async def test_sell_side_still_sets_leverage_when_configured() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="sell", option_leverage=5))
    await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    ex._rest.set_leverage.assert_called_once()
    assert ex.last_leverage_ok is True


async def test_last_leverage_ok_is_none_when_leverage_not_configured() -> None:
    ex = OptionsExecutor(_fake_rest(), _settings(option_side="sell", option_leverage=0))
    await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    ex._rest.set_leverage.assert_not_called()
    assert ex.last_leverage_ok is None


async def test_last_leverage_ok_is_false_when_the_exchange_call_fails() -> None:
    rest = _fake_rest()
    rest.set_leverage = MagicMock(side_effect=RuntimeError("rejected: options use risk-engine margin"))
    ex = OptionsExecutor(rest, _settings(option_side="sell", option_leverage=5))
    fill, symbol = await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    assert ex.last_leverage_ok is False
    assert fill is not None and symbol is not None   # a leverage failure never blocks the trade


# --------------------------------------------------------------------- #
# open_option_by_balance_fraction: lot count computed from a FRACTION of
# available balance instead of the static settings.option_contracts.
# mark_price=900.0 (from _fake_rest's default), BTC lot_size=0.001 ->
# cost_per_lot = 0.9. balance=100.0, fraction=0.10 -> target=$10 ->
# lots = int(10.0 // 0.9) = 11.
# --------------------------------------------------------------------- #
def _fake_rest_with_balance(fill_price=900.0, balance=100.0):
    rest = _fake_rest(fill_price)
    rest.get_available_balance = MagicMock(return_value=balance)
    return rest


async def test_balance_fraction_computes_lots_from_real_mark_price_not_settings() -> None:
    ex = OptionsExecutor(_fake_rest_with_balance(fill_price=900.0, balance=100.0),
                         _settings(option_side="buy", option_contracts=25))
    fill, symbol, lots = await ex.open_option_by_balance_fraction(
        SignalDir.LONG.value, 500.0, 0.10, None)
    assert lots == 11   # NOT settings.option_contracts (25)
    assert symbol == "C-BTC-64000-180726"
    assert ex.tracked_size == 11
    order_size = ex._rest.place_market_order.call_args.args[1]
    assert order_size == 11


async def test_balance_fraction_zero_lots_places_no_order_and_stays_flat() -> None:
    """Balance too small for even 1 lot -- must skip the trade entirely, not
    force a minimum size."""
    ex = OptionsExecutor(_fake_rest_with_balance(fill_price=900.0, balance=0.05),
                         _settings(option_side="buy"))
    fill, symbol, lots = await ex.open_option_by_balance_fraction(
        SignalDir.LONG.value, 500.0, 0.10, None)
    assert (fill, symbol, lots) == (None, None, 0)
    ex._rest.place_market_order.assert_not_called()
    assert not ex.has_open_position


async def test_balance_fraction_passes_margin_asset_through() -> None:
    ex = OptionsExecutor(_fake_rest_with_balance(), _settings(option_side="buy"))
    await ex.open_option_by_balance_fraction(SignalDir.LONG.value, 500.0, 0.10, "USDT")
    ex._rest.get_available_balance.assert_called_once_with("USDT")


async def test_balance_fraction_guarded_when_already_open() -> None:
    ex = OptionsExecutor(_fake_rest_with_balance(), _settings(option_side="buy"))
    await ex.open_option_by_balance_fraction(SignalDir.LONG.value, 500.0, 0.10, None)
    ex._rest.place_market_order.reset_mock()
    fill, symbol, lots = await ex.open_option_by_balance_fraction(
        SignalDir.LONG.value, 500.0, 0.10, None)
    assert (fill, symbol, lots) == (None, None, 0)
    ex._rest.place_market_order.assert_not_called()


# --------------------------------------------------------------------- #
# select_by_trade_price / open_option_by_trade_price: prefer each nearby
# candidate's recent HISTORICAL TRADE-PRICE candle (matching backtest's own
# data source) over mark_price, falling back to mark_price when stale.
# --------------------------------------------------------------------- #
def _fake_rest_multi_strike(candles_by_symbol: dict[str, list] | None = None,
                            candles_side_effect=None):
    chain = [
        {"symbol": "C-BTC-64000-180726", "strike": 64000, "product_id": 111, "mark_price": 100.0},
        {"symbol": "C-BTC-64200-180726", "strike": 64200, "product_id": 112, "mark_price": 105.0},
    ]
    rest = MagicMock()
    rest.get_option_chain = MagicMock(return_value=chain)
    rest.place_market_order = MagicMock(return_value=OrderResult(
        order_id=1, product_id=111, side=Side.BUY, size=25, average_fill_price=100.0,
    ))
    if candles_side_effect is not None:
        rest.get_candles = MagicMock(side_effect=candles_side_effect)
    else:
        rest.get_candles = MagicMock(side_effect=lambda sym, res, start, end:
                                     (candles_by_symbol or {}).get(sym, []))
    return rest


def _candle(ts, close):
    from deltabot.models import Candle
    return Candle(start_time=ts, open=close, high=close, low=close, close=close, volume=1.0)


async def test_trade_price_overrides_mark_price_ranking() -> None:
    """mark_price alone would pick strike 64000 (|100-102|=2 < |105-102|=3),
    but its recent trade price is actually further from target -- trade
    price must win the ranking."""
    now = int(time.time())
    candles = {
        "C-BTC-64000-180726": [_candle(now - 10, 90.0)],    # trade price 90 -- |90-102|=12
        "C-BTC-64200-180726": [_candle(now - 10, 103.0)],   # trade price 103 -- |103-102|=1, closer
    }
    ex = OptionsExecutor(_fake_rest_multi_strike(candles), _settings(option_side="buy"))
    best = await ex.select_by_trade_price(SignalDir.LONG.value, 102.0)
    assert best["symbol"] == "C-BTC-64200-180726"


async def test_trade_price_falls_back_to_mark_price_when_candle_missing() -> None:
    now = int(time.time())
    candles = {
        "C-BTC-64000-180726": [],   # no recent trade -- falls back to mark_price=100.0
        "C-BTC-64200-180726": [_candle(now - 10, 50.0)],   # far from target
    }
    ex = OptionsExecutor(_fake_rest_multi_strike(candles), _settings(option_side="buy"))
    best = await ex.select_by_trade_price(SignalDir.LONG.value, 102.0)
    assert best["symbol"] == "C-BTC-64000-180726"   # mark_price(100) closer to 102 than trade(50)


async def test_trade_price_falls_back_to_mark_price_when_candle_stale() -> None:
    now = int(time.time())
    candles = {
        # candle is 300s old, beyond the default 120s max_age -- stale, falls back to mark_price
        "C-BTC-64000-180726": [_candle(now - 300, 200.0)],
        "C-BTC-64200-180726": [_candle(now - 10, 999.0)],
    }
    ex = OptionsExecutor(_fake_rest_multi_strike(candles), _settings(option_side="buy"))
    best = await ex.select_by_trade_price(SignalDir.LONG.value, 102.0)
    assert best["symbol"] == "C-BTC-64000-180726"   # falls back to its mark_price(100), closest


async def test_trade_price_falls_back_to_mark_price_on_fetch_error() -> None:
    def side_effect(sym, res, start, end):
        if sym == "C-BTC-64000-180726":
            raise RuntimeError("boom")
        return [_candle(int(time.time()) - 10, 999.0)]
    ex = OptionsExecutor(_fake_rest_multi_strike(candles_side_effect=side_effect), _settings(option_side="buy"))
    best = await ex.select_by_trade_price(SignalDir.LONG.value, 102.0)
    assert best["symbol"] == "C-BTC-64000-180726"   # error -> falls back to mark_price(100), closest


async def test_open_by_trade_price_uses_static_lot_count() -> None:
    now = int(time.time())
    candles = {
        "C-BTC-64000-180726": [_candle(now - 10, 100.0)],
        "C-BTC-64200-180726": [_candle(now - 10, 999.0)],
    }
    ex = OptionsExecutor(_fake_rest_multi_strike(candles), _settings(option_side="buy", option_contracts=25))
    fill, symbol = await ex.open_option_by_trade_price(SignalDir.LONG.value, 102.0)
    assert symbol == "C-BTC-64000-180726"
    assert ex.tracked_size == 25   # static, unaffected by trade-price mode
    order_size = ex._rest.place_market_order.call_args.args[1]
    assert order_size == 25


async def test_open_by_trade_price_guarded_when_already_open() -> None:
    now = int(time.time())
    candles = {"C-BTC-64000-180726": [_candle(now - 10, 100.0)],
               "C-BTC-64200-180726": [_candle(now - 10, 999.0)]}
    ex = OptionsExecutor(_fake_rest_multi_strike(candles), _settings(option_side="buy"))
    await ex.open_option_by_trade_price(SignalDir.LONG.value, 102.0)
    ex._rest.place_market_order.reset_mock()
    fill, symbol = await ex.open_option_by_trade_price(SignalDir.LONG.value, 102.0)
    assert (fill, symbol) == (None, None)
    ex._rest.place_market_order.assert_not_called()


# --------------------------------------------------------------------- #
# open_option_by_trade_price_and_balance_fraction: strike selection and
# lot sizing are independent -- combines trade-price selection with
# balance-fraction sizing. Sizing uses the SELECTED candidate's mark_price
# (100.0 for 64000), not the trade price used to pick it.
# lot_size(BTC)=0.001 -> cost_per_lot=0.1. balance=50.0, fraction=0.10 ->
# target=$5 -> lots = int(5.0 // 0.1) = 49 (binary float: 0.1 isn't exact,
# so 5.0 // 0.1 lands just under 50 and floors down).
# --------------------------------------------------------------------- #
async def test_trade_price_and_balance_fraction_combine() -> None:
    now = int(time.time())
    candles = {
        "C-BTC-64000-180726": [_candle(now - 10, 100.0)],   # trade price close to target 102
        "C-BTC-64200-180726": [_candle(now - 10, 999.0)],   # far
    }
    rest = _fake_rest_multi_strike(candles)
    rest.get_available_balance = MagicMock(return_value=50.0)
    ex = OptionsExecutor(rest, _settings(option_side="buy"))
    fill, symbol, lots = await ex.open_option_by_trade_price_and_balance_fraction(
        SignalDir.LONG.value, 102.0, 0.10, None)
    assert symbol == "C-BTC-64000-180726"   # picked by trade price
    assert lots == 49                        # sized by balance fraction, NOT settings.option_contracts
    assert ex.tracked_size == 49


async def test_trade_price_and_balance_fraction_zero_lots_skips_entry() -> None:
    now = int(time.time())
    candles = {"C-BTC-64000-180726": [_candle(now - 10, 100.0)],
               "C-BTC-64200-180726": [_candle(now - 10, 999.0)]}
    rest = _fake_rest_multi_strike(candles)
    rest.get_available_balance = MagicMock(return_value=0.01)   # too small for even 1 lot
    ex = OptionsExecutor(rest, _settings(option_side="buy"))
    fill, symbol, lots = await ex.open_option_by_trade_price_and_balance_fraction(
        SignalDir.LONG.value, 102.0, 0.10, None)
    assert (fill, symbol, lots) == (None, None, 0)
    ex._rest.place_market_order.assert_not_called()


async def test_trade_price_and_balance_fraction_guarded_when_already_open() -> None:
    now = int(time.time())
    candles = {"C-BTC-64000-180726": [_candle(now - 10, 100.0)],
               "C-BTC-64200-180726": [_candle(now - 10, 999.0)]}
    rest = _fake_rest_multi_strike(candles)
    rest.get_available_balance = MagicMock(return_value=50.0)
    ex = OptionsExecutor(rest, _settings(option_side="buy"))
    await ex.open_option_by_trade_price_and_balance_fraction(SignalDir.LONG.value, 102.0, 0.10, None)
    ex._rest.place_market_order.reset_mock()
    fill, symbol, lots = await ex.open_option_by_trade_price_and_balance_fraction(
        SignalDir.LONG.value, 102.0, 0.10, None)
    assert (fill, symbol, lots) == (None, None, 0)
    ex._rest.place_market_order.assert_not_called()


# ---------------------------------------------------------------------- #
# A live position must never be left untracked (no SL/TP behind it).
# ---------------------------------------------------------------------- #
async def test_lost_order_reply_adopts_the_position_that_did_fill(monkeypatch) -> None:
    monkeypatch.setattr("deltabot.core.options_executor.asyncio.sleep", AsyncMock())
    rest = _fake_rest()
    rest.place_market_order = MagicMock(side_effect=TimeoutError("read timeout"))
    rest.get_option_positions = MagicMock(return_value=[
        {"product_id": 222, "size": -25, "symbol": "P-BTC-64000-180726", "entry_price": 905.0}])
    ex = OptionsExecutor(rest, _settings())
    fill, symbol = await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    assert (fill, symbol) == (905.0, "P-BTC-64000-180726")
    assert ex.has_open_position and ex.tracked_product_id == 222


async def test_lost_order_reply_with_no_position_still_raises(monkeypatch) -> None:
    monkeypatch.setattr("deltabot.core.options_executor.asyncio.sleep", AsyncMock())
    rest = _fake_rest()
    rest.place_market_order = MagicMock(side_effect=TimeoutError("read timeout"))
    rest.get_option_positions = MagicMock(return_value=[])
    ex = OptionsExecutor(rest, _settings())
    with pytest.raises(TimeoutError):
        await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    assert not ex.has_open_position


async def test_fill_without_average_price_uses_position_entry() -> None:
    rest = _fake_rest()
    rest.place_market_order = MagicMock(return_value=OrderResult(
        order_id=1, product_id=222, side=Side.SELL, size=25, average_fill_price=None))
    rest.get_option_positions = MagicMock(return_value=[
        {"product_id": 222, "size": -25, "symbol": "P-BTC-64000-180726", "entry_price": 897.5}])
    ex = OptionsExecutor(rest, _settings())
    fill, _ = await ex.open_option_by_premium(SignalDir.LONG.value, 900.0)
    assert fill == 897.5 and ex.has_open_position


async def test_current_price_uses_trade_candle_when_enabled_else_mark() -> None:
    from types import SimpleNamespace
    now = int(time.time())
    rest = MagicMock()
    rest.get_candles = MagicMock(return_value=[SimpleNamespace(start_time=now - 30, close=1161.0)])
    rest.get_mark_price = MagicMock(return_value=1502.0)
    on = OptionsExecutor(rest, Settings(_env_file=None, option_use_trade_price=True))
    off = OptionsExecutor(rest, Settings(_env_file=None))
    assert await on.current_price("P-BTC-46800-071226") == 1161.0
    assert await off.current_price("P-BTC-46800-071226") == 1502.0
    rest.get_candles = MagicMock(return_value=[SimpleNamespace(start_time=now - 900, close=1161.0)])
    assert await on.current_price("P-BTC-46800-071226") == 1502.0   # stale trade -> mark

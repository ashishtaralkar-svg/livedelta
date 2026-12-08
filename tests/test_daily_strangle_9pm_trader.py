"""DailyStrangle9pmEngine: the live time-based SELL CE+PE strangle engine.
Both legs always open/close TOGETHER as one combined position (unlike
supertrend_trader.py's genuinely independent legs) -- see the module
docstring in src/deltabot/core/daily_strangle_9pm_trader.py."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock

import pytest

from deltabot.config import Settings
from deltabot.core.daily_strangle_9pm_trader import DailyStrangle9pmEngine
from deltabot.enums import NotifyEvent, SignalDir
from deltabot.models import Candle


class FakeExecutor:
    def __init__(self) -> None:
        self.has_open_position = False
        self.tracked_symbol: str | None = None
        self.tracked_product_id: int | None = None
        self.underlying = "BTC"
        self.is_buy_side = False
        self.open_calls: list[tuple[int, float, float]] = []
        self.close_calls = 0
        self._open_result: tuple[float | None, str | None] = (100.0, "C-BTC-64000-070826")
        self._close_result: float | None = 60.0   # decayed, for profit tests

    async def open_option_by_otm_pct(self, signal_dir: int, btc_price: float, otm_pct: float):
        self.open_calls.append((signal_dir, btc_price, otm_pct))
        fill, symbol = self._open_result
        if fill is not None:
            self.has_open_position = True
            self.tracked_symbol = symbol
            self.tracked_product_id = 123
        return fill, symbol

    async def close_option(self):
        self.close_calls += 1
        self.has_open_position = False
        self.tracked_symbol = None
        return self._close_result

    def clear(self) -> None:
        self.has_open_position = False
        self.tracked_symbol = None
        self.tracked_product_id = None

    def adopt(self, product_id, size, option_type, symbol=None) -> None:
        self.has_open_position = True
        self.tracked_product_id = product_id
        self.tracked_symbol = symbol


class FakeRest:
    def __init__(self, positions=None, marks=None, candles=None, balance=1000.0) -> None:
        self._positions = positions or []
        self._marks = marks or {}
        self._candles = candles if candles is not None else [Candle(0, 60000, 60100, 59900, 60000, 1.0)]
        self._candles_by_symbol: dict[str, list] = {}
        self._balance = balance

    def get_option_positions(self, underlying):
        return self._positions

    def get_mark_price(self, symbol):
        return self._marks.get(symbol)

    def get_candles(self, symbol, resolution, start, end):
        return self._candles_by_symbol.get(symbol, self._candles)

    def get_available_balance(self, asset_symbol=None):
        return self._balance


def _make_engine(**kw) -> DailyStrangle9pmEngine:
    base = dict(strategy="strangle9pm", option_contracts=10, state_file="",
                strangle9pm_otm_pct=2.0, strangle9pm_target_pct=70.0, strangle9pm_sl_pct=50.0)
    base.update(kw)
    settings = Settings(_env_file=None, **base)
    rest = FakeRest()
    engine = DailyStrangle9pmEngine(settings, rest=rest, notifier=AsyncMock())
    engine.executor_ce = FakeExecutor()
    engine.executor_pe = FakeExecutor()
    return engine


def _entry_calls(notifier, event):
    return [c for c in notifier.notify.await_args_list if c.args and c.args[0] == event]


# ---------------------------------------------------------------------- #
# Entry: sells both CE and PE at the same spot/otm_pct, records combined entry
# ---------------------------------------------------------------------- #
async def test_maybe_enter_opens_both_legs_with_correct_signal_dirs() -> None:
    engine = _make_engine()
    engine.executor_pe._open_result = (80.0, "P-BTC-59200-070826")
    await engine._maybe_enter()
    assert engine.executor_ce.open_calls == [(SignalDir.SHORT.value, 60000.0, 2.0)]
    assert engine.executor_pe.open_calls == [(SignalDir.LONG.value, 60000.0, 2.0)]
    assert engine.entry_premium_ce == 100.0
    assert engine.entry_premium_pe == 80.0
    assert engine.combined_entry_premium == 180.0


async def test_maybe_enter_sends_both_entry_notifications() -> None:
    engine = _make_engine()
    await engine._maybe_enter()
    shorts = _entry_calls(engine.notifier, NotifyEvent.ENTRY_SHORT)
    longs = _entry_calls(engine.notifier, NotifyEvent.ENTRY_LONG)
    assert len(shorts) == 1 and shorts[0].kwargs["direction"] == "CALL"
    assert len(longs) == 1 and longs[0].kwargs["direction"] == "PUT"


async def test_maybe_enter_skipped_when_strangle_already_open() -> None:
    engine = _make_engine()
    engine.executor_ce.has_open_position = True
    await engine._maybe_enter()
    assert engine.executor_ce.open_calls == []
    assert engine.executor_pe.open_calls == []


async def test_maybe_enter_skipped_when_no_spot_price() -> None:
    engine = _make_engine()
    engine.rest._candles = []
    await engine._maybe_enter()
    assert engine.executor_ce.open_calls == []


async def test_ce_fill_failure_aborts_entry_without_opening_pe() -> None:
    engine = _make_engine()
    engine.executor_ce._open_result = (None, None)
    await engine._maybe_enter()
    assert engine.executor_pe.open_calls == []
    assert engine.entry_premium_ce is None
    assert engine.entry_premium_pe is None


async def test_pe_fill_failure_unwinds_the_now_unhedged_ce_leg() -> None:
    engine = _make_engine()
    engine.executor_pe._open_result = (None, None)
    await engine._maybe_enter()
    assert engine.executor_ce.close_calls == 1
    assert engine.entry_premium_ce is None
    assert engine.entry_premium_pe is None
    exits = _entry_calls(engine.notifier, NotifyEvent.EXIT)
    assert any(c.kwargs.get("reason") == "PE_FAILED" for c in exits)


# ---------------------------------------------------------------------- #
# Dynamic lot sizing ("$1 per lot", opt-in)
# ---------------------------------------------------------------------- #
async def test_dynamic_sizing_off_by_default_keeps_static_lots() -> None:
    engine = _make_engine(option_contracts=10)
    engine.rest._balance = 500.0
    await engine._maybe_recompute_lots()
    assert engine.settings.option_contracts == 10   # untouched -- feature disabled


async def test_dynamic_sizing_computes_lots_from_balance() -> None:
    engine = _make_engine(option_contracts=10, strangle9pm_compound_capital=True,
                          strangle9pm_capital_per_lot=1.0, strangle9pm_max_lots=1000)
    engine.rest._balance = 237.0
    await engine._maybe_recompute_lots()
    assert engine.settings.option_contracts == 237


async def test_dynamic_sizing_caps_at_max_lots() -> None:
    engine = _make_engine(option_contracts=10, strangle9pm_compound_capital=True,
                          strangle9pm_capital_per_lot=1.0, strangle9pm_max_lots=20)
    engine.rest._balance = 5000.0
    await engine._maybe_recompute_lots()
    assert engine.settings.option_contracts == 20


async def test_dynamic_sizing_floors_at_1_lot_never_0() -> None:
    engine = _make_engine(option_contracts=10, strangle9pm_compound_capital=True,
                          strangle9pm_capital_per_lot=1.0, strangle9pm_max_lots=1000)
    engine.rest._balance = 0.40   # less than $1 -- would floor to 0 lots
    await engine._maybe_recompute_lots()
    assert engine.settings.option_contracts == 1


async def test_dynamic_sizing_balance_fetch_failure_keeps_current_lots() -> None:
    engine = _make_engine(option_contracts=15, strangle9pm_compound_capital=True,
                          strangle9pm_capital_per_lot=1.0)
    def _boom(asset=None):
        raise RuntimeError("balance API down")
    engine.rest.get_available_balance = _boom
    await engine._maybe_recompute_lots()
    assert engine.settings.option_contracts == 15   # unchanged, not crashed


async def test_maybe_enter_uses_dynamic_lots_for_both_legs() -> None:
    engine = _make_engine(option_contracts=10, strangle9pm_compound_capital=True,
                          strangle9pm_capital_per_lot=1.0, strangle9pm_max_lots=1000)
    engine.rest._balance = 88.0
    await engine._maybe_enter()
    assert engine.settings.option_contracts == 88
    # Both legs opened -- position_state saves would use the SAME lot count
    # (CE and PE never get mismatched sizes from a mid-entry balance shift).
    assert engine.executor_ce.open_calls == [(SignalDir.SHORT.value, 60000.0, 2.0)]
    assert engine.executor_pe.open_calls == [(SignalDir.LONG.value, 60000.0, 2.0)]


# ---------------------------------------------------------------------- #
# Combined premium TARGET / SL
# ---------------------------------------------------------------------- #
async def _open_strangle(engine, ce_entry=100.0, pe_entry=100.0):
    engine.executor_ce.has_open_position = True
    engine.executor_ce.tracked_symbol = "C-BTC-64000-070826"
    engine.executor_pe.has_open_position = True
    engine.executor_pe.tracked_symbol = "P-BTC-59200-070826"
    engine.entry_premium_ce = ce_entry
    engine.entry_premium_pe = pe_entry


async def test_check_target_sl_closes_both_legs_on_combined_target_hit() -> None:
    engine = _make_engine(strangle9pm_target_pct=70.0)
    await _open_strangle(engine, ce_entry=100.0, pe_entry=100.0)   # combined entry 200
    engine.rest._marks = {"C-BTC-64000-070826": 30.0, "P-BTC-59200-070826": 29.0}   # combined 59 <= 60 (30% of 200)
    await engine._check_target_sl()
    assert engine.executor_ce.close_calls == 1
    assert engine.executor_pe.close_calls == 1
    exits = _entry_calls(engine.notifier, NotifyEvent.EXIT)
    assert all(c.kwargs.get("reason") == "TARGET" for c in exits)


async def test_check_target_sl_closes_both_legs_on_combined_sl_hit() -> None:
    engine = _make_engine(strangle9pm_sl_pct=50.0)
    await _open_strangle(engine, ce_entry=100.0, pe_entry=100.0)   # combined entry 200, SL at 300
    engine.rest._marks = {"C-BTC-64000-070826": 160.0, "P-BTC-59200-070826": 145.0}   # combined 305 >= 300
    await engine._check_target_sl()
    assert engine.executor_ce.close_calls == 1
    assert engine.executor_pe.close_calls == 1
    exits = _entry_calls(engine.notifier, NotifyEvent.EXIT)
    assert all(c.kwargs.get("reason") == "SL" for c in exits)


async def test_trailing_sl_follows_lowest_combined_premium() -> None:
    engine = _make_engine(strangle9pm_sl_pct=100.0, strangle9pm_target_pct=90.0, strangle9pm_sl_trail=True)
    await _open_strangle(engine, ce_entry=100.0, pe_entry=100.0)   # entry 200 -> initial SL 400
    engine.rest._marks = {"C-BTC-64000-070826": 50.0, "P-BTC-59200-070826": 50.0}   # combined 100
    await engine._check_target_sl()
    assert engine.executor_ce.close_calls == 0
    assert engine.min_combined == 100.0
    engine.rest._marks = {"C-BTC-64000-070826": 110.0, "P-BTC-59200-070826": 95.0}   # 205 >= 2x100
    await engine._check_target_sl()
    assert engine.executor_ce.close_calls == 1
    exits = _entry_calls(engine.notifier, NotifyEvent.EXIT)
    assert all(c.kwargs.get("reason") == "SL" for c in exits)


async def test_check_target_sl_no_op_when_neither_threshold_crossed() -> None:
    engine = _make_engine()
    await _open_strangle(engine, ce_entry=100.0, pe_entry=100.0)
    engine.rest._marks = {"C-BTC-64000-070826": 95.0, "P-BTC-59200-070826": 95.0}   # combined 190, between levels
    await engine._check_target_sl()
    assert engine.executor_ce.close_calls == 0
    assert engine.executor_pe.close_calls == 0


async def test_check_target_sl_no_op_when_flat() -> None:
    engine = _make_engine()
    await engine._check_target_sl()
    assert engine.executor_ce.close_calls == 0


async def test_check_target_sl_no_op_on_missing_mark_price() -> None:
    engine = _make_engine()
    await _open_strangle(engine)
    engine.rest._marks = {}   # both marks missing
    await engine._check_target_sl()
    assert engine.executor_ce.close_calls == 0


# ---------------------------------------------------------------------- #
# _closed_candle_premium: matches the backtest's own methodology --
# CLOSED 1-minute trade candle close, not live mark price (added on
# request 2026-09-29)
# ---------------------------------------------------------------------- #
async def test_closed_candle_premium_uses_recent_closed_candle_close() -> None:
    engine = _make_engine()
    now = int(time.time())
    engine.rest._candles_by_symbol["C-BTC-64000-070826"] = [
        Candle(now - 30, 40.0, 41.0, 39.0, 42.0, 1.0)
    ]
    engine.rest._marks = {"C-BTC-64000-070826": 999.0}   # would be very wrong if used
    result = await engine._closed_candle_premium("C-BTC-64000-070826")
    assert result == 42.0


async def test_closed_candle_premium_falls_back_to_mark_when_no_candles() -> None:
    engine = _make_engine()
    engine.rest._candles_by_symbol["C-BTC-64000-070826"] = []
    engine.rest._marks = {"C-BTC-64000-070826": 55.0}
    result = await engine._closed_candle_premium("C-BTC-64000-070826")
    assert result == 55.0


async def test_closed_candle_premium_falls_back_to_mark_when_candle_is_stale() -> None:
    engine = _make_engine()
    now = int(time.time())
    engine.rest._candles_by_symbol["C-BTC-64000-070826"] = [
        Candle(now - 500, 40.0, 41.0, 39.0, 42.0, 1.0)   # older than max_age_sec (120)
    ]
    engine.rest._marks = {"C-BTC-64000-070826": 55.0}
    result = await engine._closed_candle_premium("C-BTC-64000-070826")
    assert result == 55.0


async def test_check_target_sl_uses_closed_candle_close_for_both_legs() -> None:
    engine = _make_engine(strangle9pm_target_pct=70.0)
    await _open_strangle(engine, ce_entry=100.0, pe_entry=100.0)   # combined entry 200, target <= 60
    now = int(time.time())
    engine.rest._candles_by_symbol["C-BTC-64000-070826"] = [Candle(now - 10, 29, 31, 28, 29.0, 1.0)]
    engine.rest._candles_by_symbol["P-BTC-59200-070826"] = [Candle(now - 10, 29, 31, 28, 30.0, 1.0)]
    engine.rest._marks = {"C-BTC-64000-070826": 999.0, "P-BTC-59200-070826": 999.0}   # would fire SL if used
    await engine._check_target_sl()
    assert engine.executor_ce.close_calls == 1   # TARGET fired from candle close (29+30=59 <= 60), not mark


# ---------------------------------------------------------------------- #
# _close_strangle P&L sign (SELL side: profit = entry - exit)
# ---------------------------------------------------------------------- #
async def test_close_strangle_computes_sell_side_pnl_correctly() -> None:
    engine = _make_engine(option_contracts=10)
    await _open_strangle(engine, ce_entry=100.0, pe_entry=90.0)
    engine.executor_ce._close_result = 60.0   # decayed -- profit
    engine.executor_pe._close_result = 50.0
    await engine._close_strangle("TARGET")
    exits = _entry_calls(engine.notifier, NotifyEvent.EXIT)
    ce_exit = next(c for c in exits if c.kwargs["side"] == "sell CE")
    pe_exit = next(c for c in exits if c.kwargs["side"] == "sell PE")
    assert ce_exit.kwargs["pnl"] == pytest.approx((100.0 - 60.0) * 10 * 0.001)
    assert pe_exit.kwargs["pnl"] == pytest.approx((90.0 - 50.0) * 10 * 0.001)
    assert engine.entry_premium_ce is None and engine.entry_premium_pe is None


async def test_close_strangle_is_reentrant_safe_while_already_closing() -> None:
    engine = _make_engine()
    await _open_strangle(engine)
    engine.closing = True
    await engine._close_strangle("TARGET")
    assert engine.executor_ce.close_calls == 0   # guarded, no double-close


# ---------------------------------------------------------------------- #
# Reconcile
# ---------------------------------------------------------------------- #
async def test_reconcile_adopts_both_legs_by_symbol_prefix() -> None:
    engine = _make_engine()
    engine.rest._positions = [
        {"size": -10, "symbol": "C-BTC-64000-070826", "product_id": 1},
        {"size": -10, "symbol": "P-BTC-59200-070826", "product_id": 2},
    ]
    await engine._sync_options_to_exchange()
    assert engine.executor_ce.has_open_position and engine.executor_ce.tracked_symbol == "C-BTC-64000-070826"
    assert engine.executor_pe.has_open_position and engine.executor_pe.tracked_symbol == "P-BTC-59200-070826"


async def test_reconcile_leaves_both_flat_when_exchange_empty_and_no_state() -> None:
    engine = _make_engine()
    engine.rest._positions = []
    await engine._sync_options_to_exchange()
    assert not engine.executor_ce.has_open_position
    assert not engine.executor_pe.has_open_position
    assert engine.entry_premium_ce is None and engine.entry_premium_pe is None


async def test_has_open_strangle_true_if_either_leg_open() -> None:
    engine = _make_engine()
    assert not engine.has_open_strangle
    engine.executor_ce.has_open_position = True
    assert engine.has_open_strangle


def _fake_now(monkeypatch, dt):
    import datetime as _dtmod

    import deltabot.core.daily_strangle_9pm_trader as mod

    class _FakeDatetime(_dtmod.datetime):
        @classmethod
        def now(cls, tz=None):
            return dt
    monkeypatch.setattr(mod, "datetime", _FakeDatetime)


async def test_no_entry_on_skip_weekdays(monkeypatch) -> None:
    """DELTA_SKIP_WEEKDAYS=Sat,Sun: no strangle on Saturday/Sunday nights (backtest parity)."""
    from zoneinfo import ZoneInfo
    ist = ZoneInfo("Asia/Kolkata")
    import datetime as _dtmod
    engine = _make_engine(skip_weekdays="Sat,Sun")
    _fake_now(monkeypatch, _dtmod.datetime(2026, 10, 24, 21, 0, tzinfo=ist))   # Saturday
    await engine._maybe_enter()
    assert engine.executor_ce.open_calls == [] and engine.executor_pe.open_calls == []
    _fake_now(monkeypatch, _dtmod.datetime(2026, 10, 23, 21, 0, tzinfo=ist))   # Friday
    await engine._maybe_enter()
    assert len(engine.executor_ce.open_calls) == 1 and len(engine.executor_pe.open_calls) == 1

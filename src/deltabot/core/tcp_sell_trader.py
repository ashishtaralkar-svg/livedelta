"""TCP (Three Candle Pattern) live engine -- option SELL, exactly the vehicle that was backtested.

``core/tcp_trader.py`` (strategy name ``tcp``) BUYS options (~400 premium, +50% target). The backtest that
produced +$816 / 90 days at 50 lots (scripts/backtest_dcv2.py --variant tcp --dc-period 15 --target-premium 1400
--tp-decay-pct 70) SELLS the option: a bearish TCP pattern sells a CALL, a bullish one sells a PUT, SL = the
pattern's far end (underlying price), take-profit = the sold premium decaying 70%, daily 17:25 square-off and
17:30 rollover. That is precisely what DCv2Engine already does for DCv2Strategy, and TCPStrategy exposes the same
interface, so this engine is DCv2Engine with TCPStrategy swapped in (strategy name ``tcpsell``).

Only three methods DCv2Engine needs are missing from TCPStrategy; ``TCPLiveStrategy`` adds them:
  * position_snapshot / restore_position -- re-impose the open trade after a re-seed/restart.
  * mark_intracandle_exit -- DCv2's "the SL bar must not start a new setup" rule. TCP's backtest runs pattern
    progression on the SL bar too (TCPStrategy.update does), so this is deliberately a no-op to stay identical.

Env (see .env.tcpsell.example): DELTA_STRATEGY=tcpsell, DELTA_OPTION_SIDE=sell, DELTA_TARGET_PREMIUM=1400,
DELTA_TAKE_PROFIT_PCT=70, DELTA_DCV2_DC_PERIOD=15.
"""

from __future__ import annotations

from ..config import Settings
from ..exchange.rest_client import RestClient
from ..logging_setup import get_logger
from ..strategy.tcp import TCPStrategy
from .dcv2_trader import DCv2Engine

log = get_logger(__name__)

__all__ = ["TCPLiveStrategy", "TCPSellEngine"]


class TCPLiveStrategy(TCPStrategy):
    """TCPStrategy + the snapshot/restore hooks the shared DCv2 live engine calls."""

    def mark_intracandle_exit(self) -> None:
        """No-op by design (see module docstring)."""

    def position_snapshot(self) -> dict:
        return {"in_long": self._in_long, "in_short": self._in_short, "sl_level": self._sl_level,
                "target_level": self._target_level, "exit_mode": "cross", "trail_armed": False}

    def restore_position(self, snap: dict) -> None:
        self.force_flat()
        self._in_long = bool(snap.get("in_long"))
        self._in_short = bool(snap.get("in_short")) and not self._in_long
        self._sl_level = snap.get("sl_level")
        self._target_level = snap.get("target_level")


class TCPSellEngine(DCv2Engine):
    """DCv2Engine (option SELL, 70% decay TP, 17:25 square-off / 17:30 rollover) driven by TCPStrategy."""

    def __init__(self, settings: Settings, rest: RestClient, notifier) -> None:
        super().__init__(settings, rest, notifier)
        self.strategy = TCPLiveStrategy(
            dc_period=settings.dcv2_dc_period,
            use_heikin_ashi=True,
            skip_weekdays=settings.skip_weekday_ints,
            day_tz=settings.day_tz,
        )
        log.info("TCPSellEngine: DCv2 sell engine with TCPStrategy",
                 extra={"extra": {"dc_period": settings.dcv2_dc_period,
                                  "premium": settings.target_premium, "tp_pct": settings.take_profit_pct}})

"""DCv2 live trading engine (option SELL, daily square-off + rollover).

Runs DCv2Strategy on 5-minute BTC candles (synthetic Heikin Ashi computed
internally) and sells options as the execution vehicle -- BUY signal -> SELL a
PUT near ``target_premium`` (1400 in the live config), SELL signal -> SELL a CALL. This is the
"5m + 70% TP + fri-flat + 25 lots" config validated in scripts/backtest_dcv2.py
(6mo: +$1,056 net at 25 lots).

EXECUTION TIMING (per request):
  * ENTRY (signal triggered): ASAP intracandle -- the instant REAL price breaks
    the signal-range trigger, sell the option (does not wait for the 5m close).
  * TARGET (70% premium-decay TP): ASAP -- a short poll of the option mark buys
    it back the moment premium <= 30% of entry, then the strategy is flattened
    so it hunts a FRESH signal (no rollover of a booked trade).
  * SL (fixed signal-range level): ASAP intracandle -- buy back the instant
    REAL price touches the range low (long) / high (short).
  * TRAILING SL (TRAIL) and the EMA-reversal exit: CLOSED-BAR only -- evaluated
    when the 5m candle closes beyond/against both EMAs (never intracandle).
  Intracandle entry+SL are gated by ``dcv2_intracandle_enabled`` (default on);
  turn it off to run strictly closed-bar and exactly match the backtest.

DAILY LIFECYCLE:
  * 17:25 IST square-off closes the OPTION leg (the directional trade keeps
    running inside the strategy). On the last session before a skip-weekday
    (Friday, when ``dcv2_weekend_flat``), it also FLATTENS the trade so nothing
    is carried over the weekend.
  * 17:30 IST: if the directional trade is still open, SELL a fresh
    ~target_premium option (ROLLOVER), preserving the strategy's SL/trail.

Runs as its own Docker container on a SEPARATE sub-account; position ownership
is tracked via its own ``DELTA_STATE_FILE``. Never touches the other bots.
"""

from __future__ import annotations

import asyncio
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from ..config import Settings
from ..enums import NotifyEvent, OptionType, PositionState, SignalDir
from ..exchange.rest_client import RestClient
from ..exchange.ws_manager import WebSocketManager
from ..logging_setup import get_logger
from ..models import Candle
from ..strategy.dcv2 import DCv2Strategy
from . import position_state
from .trading_window import in_weekend_blackout
from .candle_aggregator import CandleAggregator
from .options_executor import _LOT_DEFAULT, _LOT_SIZE, OptionsExecutor, OptionsMarginError, PaperExecutor

_IST = ZoneInfo("Asia/Kolkata")
_BAR_SECONDS = 300  # 5 minutes — DCv2's validated timeframe

log = get_logger(__name__)


def _atm_state_path(state_file: str) -> str:
    """state/dcv2_pos.json -> state/dcv2_pos_atm.json (own file, so clearing the sold
    leg's state can never wipe the record of a still-open ATM leg)."""
    if not state_file:
        return ""
    p = Path(state_file)
    return str(p.with_name(f"{p.stem}_atm{p.suffix or '.json'}"))


class DCv2Engine:
    """Live engine wired to DCv2Strategy (option SELL + daily square-off/rollover)."""

    def __init__(self, settings: Settings, rest: RestClient, notifier) -> None:
        self.settings = settings
        self.rest = rest
        self.notifier = notifier

        self.strategy = DCv2Strategy(
            dc_period=settings.dcv2_dc_period,
            ema_trend_length=settings.dcv2_ema_trend_length,
            ema_long_length=settings.dcv2_ema_long_length,
            ema_filter_fast=settings.dcv2_ema_filter_fast,
            ema_filter_slow=settings.dcv2_ema_filter_slow,
            skip_weekdays=settings.skip_weekday_ints,
            day_tz=settings.day_tz,
            day_start_hour=settings.day_start_hour,
            day_start_minute=settings.day_start_minute,
            square_off_hour=settings.square_off_hour,
            square_off_minute=settings.square_off_minute,
            no_settlement_gap=settings.dcv2_continuous_roll,
            require_ema_direction_at_trigger=settings.dcv2_require_ema_direction_at_trigger,
            clear_pending_on_trend_flip=settings.dcv2_clear_pending_on_trend_flip,
            no_entry_eve_before_skip=settings.dcv2_no_entry_friday_evening,
        )
        self.executor = (PaperExecutor(rest, settings) if settings.paper_mode
                         else OptionsExecutor(rest, settings))
        self.aggregator = CandleAggregator(
            on_closed=self._on_closed_candle, on_forming=self._on_forming_candle
        )
        self.ws: WebSocketManager | None = None
        self._last_closed_start: int | None = None
        self._last_btc_close: float | None = None   # for the continuous-roll notify message
        self._tasks: set[asyncio.Task] = set()
        self._sq_off_task: asyncio.Task | None = None
        self._tp_poll_task: asyncio.Task | None = None
        self._sq_off_date: date | None = None

        # Open-option tracking (set on entry/rollover, cleared on close).
        self._entry_premium: float | None = None
        self._tp_price: float | None = None
        self._current_dir: int | None = None
        self._tp_mult = 1.0 - settings.take_profit_pct / 100.0   # 70% -> 0.30
        # Underlying per option lot for P&L messages (BTC 0.001, ETH 0.01).
        _asset = settings.symbol.replace("USDT", "").replace("USD", "")
        self._lot = _LOT_SIZE.get(_asset, _LOT_DEFAULT)
        # Guards so poll / forming / closed-candle paths can't double open/close.
        self._entry_in_progress = False
        self._closing = False
        # Self-heal.
        self._verify_misses = 0
        self._last_verify = 0.0
        # Strategy trade state saved with the option (state file) -> restored after a restart.
        self._saved_trade: dict | None = None
        # Rollover pending across a restart in the 17:25-17:30 gap: (date, trade snapshot).
        self._saved_roll: dict | None = None
        # Strategy exit fired but the buy-back order failed -> retried every tick.
        self._exit_pending: str | None = None
        # Option positions on this sub-account that the bot did NOT open -> no new entries.
        self._foreign_symbols: list[str] = []
        # Periodic re-check of foreign positions (so the block lifts as soon as they are
        # gone, and new ones are caught without waiting for a reconnect).
        self._last_foreign_check = 0.0
        self._foreign_candidate: list[str] | None = None   # seen once; flagged on 2nd sighting
        self._state_write_alerted = False
        # ATM BUY leg, opened/closed in sync with the sold leg (dcv2_atm_buy_lots > 0).
        # The executor always exists so a leftover ATM long from an earlier run is still
        # recognised as ours (never "untracked") and closed, even with the feature off.
        self._atm_enabled = settings.dcv2_atm_buy_lots > 0 and not settings.paper_mode
        self.atm_executor = OptionsExecutor(
            rest, settings.model_copy(update={"option_contracts": max(settings.dcv2_atm_buy_lots, 1)}),
            side="buy")
        self._atm_entry: float | None = None
        self._atm_close_pending: str | None = None   # failed ATM close -> retried every tick
        self._atm_close_alerted = False
        self._atm_busy = False                       # ATM order in flight
        self._atm_state_file = _atm_state_path(settings.state_file)
        self._last_px: float | None = None           # latest BTC tick (forming/closed candle)

    # ------------------------------------------------------------------ #
    async def start(self) -> None:
        mode = "TESTNET" if self.settings.testnet else "LIVE"
        await self.notifier.notify(NotifyEvent.RESTART, mode=mode)
        if self.settings.state_file and not self.settings.paper_mode:
            err = position_state.check_writable(self.settings.state_file)
            if err:
                self._state_write_alerted = True
                log.error("DCv2: state file NOT writable — trades will not survive a "
                          "reconnect/restart", extra={"extra": {"path": self.settings.state_file,
                                                               "error": err}})
                await self.notifier.notify(
                    NotifyEvent.API_ERROR,
                    detail=f"DCv2: state file {self.settings.state_file} is NOT writable ({err}). "
                           "Fix on the host: sudo chown -R 10001:10001 state && restart")
        await self._warmup()
        await self._sync_options_to_exchange()
        self._align_after_restart()

        self.ws = WebSocketManager(
            ws_url=self.settings.ws_url,
            symbol=self.settings.symbol,
            resolution="5m",
            api_key=self.settings.api_key.get_secret_value() or None,
            api_secret=self.settings.api_secret.get_secret_value() or None,
            on_candle=self.aggregator.ingest,
            on_reconnect=self._on_reconnect,
            heartbeat_timeout_s=self.settings.heartbeat_timeout_s,
        )
        self._sq_off_task = asyncio.create_task(self._square_off_scheduler())
        if self.settings.dcv2_tp_poll_seconds > 0:
            self._tp_poll_task = asyncio.create_task(self._tp_poll_loop())
        log.info("DCv2Engine: starting live")
        await self.ws.run()

    async def stop(self) -> None:
        if self.ws:
            self.ws.stop()
        for t in (self._sq_off_task, self._tp_poll_task):
            if t is not None:
                t.cancel()
        if self.settings.close_on_shutdown and self.executor.has_open_position:
            try:
                await self.executor.close_option()
                if self.settings.state_file:
                    position_state.clear(self.settings.state_file)
                await self.notifier.notify(NotifyEvent.EXIT, reason="shutdown",
                                           size=self.settings.option_contracts)
                log.info("DCv2: closed option on shutdown")
            except Exception as exc:  # noqa: BLE001
                log.error("DCv2: failed to close on shutdown", extra={"extra": {"error": str(exc)}})
        if self.settings.close_on_shutdown and self.atm_executor.has_open_position:
            await self._close_atm("shutdown")

    async def daily_summary(self) -> None:
        pass

    # ------------------------------------------------------------------ #
    async def _warmup(self, reset: bool = False) -> None:
        if reset:
            self.strategy.reset()
        now = int(time.time())
        last_closed_end = (now // _BAR_SECONDS) * _BAR_SECONDS
        longest_ema = max(self.settings.dcv2_ema_long_length, self.settings.dcv2_ema_filter_slow)
        bars_needed = max(
            self.settings.warmup_candles + longest_ema + 50,
            self.settings.warmup_days * 86400 // _BAR_SECONDS,
        )
        start = last_closed_end - bars_needed * _BAR_SECONDS
        candles = await self._fetch_history_paged(start, last_closed_end)
        current_bar = (now // _BAR_SECONDS) * _BAR_SECONDS
        closed = [c for c in candles if c.start_time < current_bar]
        for c in closed:
            self.strategy.update(c)
        if closed:
            self._last_closed_start = closed[-1].start_time
        log.info("DCv2 warmup done",
                 extra={"extra": {"candles": len(closed), "ready": self.strategy.ready}})

    async def _fetch_history_paged(self, start: int, end: int) -> list[Candle]:
        page_span = 2000 * _BAR_SECONDS
        out: list[Candle] = []
        cursor = start
        while cursor < end:
            chunk_end = min(cursor + page_span, end)
            page = await asyncio.to_thread(
                self.rest.get_candles, self.settings.symbol, "5m", cursor, chunk_end
            )
            out.extend(page)
            cursor = chunk_end
        seen: set[int] = set()
        unique: list[Candle] = []
        for c in sorted(out, key=lambda c: c.start_time):
            if c.start_time not in seen:
                seen.add(c.start_time)
                unique.append(c)
        return unique

    async def _on_reconnect(self) -> None:
        await self._sync_options_to_exchange()
        await self._maybe_reseed_after_gap()

    async def _maybe_reseed_after_gap(self) -> None:
        if self._last_closed_start is None:
            return
        now = int(time.time())
        current_bar = (now // _BAR_SECONDS) * _BAR_SECONDS
        if current_bar - self._last_closed_start > _BAR_SECONDS:
            log.warning("DCv2: candle gap detected — re-seeding")
            await self._reseed()

    async def _reseed(self) -> None:
        """Rebuild indicators from history WITHOUT losing the live trade: replay into a
        freshly reset strategy (re-feeding already-seen candles into the live one corrupts
        it), then re-impose the live trade so its SL/exits keep matching the real option."""
        snap = self.strategy.position_snapshot()
        await self._warmup(reset=True)
        if snap["in_long"] or snap["in_short"]:
            self.strategy.restore_position(snap)
        elif self.strategy.position_state != PositionState.FLAT:
            self.strategy.force_flat()   # replayed virtual trade must not trigger a ROLL

    def _align_after_restart(self) -> None:
        """After a cold start the replayed strategy may disagree with the real option."""
        if self.executor.has_open_position:
            trade = self._saved_trade
            if trade and (trade.get("in_long") or trade.get("in_short")):
                self.strategy.restore_position(trade)
                log.info("DCv2: restored trade SL/exit state from state file",
                         extra={"extra": {"sl_level": trade.get("sl_level")}})
            else:
                self.strategy.force_flat()
                log.error("DCv2: adopted option has no saved SL — only TP / 17:25 square-off "
                          "will close it")
                self._spawn(self.notifier.notify(
                    NotifyEvent.API_ERROR,
                    detail="DCv2 restarted with an open option but no saved SL; it will only "
                           "close on TP or 17:25 square-off -- check it manually"))
            return
        roll = self._saved_roll
        now = datetime.now(_IST)
        resume = now.replace(hour=self.settings.entry_resume_hour,
                             minute=self.settings.entry_resume_minute, second=0, microsecond=0)
        if (roll and roll.get("trade") and roll.get("date") == now.date().isoformat()
                and now < resume):
            self.strategy.restore_position(roll["trade"])
            log.info("DCv2: restored trade awaiting 17:30 rollover")
        elif self.strategy.position_state != PositionState.FLAT:
            self.strategy.force_flat()   # replayed virtual trade must not trigger a ROLL

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ------------------------------------------------------------------ #
    # Intracandle: ASAP entry + ASAP SL (TRAIL/EMA-cross stay closed-bar).
    # ------------------------------------------------------------------ #
    def _on_forming_candle(self, candle: Candle) -> None:
        if not self.settings.dcv2_intracandle_enabled:
            return
        task = asyncio.create_task(self._handle_forming_candle(candle))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _handle_forming_candle(self, candle: Candle) -> None:
        self._last_px = candle.close
        await self._retry_atm_close()
        if await self._retry_pending_exit(candle.close):
            return
        if not self.strategy.ready:
            return
        # ASAP SL: REAL price touching the fixed range level closes the leg NOW.
        if self.executor.has_open_position and not self._closing:
            long_sl, short_sl, sl = self.strategy.check_intracandle_sl(candle.close)
            if long_sl or short_sl:
                log.info("DCv2: intracandle SL touch — closing ASAP",
                         extra={"extra": {"sl": sl, "price": candle.close}})
                self.strategy.force_flat()
                # The SL bar must not count toward a new setup (the backtest's closed-bar
                # SL skips it); without this, live armed setups the backtest never had.
                self.strategy.mark_intracandle_exit()
                await self._close_leg("SL", btc_exit_price=sl if sl is not None else candle.close)
                return
        # ASAP entry: the instant REAL price breaks the pending trigger.
        if self.executor.has_open_position or self._entry_in_progress:
            return
        if not self.strategy.has_pending or self._entries_blocked():
            return
        confirmed, invalidated, entry_price = self.strategy.apply_intracandle_pending(candle)
        if invalidated:
            log.info("DCv2: setup invalidated intracandle (SL side hit before trigger)")
            return
        if confirmed:
            signal_dir = (SignalDir.LONG.value
                          if self.strategy.position_state == PositionState.LONG
                          else SignalDir.SHORT.value)
            log.info("DCv2: intracandle breakout — entering ASAP",
                     extra={"extra": {"trigger": entry_price}})
            await self._open_entry(signal_dir, self.strategy.sl_level, entry_price, tag="ENTRY")

    def _on_closed_candle(self, candle: Candle) -> None:
        task = asyncio.create_task(self._handle_closed_candle(candle))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _handle_closed_candle(self, candle: Candle) -> None:
        if self._last_closed_start is not None:
            gap = candle.start_time - self._last_closed_start
            if gap > _BAR_SECONDS:
                log.warning("DCv2: candle gap — re-seeding")
                await self._reseed()
                if self._last_closed_start is not None and self._last_closed_start >= candle.start_time:
                    self._last_btc_close = candle.close   # the replay already applied this candle
                    return
        self._last_closed_start = candle.start_time
        self._last_btc_close = candle.close
        self._last_px = candle.close

        await self._retry_atm_close()
        await self._retry_pending_exit(candle.close)   # never skip the strategy update

        # Strategy update -> closed-bar exits (SL / EMA_CROSS / TRAIL) + entries.
        dec = self.strategy.update(candle)

        # Optional per-candle diagnostic snapshot (DELTA_DCV2_DEBUG_STATE=true).
        if self.settings.dcv2_debug_state:
            log.info("DCv2 state", extra={"extra": {
                "candle": candle.start_time, "o": candle.open, "h": candle.high,
                "l": candle.low, "c": candle.close, "blocked": self._entries_blocked(),
                "has_option": self.executor.has_open_position, **self.strategy.debug_state()}})

        # 1. Closed-bar exit closes the option if we hold one. (Intracandle SL
        #    may already have handled it; guard on has_open_position.)
        if dec is not None and dec.has_exit and self.executor.has_open_position:
            exit_price = dec.long_exit_price if dec.long_exit else dec.short_exit_price
            await self._close_leg(dec.exit_reason or "SL", btc_exit_price=exit_price)

        # 2. 70% decay TP (mark check on the closed bar; the poll also runs).
        if self.executor.has_open_position and self._tp_price is not None:
            symbol = self.executor.tracked_symbol
            mark = None
            if symbol:
                try:
                    mark = await asyncio.to_thread(self.rest.get_mark_price, symbol)
                except Exception as exc:  # noqa: BLE001
                    log.warning("DCv2: get_mark_price failed", extra={"extra": {"error": str(exc)}})
            if mark is not None and mark <= self._tp_price:
                await self._close_tp(mark)
                return

        # 3. Closed-bar entry fallback (when intracandle is disabled, or a signal
        #    completes exactly on the close).
        if (dec is not None and dec.has_entry
                and not self.executor.has_open_position and not self._entries_blocked()):
            signal_dir = SignalDir.LONG.value if dec.buy_signal else SignalDir.SHORT.value
            await self._open_entry(signal_dir, dec.sl_level, candle.close, tag="ENTRY")
            return
        if (dec is not None and dec.has_entry and not self.executor.has_open_position
                and in_weekend_blackout(datetime.now(_IST), self.settings)):
            # Signal inside the weekend blackout: consume it untraded. Otherwise the strategy keeps a
            # virtual trade and the rollover below would sell it the moment the blackout ends.
            log.info("DCv2: entry signal inside weekend blackout â€” consumed, no trade")
            self.strategy.force_flat()
            return

        # 4. Rollover: directional trade still open but the option is flat (it was
        #    squared off at 17:25) -> re-sell in the same direction after the gap.
        if (self.settings.dcv2_rollover_enabled
                and not self.executor.has_open_position and not self._entry_in_progress
                and not self._entries_blocked()
                and self.strategy.position_state != PositionState.FLAT):
            signal_dir = (SignalDir.LONG.value
                          if self.strategy.position_state == PositionState.LONG
                          else SignalDir.SHORT.value)
            log.info("DCv2: rollover — re-selling option for the still-open trade")
            await self._open_entry(signal_dir, self.strategy.sl_level, candle.close, tag="ROLL")

    # ------------------------------------------------------------------ #
    async def _tp_poll_loop(self) -> None:
        interval = self.settings.dcv2_tp_poll_seconds
        while True:
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            await self._maybe_verify_position()
            try:
                await self._refresh_foreign()
            except Exception as exc:  # noqa: BLE001
                log.warning("DCv2: foreign refresh error", extra={"extra": {"error": str(exc)}})
            await self._retry_atm_close()
            if await self._retry_pending_exit(self._last_btc_close or 0.0):
                continue
            if self._closing or self._tp_price is None or not self.executor.has_open_position:
                continue
            symbol = self.executor.tracked_symbol
            if not symbol:
                continue
            try:
                mark = await asyncio.to_thread(self.rest.get_mark_price, symbol)
            except Exception as exc:  # noqa: BLE001
                log.warning("DCv2: TP-poll mark fetch failed", extra={"extra": {"error": str(exc)}})
                continue
            if mark is not None and self._tp_price is not None and mark <= self._tp_price:
                log.info("DCv2: 70% decay TP hit (poll)",
                         extra={"extra": {"mark": mark, "tp": self._tp_price}})
                await self._close_tp(mark)

    # ------------------------------------------------------------------ #
    async def _maybe_verify_position(self) -> None:
        if self.settings.paper_mode:
            return   # paper positions are not on the exchange; nothing to verify
        iv = self.settings.position_verify_seconds
        if iv <= 0 or self._closing or self._entry_in_progress or not self.executor.has_open_position:
            self._verify_misses = 0
            return
        now = time.time()
        if now - self._last_verify < iv:
            return
        self._last_verify = now
        tracked = self.executor.tracked_product_id
        try:
            positions = await asyncio.to_thread(
                self.rest.get_option_positions, self.executor.underlying
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("DCv2: position-verify fetch failed", extra={"extra": {"error": str(exc)}})
            return
        if any(p["size"] < 0 and p.get("product_id") == tracked for p in positions):
            self._verify_misses = 0
            return
        self._verify_misses += 1
        if self._verify_misses < 2:
            log.warning("DCv2: tracked position not on exchange (1st miss) — rechecking",
                        extra={"extra": {"contract": self.executor.tracked_symbol}})
            return
        contract = self.executor.tracked_symbol
        log.warning("DCv2: position closed OUTSIDE the bot — self-healing to FLAT",
                    extra={"extra": {"contract": contract}})
        self.executor.clear()
        if self.settings.state_file:
            position_state.clear(self.settings.state_file)
        self._entry_premium = self._tp_price = self._current_dir = None
        self._verify_misses = 0
        self.strategy.force_flat()
        await self.notifier.notify(
            NotifyEvent.EXIT, reason="closed outside the bot (self-healed)",
            contract=contract or "?", size=self.settings.option_contracts,
        )
        await self._close_atm("SYNC")   # the ATM leg never outlives the sold leg

    # ------------------------------------------------------------------ #
    async def _close_tp(self, mark: float) -> None:
        """70% decay TP: book the profit and FLATTEN the strategy so it hunts a
        fresh signal (no rollover of a booked trade)."""
        if self._closing or not self.executor.has_open_position:
            return
        self._closing = True
        try:
            contract = self.executor.tracked_symbol
            lots = self.executor.tracked_size or self.settings.option_contracts
            try:
                fill = await self.executor.close_option()
            except Exception as exc:  # noqa: BLE001
                log.error("DCv2: TP close failed", extra={"extra": {"error": str(exc)}})
                await self.notifier.notify(NotifyEvent.API_ERROR, detail=f"TP close: {exc}")
                return
            if self.settings.state_file:
                position_state.clear(self.settings.state_file)
            exit_prem = fill if fill is not None else mark
            entry_prem = self._entry_premium
            gross = (entry_prem - exit_prem) * lots * self._lot if entry_prem is not None else 0.0
            self.strategy.force_flat()
            self._entry_premium = self._tp_price = self._current_dir = None
            log.info("DCv2 TP hit", extra={"extra": {"contract": contract, "exit_prem": exit_prem}})
            await self.notifier.notify(
                NotifyEvent.EXIT, reason="TP", contract=contract or "?",
                entry_premium=entry_prem, exit_premium=exit_prem,
                pnl=round(gross, 2), size=lots,
            )
            await self._close_atm("TP")
        finally:
            self._closing = False

    async def _retry_pending_exit(self, btc_price: float) -> bool:
        """A strategy exit whose buy-back failed: keep retrying until it succeeds."""
        if self._exit_pending is None:
            return False
        if not self.executor.has_open_position:
            self._exit_pending = None
            return False
        if not self._closing:
            await self._close_leg(self._exit_pending, btc_exit_price=btc_price)
        return True

    async def _close_leg(self, reason: str, btc_exit_price: float) -> None:
        """Close the option because a strategy exit (SL / EMA_CROSS / TRAIL) fired
        or an intracandle SL was hit. The strategy is already/also flattened."""
        if self._closing or not self.executor.has_open_position:
            return
        self._closing = True
        try:
            contract = self.executor.tracked_symbol
            lots = self.executor.tracked_size or self.settings.option_contracts
            try:
                fill = await self.executor.close_option()
            except Exception as exc:  # noqa: BLE001
                log.error("DCv2: leg close failed — will retry every tick",
                          extra={"extra": {"error": str(exc), "reason": reason}})
                if self._exit_pending is None:
                    await self.notifier.notify(NotifyEvent.API_ERROR, detail=f"{reason} close: {exc} (retrying)")
                self._exit_pending = reason
                return
            self._exit_pending = None
            if self.settings.state_file:
                position_state.clear(self.settings.state_file)
            entry_prem = self._entry_premium
            gross = ((entry_prem - fill) * lots * self._lot
                     if (entry_prem is not None and fill is not None) else 0.0)
            self._entry_premium = self._tp_price = self._current_dir = None
            log.info("DCv2 exit", extra={"extra": {
                "reason": reason, "contract": contract, "btc_exit": btc_exit_price}})
            await self.notifier.notify(
                NotifyEvent.EXIT, reason=reason, contract=contract or "?",
                entry_premium=entry_prem, exit_premium=fill,
                pnl=round(gross, 2), size=lots,
            )
            await self._close_atm(reason)
        finally:
            self._closing = False

    # ------------------------------------------------------------------ #
    # ATM BUY leg (dcv2_atm_buy_lots > 0): bought right after every sell fill,
    # closed on every exit of the sold leg. A failed ATM order never touches
    # the sold leg; a failed ATM close is retried every tick.
    # ------------------------------------------------------------------ #
    async def _open_atm(self, signal_dir: int, btc_price: float, tag: str) -> None:
        if not self._atm_enabled or not self.executor.has_open_position:
            return
        if self.atm_executor.has_open_position:
            log.warning("DCv2: previous ATM leg still open (close pending) — not buying another",
                        extra={"extra": {"contract": self.atm_executor.tracked_symbol}})
            return
        px = self._last_px or btc_price
        if not px or px <= 0:
            log.warning("DCv2: no BTC price for the ATM strike — ATM buy skipped")
            return
        self._atm_busy = True
        try:
            try:
                fill, symbol = await self.atm_executor.open_option_by_otm_pct(signal_dir, px, 0.0)
            except Exception as exc:  # noqa: BLE001
                log.error("DCv2: ATM buy failed", extra={"extra": {"error": str(exc)}})
                await self.notifier.notify(
                    NotifyEvent.API_ERROR,
                    detail=f"DCv2: ATM buy failed ({exc}) -- the sold leg is open WITHOUT its ATM "
                           "buy. If an ATM position did open, the bot will flag it as untracked.")
                return
            if not self.atm_executor.has_open_position:
                log.warning("DCv2: ATM buy — no contract selected (empty chain)")
                await self.notifier.notify(NotifyEvent.API_ERROR,
                                           detail="DCv2: ATM buy skipped -- option chain empty")
                return
            if fill is None and symbol:
                try:
                    fill = await asyncio.to_thread(self.rest.get_mark_price, symbol)
                except Exception:  # noqa: BLE001 -- P&L display only
                    fill = None
            self._atm_entry = fill
            if self._atm_state_file:
                position_state.save(
                    self._atm_state_file, symbol=symbol or "",
                    product_id=self.atm_executor.tracked_product_id,
                    size=self.atm_executor.tracked_size, entry_premium=fill, direction=signal_dir)
            is_buy = signal_dir == SignalDir.LONG.value
            log.info("DCv2 ATM buy", extra={"extra": {"tag": tag, "symbol": symbol, "fill": fill,
                                                       "btc": px}})
            await self.notifier.notify(
                NotifyEvent.ENTRY_LONG if is_buy else NotifyEvent.ENTRY_SHORT,
                direction="CALL" if is_buy else "PUT", contract=symbol or "?", premium=fill,
                btc_price=px, tag=tag, side="buy",
            )
        finally:
            self._atm_busy = False
        if self._atm_close_pending is not None:   # sold leg closed while we were buying
            await self._close_atm(self._atm_close_pending)

    async def _close_atm(self, reason: str) -> None:
        if not self.atm_executor.has_open_position:
            self._atm_close_pending = None
            self._atm_close_alerted = False
            return
        if self._atm_busy:
            self._atm_close_pending = reason   # ATM order in flight -> close right after it
            return
        self._atm_busy = True
        try:
            contract = self.atm_executor.tracked_symbol
            lots = self.atm_executor.tracked_size
            try:
                fill = await self.atm_executor.close_option()
            except Exception as exc:  # noqa: BLE001
                log.error("DCv2: ATM close failed — will retry every tick",
                          extra={"extra": {"error": str(exc), "reason": reason}})
                if not self._atm_close_alerted:   # alert once per stuck close, not every retry
                    self._atm_close_alerted = True
                    await self.notifier.notify(NotifyEvent.API_ERROR,
                                               detail=f"DCv2: ATM {reason} close: {exc} (retrying)")
                self._atm_close_pending = reason
                return
            self._atm_close_pending = None
            self._atm_close_alerted = False
            if self._atm_state_file:
                position_state.clear(self._atm_state_file)
            entry = self._atm_entry
            self._atm_entry = None
            gross = ((fill - entry) * lots * self._lot
                     if (entry is not None and fill is not None) else 0.0)
            log.info("DCv2 ATM exit", extra={"extra": {"reason": reason, "contract": contract,
                                                        "fill": fill}})
            await self.notifier.notify(
                NotifyEvent.EXIT, reason=f"ATM {reason}", contract=contract or "?",
                entry_premium=entry, exit_premium=fill, pnl=round(gross, 2), size=lots, side="buy",
            )
        finally:
            self._atm_busy = False

    async def _retry_atm_close(self) -> None:
        if self._atm_close_pending is not None and not self._atm_busy:
            await self._close_atm(self._atm_close_pending)

    async def _open_entry(self, signal_dir: int, sl_level: float | None,
                          btc_price: float, tag: str) -> None:
        """SELL the option for a new signal (or a rollover). Bullish -> sell PUT,
        bearish -> sell CALL."""
        if self._entry_in_progress or self.executor.has_open_position or self._entry_premium is not None:
            return
        self._entry_in_progress = True
        try:
            is_buy = signal_dir == SignalDir.LONG.value
            try:
                fill, symbol = await self.executor.open_option_by_premium(
                    signal_dir, self.settings.target_premium
                )
            except OptionsMarginError as exc:
                log.error("DCv2: margin error", extra={"extra": {"error": str(exc)}})
                await self.notifier.notify(NotifyEvent.API_ERROR, detail=f"Margin: {exc}")
                self.strategy.force_flat()
                return
            except Exception as exc:  # noqa: BLE001
                log.error("DCv2: open_option_by_premium failed", extra={"extra": {"error": str(exc)}})
                await self.notifier.notify(NotifyEvent.API_ERROR, detail=str(exc))
                self.strategy.force_flat()
                return
            if fill is None:
                log.warning("DCv2: no option fill — flattening to stay in sync")
                self.strategy.force_flat()
                return

            self._entry_premium = fill
            self._tp_price = fill * self._tp_mult
            self._current_dir = signal_dir
            if self.settings.state_file:
                ok = position_state.save(
                    self.settings.state_file, symbol=symbol or "",
                    product_id=self.executor.tracked_product_id,
                    size=self.settings.option_contracts, entry_premium=fill,
                    tp_price=self._tp_price, direction=signal_dir,
                    trade=self.strategy.position_snapshot(),
                )
                if not ok and not self._state_write_alerted:
                    self._state_write_alerted = True
                    await self.notifier.notify(
                        NotifyEvent.API_ERROR,
                        detail=f"DCv2: could not save {self.settings.state_file} -- the open trade "
                               "will not survive a restart. Fix: sudo chown -R 10001:10001 state")
            direction = "PUT" if is_buy else "CALL"
            log.info("DCv2 entry", extra={"extra": {
                "tag": tag, "direction": direction, "symbol": symbol, "fill": fill,
                "tp_price": round(self._tp_price, 1), "sl_level": sl_level}})
            event = NotifyEvent.ENTRY_LONG if is_buy else NotifyEvent.ENTRY_SHORT
            await self.notifier.notify(
                event, direction=direction, contract=symbol or "?",
                premium=fill, btc_price=btc_price, sl_level=sl_level,
                tp_price=round(self._tp_price, 1), tag=tag,
            )
            await self._open_atm(signal_dir, btc_price, tag)
        finally:
            self._entry_in_progress = False

    # ------------------------------------------------------------------ #
    async def _sync_options_to_exchange(self) -> None:
        """Reconcile the open option with the exchange on start/reconnect (this
        sub-account runs only dcv2bot, so any open short is ours)."""
        if self.settings.paper_mode:
            # No real positions to reconcile; a paper leg never survives a
            # restart. Start flat and let the strategy re-hunt.
            self.executor.clear()
            self._entry_premium = self._tp_price = self._current_dir = None
            self.strategy.force_flat()
            self._closing = False
            log.info("DCv2 (paper): reconcile skipped — starting FLAT")
            return
        # An order in flight (entry fill / buy-back) would show up on the exchange
        # before the executor tracks it -> it must not be mistaken for a foreign position.
        for _ in range(60):
            if not (self._entry_in_progress or self._closing or self._atm_busy):
                break
            await asyncio.sleep(0.5)
        atm_saved = position_state.load(self._atm_state_file) if self._atm_state_file else None
        atm_owned = atm_saved.get("symbol") if atm_saved else None
        atm_pid = (self.atm_executor.tracked_product_id
                   if self.atm_executor.has_open_position else None)
        state_file = self.settings.state_file
        saved = position_state.load(state_file) if state_file else None
        owned_symbol = saved.get("symbol") if saved else None
        tracked_pid = self.executor.tracked_product_id if self.executor.has_open_position else None
        believe_owned = owned_symbol is not None or self.executor.has_open_position
        self._saved_trade = saved.get("trade") if saved else None
        self._saved_roll = saved.get("roll") if saved else None

        positions: list[dict] = []
        shorts: list[dict] = []
        for attempt in range(3):
            try:
                positions = await asyncio.to_thread(
                    self.rest.get_option_positions, self.executor.underlying
                )
            except Exception as exc:  # noqa: BLE001
                log.error("DCv2 reconcile: fetch failed",
                          extra={"extra": {"error": str(exc), "attempt": attempt}})
                positions = []
            shorts = [p for p in positions if p["size"] < 0]
            if shorts or not believe_owned:
                break
            log.warning("DCv2 reconcile: expected a position but fetch is empty — retrying",
                        extra={"extra": {"owned": owned_symbol, "attempt": attempt}})
            await asyncio.sleep(1.5)

        # Ours = the position the state file says we opened, OR the one the executor is
        # already tracking in memory (covers a state file that could not be written).
        # Anything else on this sub-account is untracked: never adopt it (no SL/TP), and
        # block new entries.
        mine = next((p for p in shorts
                     if (owned_symbol and p.get("symbol") == owned_symbol)
                     or (tracked_pid is not None and p.get("product_id") == tracked_pid)), None)
        # The ATM BUY leg is a LONG: ours = the state-file symbol or the in-memory one.
        atm_mine = next((p for p in positions if p["size"] > 0 and p is not mine
                         and ((atm_owned and p.get("symbol") == atm_owned)
                              or (atm_pid is not None and p.get("product_id") == atm_pid))), None)
        sib = position_state.sibling_symbols(self.settings.sibling_state_files)
        foreign = sorted(p.get("symbol", "?") for p in positions
                         if p is not mine and p is not atm_mine and p.get("symbol") not in sib)
        await self._set_foreign(foreign)
        self._foreign_candidate = None
        self._last_foreign_check = time.time()
        self._reconcile_atm(atm_mine, atm_saved)

        if mine is not None:
            if saved and saved.get("symbol") == mine.get("symbol"):
                self._entry_premium = saved.get("entry_premium")
                self._tp_price = saved.get("tp_price")
                self._current_dir = saved.get("direction")
            # else: matched via in-memory tracking -- keep the live entry/TP values.
            opt_type = OptionType.CALL if mine["symbol"].startswith("C-") else OptionType.PUT
            self.executor.adopt(mine["product_id"], mine["size"], opt_type, mine.get("symbol"))
            log.info("DCv2 reconcile: adopted open short",
                     extra={"extra": {"symbol": mine["symbol"]}})
            return

        if believe_owned:
            if not self.executor.has_open_position and saved and saved.get("product_id"):
                self._entry_premium = saved.get("entry_premium")
                self._tp_price = saved.get("tp_price")
                self._current_dir = saved.get("direction")
                opt_type = OptionType.CALL if str(owned_symbol).startswith("C-") else OptionType.PUT
                self.executor.adopt(int(saved["product_id"]), int(saved.get("size") or 0),
                                    opt_type, owned_symbol)
            log.warning("DCv2 reconcile: position not returned by exchange — preserving "
                        "tracked/state position, will NOT open new trades. If it was closed "
                        "manually, clear the state file and restart.",
                        extra={"extra": {"owned": owned_symbol}})
            return

        self.executor.clear()
        self._entry_premium = self._tp_price = self._current_dir = None
        # Only reset the strategy on a genuine position DESYNC. When it is already
        # flat, a reconnect reconcile must NOT force_flat() -- that would wipe the
        # in-progress hunt/touch/range (and any armed pending), making the bot drop
        # setups that were mid-formation when the WebSocket reconnected.
        if self.strategy.position_state != PositionState.FLAT:
            self.strategy.force_flat()
        self._closing = False
        log.info("DCv2 reconcile: no owned position — state FLAT")
        if self.atm_executor.has_open_position:
            # Sold leg is gone but its ATM leg is still open -> close it (never orphaned).
            log.warning("DCv2 reconcile: ATM leg open without its sold leg — closing it",
                        extra={"extra": {"contract": self.atm_executor.tracked_symbol}})
            await self._close_atm("SYNC")

    def _reconcile_atm(self, atm_mine: dict | None, atm_saved: dict | None) -> None:
        """Adopt our ATM long after a restart. If the exchange does not show it, keep
        tracking it (a transiently empty fetch must not turn it into an 'untracked'
        position); the next close clears it via reduce-only if it is really gone."""
        if atm_mine is not None:
            if self.atm_executor.tracked_product_id != atm_mine.get("product_id"):
                opt_type = OptionType.CALL if atm_mine["symbol"].startswith("C-") else OptionType.PUT
                self.atm_executor.adopt(atm_mine["product_id"], atm_mine["size"], opt_type,
                                        atm_mine.get("symbol"))
                if atm_saved and atm_saved.get("symbol") == atm_mine.get("symbol"):
                    self._atm_entry = atm_saved.get("entry_premium")
                log.info("DCv2 reconcile: adopted ATM long", extra={"extra": {"symbol": atm_mine["symbol"]}})
            return
        if (not self.atm_executor.has_open_position and atm_saved
                and atm_saved.get("product_id") and atm_saved.get("symbol")):
            sym = str(atm_saved["symbol"])
            opt_type = OptionType.CALL if sym.startswith("C-") else OptionType.PUT
            self.atm_executor.adopt(int(atm_saved["product_id"]), int(atm_saved.get("size") or 0),
                                    opt_type, sym)
            self._atm_entry = atm_saved.get("entry_premium")
            log.warning("DCv2 reconcile: ATM leg in state file not returned by exchange — "
                        "tracking it until the next close", extra={"extra": {"symbol": sym}})

    async def _set_foreign(self, foreign: list[str]) -> None:
        """Update the untracked-position block; alert when it turns on AND when it lifts."""
        if foreign == self._foreign_symbols:
            return
        was_blocked = bool(self._foreign_symbols)
        self._foreign_symbols = foreign
        if foreign:
            log.error("DCv2 reconcile: untracked option positions on account — NOT adopting, "
                      "new entries blocked until they are closed",
                      extra={"extra": {"symbols": foreign}})
            await self.notifier.notify(
                NotifyEvent.API_ERROR,
                detail=f"DCv2: untracked positions {foreign} on the account -- not adopted, "
                       "entries blocked until closed")
        elif was_blocked:
            log.info("DCv2: untracked positions gone — entries unblocked")
            await self.notifier.notify(
                NotifyEvent.API_ERROR,
                detail="DCv2: untracked positions are gone -- entries unblocked")

    async def _refresh_foreign(self) -> None:
        """Re-check the account for positions the bot does not own, every
        ``position_verify_seconds`` (not just on reconnect): the block lifts as soon as
        they are gone, and a new one (manual order, an entry whose response was lost)
        is caught within a minute. A NEW foreign set must be seen twice in a row before
        it blocks, so exchange lag right after our own close never blocks entries."""
        if self.settings.paper_mode:
            return
        iv = self.settings.position_verify_seconds
        if iv <= 0 or self._closing or self._entry_in_progress or self._atm_busy:
            return
        now = time.time()
        if now - self._last_foreign_check < iv:
            return
        self._last_foreign_check = now
        try:
            positions = await asyncio.to_thread(
                self.rest.get_option_positions, self.executor.underlying
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("DCv2: foreign-position check failed", extra={"extra": {"error": str(exc)}})
            return
        if self._closing or self._entry_in_progress or self._atm_busy:
            return   # an order landed while we were fetching; judge on the next pass
        own = {pid for pid in (
            self.executor.tracked_product_id if self.executor.has_open_position else None,
            self.atm_executor.tracked_product_id if self.atm_executor.has_open_position else None,
        ) if pid is not None}
        sib = position_state.sibling_symbols(self.settings.sibling_state_files)
        foreign = sorted(p.get("symbol", "?") for p in positions
                         if p.get("product_id") not in own and p.get("symbol") not in sib)
        if not foreign or set(foreign) <= set(self._foreign_symbols):
            self._foreign_candidate = None
            await self._set_foreign(foreign)        # lifting / shrinking applies at once
        elif foreign == self._foreign_candidate:
            self._foreign_candidate = None
            await self._set_foreign(foreign)        # confirmed on two consecutive checks
        else:
            self._foreign_candidate = foreign

    # ------------------------------------------------------------------ #
    # Daily 17:25 square-off + Friday-flat; 17:30 rollover is in the closed-bar
    # handler (re-sells while the directional trade is still open).
    # ------------------------------------------------------------------ #
    def _entries_blocked(self) -> bool:
        if self._foreign_symbols:
            return True
        now = datetime.now(_IST)
        if in_weekend_blackout(now, self.settings):
            return True
        if now.weekday() in self.settings.skip_weekday_ints:
            return True
        if (self.settings.dcv2_no_entry_friday_evening
                and (now.weekday() + 1) % 7 in self.settings.skip_weekday_ints
                and (now.hour, now.minute) >= (self.settings.square_off_hour,
                                               self.settings.square_off_minute)):
            return True   # evening before a skip day: nothing opened into the weekend
        if self.settings.dcv2_continuous_roll:
            return False   # no same-day settlement gap -- _square_off() rolls immediately
        if self._sq_off_date != now.date():
            return False
        resume = now.replace(hour=self.settings.entry_resume_hour,
                             minute=self.settings.entry_resume_minute, second=0, microsecond=0)
        return now < resume

    def _weekend_flat_today(self, now: datetime) -> bool:
        """True on the last session before a skip day: flatten (don't roll) when
        today OR tomorrow is a blocked weekday (so Friday's 17:25 ends the trade
        before Saturday). Matches the backtest's fri-flat mode."""
        if not self.settings.dcv2_weekend_flat:
            return False
        skip = self.settings.skip_weekday_ints
        return now.weekday() in skip or ((now.weekday() + 1) % 7) in skip

    async def _square_off_scheduler(self) -> None:
        while True:
            now = datetime.now(_IST)
            target = now.replace(hour=self.settings.square_off_hour,
                                 minute=self.settings.square_off_minute, second=0, microsecond=0)
            if now >= target:
                target += timedelta(days=1)
            wait_s = (target - now).total_seconds()
            log.info("DCv2: next 17:25 square-off",
                     extra={"extra": {"at": target.isoformat(), "in_s": int(wait_s)}})
            try:
                await asyncio.sleep(wait_s)
            except asyncio.CancelledError:
                raise
            try:
                await self._square_off()
            except Exception as exc:  # noqa: BLE001
                log.error("DCv2: square-off failed", extra={"extra": {"error": str(exc)}})
            await asyncio.sleep(60)

    async def _square_off(self) -> None:
        now = datetime.now(_IST)
        self._sq_off_date = now.date()
        weekend_flat = self._weekend_flat_today(now)
        still_open = self.strategy.position_state != PositionState.FLAT
        continuous_roll = self.settings.dcv2_continuous_roll and not weekend_flat and still_open
        reason = "WEEKEND" if weekend_flat else ("ROLL" if continuous_roll else "EOD")
        log.info("DCv2: 17:25 square-off firing",
                 extra={"extra": {"date": str(self._sq_off_date), "weekend_flat": weekend_flat,
                                  "continuous_roll": continuous_roll}})
        if self.executor.has_open_position:
            try:
                contract = self.executor.tracked_symbol
                lots = self.executor.tracked_size or self.settings.option_contracts
                fill = await self.executor.close_option()
                if self.settings.state_file:
                    position_state.clear(self.settings.state_file)
                entry_prem = self._entry_premium
                gross = ((entry_prem - fill) * lots * self._lot
                         if (entry_prem is not None and fill is not None) else 0.0)
                self._entry_premium = self._tp_price = self._current_dir = None
                await self.notifier.notify(
                    NotifyEvent.EXIT, reason=reason, contract=contract or "?",
                    entry_premium=entry_prem, exit_premium=fill, pnl=round(gross, 2), size=lots,
                )
            except Exception as exc:  # noqa: BLE001
                log.error("DCv2: square-off close failed — will retry every tick",
                          extra={"extra": {"error": str(exc)}})
                await self.notifier.notify(NotifyEvent.API_ERROR, detail=f"{reason} close: {exc} (retrying)")
                self._exit_pending = reason
                if weekend_flat:
                    self.strategy.force_flat()
                return
        # The ATM leg closes with the sold leg (also a stray one when the sold leg is flat).
        await self._close_atm(reason)
        # Friday: end the directional trade entirely (no weekend rollover).
        if weekend_flat:
            self.strategy.force_flat()
            log.info("DCv2: weekend-flat — directional trade closed, no rollover")
            return
        # Continuous-roll: immediately re-sell for the still-open directional trade
        # in THIS SAME event -- no 17:25-17:30 wait (validated in backtest: +14-51%
        # over the gapped version). Mon-Thu, gapped mode (default): leave the
        # option flat here; the 17:30 rollover in _handle_closed_candle re-sells
        # it once _entries_blocked() clears.
        if still_open and not continuous_roll and self.settings.state_file:
            # Remember the trade awaiting the 17:30 rollover so a restart in the gap resumes it.
            position_state.save(self.settings.state_file,
                                roll={"date": now.date().isoformat(),
                                      "trade": self.strategy.position_snapshot()})
        if continuous_roll:
            state = self.strategy.position_state
            if state == PositionState.FLAT:
                # Race: the same-timestamp candle-close handler flattened the
                # strategy (SL/EMA_CROSS/TRAIL) while close_option() above was
                # awaiting. Nothing left to roll -- selling here would open an
                # untracked position with no real signal or SL behind it.
                log.warning("DCv2: continuous-roll skipped — strategy went FLAT "
                            "during square-off (candle-close race)")
                return
            signal_dir = SignalDir.LONG.value if state == PositionState.LONG else SignalDir.SHORT.value
            btc_price = self._last_btc_close if self._last_btc_close is not None else 0.0
            log.info("DCv2: continuous-roll — immediately re-selling at square-off")
            await self._open_entry(signal_dir, self.strategy.sl_level, btc_price, tag="ROLL")

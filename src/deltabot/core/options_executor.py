"""Options execution engine — translates strategy signals into C/P short trades.

When OPTIONS_MODE is enabled the underlying BTC price and the existing
Supertrend/EMA/Prev-Day strategy are still used for signal generation.
Execution is replaced:

  BUY  signal  -> Sell ITM PUT  (P)  (strike = round(btc_close + offset, interval))
  SELL signal  -> Sell ITM CALL (C)  (strike = round(btc_close - offset, interval))
  Exit (SL/EOD)-> Buy back (reduce-only) the tracked short option at market price

Delta Exchange uses single-letter C/P designators (NOT the NSE CE/PE convention).
The contract symbol is ``{C|P}-{UNDERLYING}-{STRIKE}-{ddmmyy}`` (e.g.
``P-BTC-100400-060625``); the construction lives in
:meth:`RestClient.resolve_option_product_id`.

Expiry: nearest daily expiry in IST. Delta options settle at 17:30 IST (12:00
UTC); if the current IST hour is at/after ``option_expiry_cutoff_hour`` the next
day's expiry is used so we never enter a contract that expires imminently.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from ..config import Settings
from ..enums import OptionType, Side, SignalDir
from ..exchange.rest_client import DeltaRestError, RestClient
from ..logging_setup import get_logger
from . import position_state

log = get_logger(__name__)

_IST = ZoneInfo("Asia/Kolkata")

# Contract multiplier: 1 option lot = this much of the underlying. Duplicated
# from backtest/option_pricing.py's own LOT_SIZE/LOT_BTC (not imported --
# same convention as this repo's indicator helper classes, which are also
# duplicated per-file rather than shared between the backtest and live layers).
_LOT_SIZE = {"BTC": 0.001, "ETH": 0.01}
_LOT_DEFAULT = 0.001


class OptionsMarginError(RuntimeError):
    """Raised when available balance is below the configured floor to sell options."""


class OptionsExecutor:
    """Manages entry and exit for a single option leg (SELL short or BUY long,
    per ``settings.option_side``)."""

    def __init__(self, rest: RestClient, settings: Settings, side: str | None = None) -> None:
        self._rest = rest
        self._settings = settings
        self._side = side  # "buy"/"sell" overrides settings.option_side for this leg only
        # Tracked open position (cleared on close / reconcile-flat).
        self._product_id: int | None = None
        self._claimed: str | None = None     # symbol claimed during the last selection (shared-account mode)
        self._size: int = 0
        self._option_type: OptionType | None = None
        self._symbol: str | None = None  # human-readable contract, e.g. C-BTC-61400-250626
        self._strike: float | None = None
        # Outcome of the most recent _maybe_set_leverage() call: None = not
        # attempted (option_leverage<=0 or buy-side), True = exchange
        # accepted it, False = the call raised (best-effort -- the trade
        # still went through at the exchange's default margin). Read by
        # callers that want to surface this (e.g. a Telegram entry note).
        self.last_leverage_ok: bool | None = None

    @property
    def is_buy_side(self) -> bool:
        return (self._side or self._settings.option_side) == "buy"

    def _option_type_for(self, signal_dir: int) -> OptionType:
        """SELL: bullish -> sell PUT, bearish -> sell CALL. BUY: bullish -> buy
        CALL, bearish -> buy PUT (the mirror -- a bought CALL profits when BTC
        rises, matching a bullish signal directly)."""
        if self.is_buy_side:
            return OptionType.CALL if signal_dir == SignalDir.LONG else OptionType.PUT
        return OptionType.PUT if signal_dir == SignalDir.LONG else OptionType.CALL

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @property
    def underlying(self) -> str:
        """Bare underlying asset token for option symbols (e.g. ``BTC``).

        Strips ``USDT`` before ``USD`` so ``BTCUSDT`` -> ``BTC`` (not ``BTCT``).
        """
        return self._settings.symbol.replace("USDT", "").replace("USD", "")

    @property
    def has_open_position(self) -> bool:
        return self._product_id is not None

    @property
    def tracked_product_id(self) -> int | None:
        return self._product_id

    @property
    def tracked_symbol(self) -> str | None:
        """Human-readable contract symbol of the tracked leg (e.g. C-BTC-61400-250626)."""
        return self._symbol

    @property
    def tracked_size(self) -> int:
        """Lot count of the tracked leg -- the ACTUAL size used, which for a
        balance-fraction entry differs from settings.option_contracts."""
        return self._size

    @property
    def tracked_strike(self) -> float | None:
        return self._strike

    def adopt(
        self, product_id: int, size: int, option_type: OptionType, symbol: str | None = None
    ) -> None:
        """Adopt an existing short option position discovered during reconciliation."""
        self._product_id = product_id
        self._size = abs(size)
        self._option_type = option_type
        self._symbol = symbol
        log.info(
            "Adopted existing option position",
            extra={"extra": {"product_id": product_id, "size": self._size, "type": option_type.value}},
        )

    def clear(self) -> None:
        """Forget any tracked position (used when the exchange shows flat)."""
        self._release_claim(self._symbol)
        self._product_id = None
        self._size = 0
        self._option_type = None
        self._symbol = None
        self._strike = None

    def _claims_dir(self) -> str | None:
        """Claims are only used on a shared account (sibling files configured) with a real executor."""
        s = self._settings
        if not s.sibling_state_files or not s.state_file or s.paper_mode:
            return None
        return str(Path(s.state_file).parent / "claims")

    def _release_claim(self, symbol: str | None) -> None:
        claims = self._claims_dir()
        if claims and symbol:
            position_state.release_symbol(claims, symbol, self._settings.state_file)

    async def current_price(self, symbol: str, mark: float | None = None, max_age_sec: int = 120) -> float | None:
        """Price used for strike ranking and take-profit checks. Mark price by default; with
        ``option_use_trade_price`` the close of the last 1-minute trade candle (backtest data), falling back
        to mark if the contract has not traded within ``max_age_sec`` or the fetch fails."""
        if not self._settings.option_use_trade_price:
            if mark is not None:
                return mark
            try:
                return await asyncio.to_thread(self._rest.get_mark_price, symbol)
            except Exception as exc:  # noqa: BLE001
                log.warning("mark price fetch failed", extra={"extra": {"symbol": symbol, "error": str(exc)}})
                return None
        now = int(time.time())
        try:
            hist = await asyncio.to_thread(self._rest.get_candles, symbol, "1m", now - max_age_sec, now)
        except Exception as exc:  # noqa: BLE001
            log.warning("trade-candle fetch failed — using mark", extra={"extra": {"symbol": symbol, "error": str(exc)}})
            hist = None
        if hist and now - hist[-1].start_time <= max_age_sec:
            return hist[-1].close
        if mark is not None:
            return mark
        try:
            return await asyncio.to_thread(self._rest.get_mark_price, symbol)
        except Exception as exc:  # noqa: BLE001
            log.warning("mark price fetch failed", extra={"extra": {"symbol": symbol, "error": str(exc)}})
            return None

    async def select_by_premium(
        self, signal_dir: int, target_premium: float
    ) -> dict | None:
        """Pick the listed contract whose MARK PRICE is closest to ``target_premium``,
        WITHOUT placing any order. Used both by :meth:`open_option_by_premium` (which
        then sells it) and by paper-trade tracking (which never sells it, but still
        needs a real symbol + mark price to poll for a would-be TP).

        Returns the winning chain entry dict (``symbol``, ``mark_price``,
        ``product_id``, ``strike``, ...) or ``None`` if the chain is empty/unpriced.
        """
        option_type = self._option_type_for(signal_dir)
        expiry = self._select_expiry()
        underlying = self.underlying

        try:
            chain = await asyncio.to_thread(
                self._rest.get_option_chain, underlying, expiry, option_type
            )
        except Exception as exc:  # noqa: BLE001
            log.error("get_option_chain failed in select_by_premium", extra={"extra": {"error": str(exc)}})
            return None

        candidates = [c for c in chain if c.get("mark_price") is not None]
        if not candidates:
            log.warning("No option contracts with mark_price — cannot select by premium")
            return None

        # Shared-account rules (all off unless configured): never pick a contract another bot on this
        # account already sells, keep the premium inside [min, max], and claim the pick atomically so two bots
        # firing at the same moment cannot both take it.
        sib = position_state.sibling_symbols(self._settings.sibling_state_files)
        if sib:
            candidates = [c for c in candidates if c["symbol"] not in sib]
        lo, hi = self._settings.option_premium_min, self._settings.option_premium_max
        if hi > 0:
            candidates = [c for c in candidates if lo <= c["mark_price"] <= hi]
        if not candidates:
            log.warning("No eligible contract (premium band / sibling-held)",
                        extra={"extra": {"band": [lo, hi], "sibling_symbols": sorted(sib)}})
            return None
        if self._settings.option_use_trade_price:
            # Rank by last-trade price like the backtest. Only the closest few by mark are looked up (bounded
            # latency); the premium band above stays on mark price.
            shortlist = sorted(candidates, key=lambda c: abs(c["mark_price"] - target_premium))[:10]
            prices = await asyncio.gather(*(self.current_price(c["symbol"], c["mark_price"]) for c in shortlist))
            ordered = [c for c, _ in sorted(zip(shortlist, prices), key=lambda cp: abs(cp[1] - target_premium))]
        else:
            ordered = sorted(candidates, key=lambda c: abs(c["mark_price"] - target_premium))
        claims = self._claims_dir()
        best = None
        for c in ordered:
            if claims is None or position_state.claim_symbol(claims, c["symbol"], self._settings.state_file):
                best = c
                self._claimed = c["symbol"] if claims is not None else None
                break
        if best is None:
            log.warning("Every eligible contract is claimed by another bot")
            return None
        log.info(
            "Selected option by premium",
            extra={"extra": {
                "symbol": best["symbol"], "mark_price": best["mark_price"],
                "target_premium": target_premium, "strike": best["strike"],
            }},
        )
        return best

    async def open_option_by_premium(
        self, signal_dir: int, target_premium: float
    ) -> tuple[float | None, str | None]:
        """Sell-side entry (see :meth:`_open_option_by_premium_inner`); a symbol claimed during selection is
        released again if the order fails or nothing is opened, so it never blocks a sibling."""
        self._claimed = None
        try:
            res = await self._open_option_by_premium_inner(signal_dir, target_premium)
        except BaseException:
            self._release_claim(self._claimed)
            raise
        if res[0] is None:
            self._release_claim(self._claimed)
        return res

    async def _open_option_by_premium_inner(
        self, signal_dir: int, target_premium: float
    ) -> tuple[float | None, str | None]:
        """Open a short option whose MARK PRICE is closest to ``target_premium``.

        Selects via :meth:`select_by_premium`, places a SELL order, and returns
        ``(fill_price, symbol)``. Returns ``(None, None)`` on failure (chain empty,
        margin error, etc.) — the caller must handle this gracefully without crashing.
        """
        if self._product_id is not None:
            log.warning(
                "open_option_by_premium called while position already tracked — skipping",
                extra={"extra": {"existing_product_id": self._product_id}},
            )
            return None, None

        best = await self.select_by_premium(signal_dir, target_premium)
        if best is None:
            return None, None
        option_type = self._option_type_for(signal_dir)
        open_side = Side.BUY if self.is_buy_side else Side.SELL

        await self._check_balance()
        if not self.is_buy_side:
            await self._maybe_set_leverage(best["product_id"])   # leverage/margin is a sell-side concept

        size = self._settings.option_contracts
        try:
            result = await asyncio.to_thread(
                self._rest.place_market_order, best["product_id"], size, open_side
            )
            fill = result.average_fill_price
        except OptionsMarginError:
            raise
        except Exception as exc:  # noqa: BLE001
            # The order may have reached the exchange even though the reply was lost
            # (timeout / connection reset). Never leave a live position untracked: look
            # for it, and adopt it if it is there; otherwise the order really failed.
            await asyncio.sleep(1.5)
            filled = await self._find_open_position(best["product_id"])
            if filled is None:
                raise
            log.warning("Order reply lost but the position IS open — tracking it",
                        extra={"extra": {"product_id": best["product_id"], "error": str(exc)}})
            fill = filled.get("entry_price")

        self._product_id = best["product_id"]
        self._size = size
        self._option_type = option_type
        self._symbol = best["symbol"]
        self._strike = best["strike"]

        if fill is None:
            # Filled but the reply carried no average price: use the position's entry,
            # else the mark, so the caller can still set its TP/SL instead of treating
            # a LIVE position as a failed order.
            pos = await self._find_open_position(best["product_id"])
            fill = (pos or {}).get("entry_price") or best["mark_price"]

        log.info(
            f"Option {open_side.value.upper()} (by premium) placed",
            extra={"extra": {
                "product_id": best["product_id"], "size": size,
                "fill_price": fill, "mark_price": best["mark_price"],
            }},
        )
        return fill, best["symbol"]

    async def _find_open_position(self, product_id: int) -> dict | None:
        try:
            positions = await asyncio.to_thread(self._rest.get_option_positions, self.underlying)
        except Exception:  # noqa: BLE001
            return None
        return next((p for p in positions
                     if p.get("product_id") == product_id and p.get("size")), None)

    async def select_by_otm_pct(
        self, signal_dir: int, btc_price: float, otm_pct: float
    ) -> dict | None:
        """Pick the listed contract whose STRIKE is closest to a target strike
        ``otm_pct``%% away from ``btc_price``, OTM in the natural direction for
        each side (CALL strike ABOVE spot, PUT strike BELOW spot), WITHOUT
        placing any order. Mirrors :meth:`select_by_premium` exactly, just
        selecting on strike distance instead of mark-price distance -- added
        for the daily strangle bot, which picks its legs by a fixed %-OTM
        rule rather than a target premium.

        Returns the winning chain entry dict or ``None`` if the chain is
        empty/unpriced.
        """
        option_type = self._option_type_for(signal_dir)
        expiry = self._select_expiry()
        underlying = self.underlying

        raw_target = (btc_price * (1 + otm_pct / 100.0) if option_type == OptionType.CALL
                      else btc_price * (1 - otm_pct / 100.0))
        interval = self._settings.option_strike_interval
        target_strike = int(round(raw_target / interval) * interval)

        try:
            chain = await asyncio.to_thread(
                self._rest.get_option_chain, underlying, expiry, option_type
            )
        except Exception as exc:  # noqa: BLE001
            log.error("get_option_chain failed in select_by_otm_pct", extra={"extra": {"error": str(exc)}})
            return None

        candidates = [c for c in chain if c.get("strike") is not None]
        if not candidates:
            log.warning("No option contracts with strike — cannot select by OTM %")
            return None

        best = min(candidates, key=lambda c: abs(c["strike"] - target_strike))
        log.info(
            "Selected option by OTM %",
            extra={"extra": {
                "symbol": best["symbol"], "strike": best["strike"],
                "target_strike": target_strike, "otm_pct": otm_pct, "btc_price": btc_price,
            }},
        )
        return best

    async def open_option_by_otm_pct(
        self, signal_dir: int, btc_price: float, otm_pct: float
    ) -> tuple[float | None, str | None]:
        """Open a short option at the listed strike closest to ``otm_pct``%%
        OTM from ``btc_price``. Mirrors :meth:`open_option_by_premium` exactly
        (same failure/return shape), just via :meth:`select_by_otm_pct`."""
        if self._product_id is not None:
            log.warning(
                "open_option_by_otm_pct called while position already tracked — skipping",
                extra={"extra": {"existing_product_id": self._product_id}},
            )
            return None, None

        best = await self.select_by_otm_pct(signal_dir, btc_price, otm_pct)
        if best is None:
            return None, None
        option_type = self._option_type_for(signal_dir)
        open_side = Side.BUY if self.is_buy_side else Side.SELL

        await self._check_balance()
        if not self.is_buy_side:
            await self._maybe_set_leverage(best["product_id"])

        size = self._settings.option_contracts
        result = await asyncio.to_thread(
            self._rest.place_market_order, best["product_id"], size, open_side
        )

        self._product_id = best["product_id"]
        self._size = size
        self._option_type = option_type
        self._symbol = best["symbol"]
        self._strike = best["strike"]

        log.info(
            f"Option {open_side.value.upper()} (by OTM %) placed",
            extra={"extra": {
                "product_id": best["product_id"], "size": size,
                "fill_price": result.average_fill_price, "strike": best["strike"],
            }},
        )
        return result.average_fill_price, best["symbol"]

    async def open_option_at_strike(
        self, option_type: OptionType, expiry: date, target_strike: float
    ) -> tuple[float | None, str | None]:
        """Open ``option_type`` on a specific ``expiry`` at the listed strike nearest
        ``target_strike`` (BUY or SELL per this leg's side). Returns ``(fill, symbol)``."""
        if self._product_id is not None:
            log.warning("open_option_at_strike called while position already tracked — skipping",
                        extra={"extra": {"existing_product_id": self._product_id}})
            return None, None
        product_id, strike, symbol = await self._select_contract(
            self.underlying, expiry, int(round(target_strike)), option_type)
        open_side = Side.BUY if self.is_buy_side else Side.SELL
        await self._check_balance()
        if not self.is_buy_side:
            await self._maybe_set_leverage(product_id)
        size = self._settings.option_contracts
        result = await asyncio.to_thread(self._rest.place_market_order, product_id, size, open_side)
        self._product_id = product_id
        self._size = size
        self._option_type = option_type
        self._symbol = symbol
        self._strike = strike
        log.info(f"Option {open_side.value.upper()} (at strike) placed", extra={"extra": {
            "symbol": symbol, "strike": strike, "target_strike": target_strike,
            "size": size, "fill_price": result.average_fill_price}})
        return result.average_fill_price, symbol

    async def _open_by_balance_fraction_from_candidate(
        self, best: dict, signal_dir: int, balance_fraction: float, margin_asset: str | None,
    ) -> tuple[float | None, str | None, int]:
        """Shared tail for :meth:`open_option_by_balance_fraction` and
        :meth:`open_option_by_trade_price_and_balance_fraction`: given an
        ALREADY-SELECTED candidate (from either select_by_premium or
        select_by_trade_price), fetch balance, compute lots from
        ``best["mark_price"]`` (the real-time value, used for sizing
        regardless of which method picked the strike), and place the order.
        Returns ``(fill_price, symbol, lots)``; ``lots`` is 0 on any failure
        (balance fetch error, balance too small for even 1 lot) and the
        caller should treat that exactly like a failed entry.
        """
        try:
            balance = await asyncio.to_thread(self._rest.get_available_balance, margin_asset)
        except Exception as exc:  # noqa: BLE001
            log.error("get_available_balance failed in balance-fraction sizing",
                     extra={"extra": {"error": str(exc)}})
            return None, None, 0

        lot_size = _LOT_SIZE.get(self.underlying, _LOT_DEFAULT)
        cost_per_lot = best["mark_price"] * lot_size
        lots = int((balance_fraction * balance) // cost_per_lot) if cost_per_lot > 0 else 0
        if lots <= 0:
            log.warning(
                "Balance-fraction sizing produced 0 lots — skipping entry",
                extra={"extra": {"balance": balance, "balance_fraction": balance_fraction,
                                  "mark_price": best["mark_price"], "cost_per_lot": cost_per_lot}},
            )
            return None, None, 0

        option_type = self._option_type_for(signal_dir)
        open_side = Side.BUY if self.is_buy_side else Side.SELL

        await self._check_balance()
        if not self.is_buy_side:
            await self._maybe_set_leverage(best["product_id"])

        result = await asyncio.to_thread(
            self._rest.place_market_order, best["product_id"], lots, open_side
        )

        self._product_id = best["product_id"]
        self._size = lots
        self._option_type = option_type
        self._symbol = best["symbol"]
        self._strike = best["strike"]

        log.info(
            f"Option {open_side.value.upper()} (by balance fraction) placed",
            extra={"extra": {
                "product_id": best["product_id"], "size": lots, "balance": balance,
                "fill_price": result.average_fill_price, "mark_price": best["mark_price"],
            }},
        )
        return result.average_fill_price, best["symbol"], lots

    async def open_option_by_balance_fraction(
        self, signal_dir: int, target_premium: float, balance_fraction: float,
        margin_asset: str | None = None,
    ) -> tuple[float | None, str | None, int]:
        """Like :meth:`open_option_by_premium`, but the lot count is computed
        from a FRACTION of current available balance instead of the static
        ``settings.option_contracts`` -- e.g. balance_fraction=0.10 spends up
        to 10% of the account's available balance on this entry's premium.

        Selects the contract via :meth:`select_by_premium` (real-time
        mark_price), then sizes and places via
        :meth:`_open_by_balance_fraction_from_candidate`. If lots computes
        to 0 (balance too small for even 1 lot), the trade is SKIPPED
        entirely rather than forcing a minimum -- the whole point of
        balance-based sizing is never risking more than the fraction allows.
        """
        if self._product_id is not None:
            log.warning(
                "open_option_by_balance_fraction called while position already tracked — skipping",
                extra={"extra": {"existing_product_id": self._product_id}},
            )
            return None, None, 0

        best = await self.select_by_premium(signal_dir, target_premium)
        if best is None:
            return None, None, 0
        return await self._open_by_balance_fraction_from_candidate(
            best, signal_dir, balance_fraction, margin_asset
        )

    async def select_by_trade_price(
        self, signal_dir: int, target_premium: float,
        max_candidates: int = 8, max_age_sec: int = 120,
    ) -> dict | None:
        """Like :meth:`select_by_premium`, but prefers each candidate's most
        recent HISTORICAL TRADE-PRICE candle (the same data source the
        backtest scripts use) over the live mark_price, so live strike
        selection aligns with what a backtest would predict -- falling back
        to that candidate's mark_price if its most recent candle is missing
        or older than ``max_age_sec`` (an illiquid contract that hasn't
        traded recently would otherwise be picked off a stale price).

        Only checks the ``max_candidates`` strikes closest to
        target_premium BY MARK PRICE first (one cheap bulk chain fetch),
        then does ONE historical-candle fetch per candidate, run
        CONCURRENTLY -- not the whole chain, to keep the added latency this
        introduces bounded (still meaningfully slower than the pure
        mark-price path: several historical-candle round trips instead of
        one bulk chain fetch).
        """
        option_type = self._option_type_for(signal_dir)
        expiry = self._select_expiry()
        underlying = self.underlying

        try:
            chain = await asyncio.to_thread(
                self._rest.get_option_chain, underlying, expiry, option_type
            )
        except Exception as exc:  # noqa: BLE001
            log.error("get_option_chain failed in select_by_trade_price", extra={"extra": {"error": str(exc)}})
            return None

        candidates = [c for c in chain if c.get("mark_price") is not None]
        if not candidates:
            log.warning("No option contracts with mark_price — cannot select by trade price")
            return None

        candidates.sort(key=lambda c: abs(c["mark_price"] - target_premium))
        shortlist = candidates[:max_candidates]
        now = int(time.time())

        async def _trade_price(c: dict) -> float:
            try:
                hist = await asyncio.to_thread(
                    self._rest.get_candles, c["symbol"], "1m", now - max_age_sec, now
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("get_candles failed in select_by_trade_price — falling back to mark_price",
                           extra={"extra": {"symbol": c["symbol"], "error": str(exc)}})
                return c["mark_price"]
            if not hist:
                return c["mark_price"]   # no recent trade -- stale, fall back
            latest = hist[-1]
            if now - latest.start_time > max_age_sec:
                return c["mark_price"]   # most recent trade too old -- stale, fall back
            return latest.close

        prices = await asyncio.gather(*(_trade_price(c) for c in shortlist))
        best, best_price = min(zip(shortlist, prices), key=lambda cp: abs(cp[1] - target_premium))
        log.info(
            "Selected option by trade price",
            extra={"extra": {
                "symbol": best["symbol"], "trade_price": best_price,
                "mark_price": best["mark_price"], "target_premium": target_premium,
                "strike": best["strike"],
            }},
        )
        return best

    async def open_option_by_trade_price(
        self, signal_dir: int, target_premium: float,
        max_candidates: int = 8, max_age_sec: int = 120,
    ) -> tuple[float | None, str | None]:
        """Like :meth:`open_option_by_premium`, but selects via
        :meth:`select_by_trade_price` instead of :meth:`select_by_premium` --
        lot count still comes from settings.option_contracts (unchanged),
        only the CONTRACT SELECTED differs.
        """
        if self._product_id is not None:
            log.warning(
                "open_option_by_trade_price called while position already tracked — skipping",
                extra={"extra": {"existing_product_id": self._product_id}},
            )
            return None, None

        best = await self.select_by_trade_price(signal_dir, target_premium, max_candidates, max_age_sec)
        if best is None:
            return None, None
        option_type = self._option_type_for(signal_dir)
        open_side = Side.BUY if self.is_buy_side else Side.SELL

        await self._check_balance()
        if not self.is_buy_side:
            await self._maybe_set_leverage(best["product_id"])

        size = self._settings.option_contracts
        result = await asyncio.to_thread(
            self._rest.place_market_order, best["product_id"], size, open_side
        )

        self._product_id = best["product_id"]
        self._size = size
        self._option_type = option_type
        self._symbol = best["symbol"]
        self._strike = best["strike"]

        log.info(
            f"Option {open_side.value.upper()} (by trade price) placed",
            extra={"extra": {
                "product_id": best["product_id"], "size": size,
                "fill_price": result.average_fill_price, "mark_price": best["mark_price"],
            }},
        )
        return result.average_fill_price, best["symbol"]

    async def open_option_by_trade_price_and_balance_fraction(
        self, signal_dir: int, target_premium: float, balance_fraction: float,
        margin_asset: str | None = None, max_candidates: int = 8, max_age_sec: int = 120,
    ) -> tuple[float | None, str | None, int]:
        """Combines both: selects via :meth:`select_by_trade_price` (aligns
        the picked STRIKE with what a backtest would predict), then sizes
        and places via :meth:`_open_by_balance_fraction_from_candidate`
        (lots computed from a fraction of current balance, same as
        :meth:`open_option_by_balance_fraction`). Sizing still uses the
        selected candidate's real-time mark_price, not the historical trade
        price used to pick it -- the trade-price preference only affects
        WHICH strike is chosen, not the cost-per-lot math.
        """
        if self._product_id is not None:
            log.warning(
                "open_option_by_trade_price_and_balance_fraction called while position "
                "already tracked — skipping",
                extra={"extra": {"existing_product_id": self._product_id}},
            )
            return None, None, 0

        best = await self.select_by_trade_price(signal_dir, target_premium, max_candidates, max_age_sec)
        if best is None:
            return None, None, 0
        return await self._open_by_balance_fraction_from_candidate(
            best, signal_dir, balance_fraction, margin_asset
        )

    async def open_option(self, signal_dir: int, btc_price: float) -> float | None:
        """Open a short option position from the strategy signal direction.

        ``signal_dir``: ``SignalDir.LONG`` (+1) -> sell PUT; ``SignalDir.SHORT``
        (-1) -> sell CALL. ``btc_price``: close of the just-closed BTC candle used
        for the ATM reference. Returns the average fill price (or ``None``).

        State is recorded ONLY after the SELL is accepted, so a failure before the
        fill leaves us cleanly flat. Raises :class:`OptionsMarginError` if the
        balance pre-check fails, or :class:`DeltaRestError` if the contract cannot
        be resolved — both are handled by the caller without crashing the engine.
        """
        if self._product_id is not None:
            log.warning(
                "open_option called while a position is already tracked — skipping",
                extra={"extra": {"existing_product_id": self._product_id}},
            )
            return None

        option_type = self._option_type_for(signal_dir)
        target_strike = self._calc_strike(btc_price, option_type)
        expiry = self._select_expiry()
        underlying = self.underlying
        open_side = Side.BUY if self.is_buy_side else Side.SELL

        log.info(
            "Options entry",
            extra={
                "extra": {
                    "signal": "BUY" if signal_dir == SignalDir.LONG else "SELL",
                    "side": open_side.value,
                    "option_type": option_type.value,
                    "target_strike": target_strike,
                    "expiry": expiry.isoformat(),
                    "underlying": underlying,
                }
            },
        )

        # Margin pre-check (best-effort balance floor; the exchange is the final authority).
        await self._check_balance()

        product_id, strike, symbol = await self._select_contract(
            underlying, expiry, target_strike, option_type
        )
        if not self.is_buy_side:
            await self._maybe_set_leverage(product_id)

        size = self._settings.option_contracts
        result = await asyncio.to_thread(
            self._rest.place_market_order, product_id, size, open_side
        )

        # Record state only AFTER the order has been accepted by the exchange.
        self._product_id = product_id
        self._size = size
        self._option_type = option_type
        self._symbol = symbol
        self._strike = strike

        log.info(
            f"Option {open_side.value.upper()} order placed",
            extra={
                "extra": {
                    "product_id": product_id,
                    "size": size,
                    "fill_price": result.average_fill_price,
                    "order_id": result.order_id,
                }
            },
        )
        return result.average_fill_price

    async def close_option(self) -> float | None:
        """Close (reduce-only) the tracked option position -- BUY it back if we're
        short (sell side), or SELL it if we're long (buy side).

        Returns the average fill price (or ``None`` if nothing was tracked). State
        is cleared ONLY after the close is accepted, so a failure leaves the
        position tracked for a retry rather than orphaning it.
        """
        if self._product_id is None:
            log.warning("close_option called but no option position is tracked — skipping")
            return None

        product_id = self._product_id
        size = self._size
        close_side = Side.SELL if self.is_buy_side else Side.BUY

        log.info("Options exit", extra={"extra": {"product_id": product_id, "size": size}})

        try:
            result = await asyncio.to_thread(
                self._rest.place_market_order, product_id, size, close_side, True  # reduce_only=True
            )
        except DeltaRestError as exc:
            # Position is already gone on the exchange (manual close, expiry, liquidation):
            # stop tracking it, otherwise the leg stays "open" forever and blocks new entries.
            if "no_position_for_reduce_only" not in str(exc):
                raise
            log.warning("Options exit: position already gone on exchange — clearing tracked leg",
                        extra={"extra": {"product_id": product_id, "size": size}})
            self._release_claim(self._symbol)
            self._product_id = None
            self._size = 0
            self._option_type = None
            return None

        # Clear state only AFTER the close has been accepted.
        self._release_claim(self._symbol)
        self._product_id = None
        self._size = 0
        self._option_type = None

        log.info(
            f"Option {close_side.value.upper()} (close) order placed",
            extra={
                "extra": {
                    "product_id": product_id,
                    "size": size,
                    "fill_price": result.average_fill_price,
                    "order_id": result.order_id,
                }
            },
        )
        return result.average_fill_price

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    async def _select_contract(
        self, underlying: str, expiry: date, target_strike: int, option_type: OptionType
    ) -> tuple[int, float, str]:
        """Pick the best (nearest-to-target) LISTED option contract.

        Queries the live chain and snaps to the listed strike closest to
        ``target_strike`` (= price ± offset). This works for any strike grid
        (100/200/250/1000) and never builds an unlisted symbol. Falls back to
        direct symbol resolution if the chain query returns nothing.

        Returns ``(product_id, chosen_strike, symbol)``.
        """
        try:
            chain = await asyncio.to_thread(
                self._rest.get_option_chain, underlying, expiry, option_type
            )
        except DeltaRestError as exc:
            log.warning(
                "Option chain query failed — falling back to direct symbol resolution",
                extra={"extra": {"error": str(exc)}},
            )
            chain = []

        if chain:
            best = min(chain, key=lambda c: abs(c["strike"] - target_strike))
            log.info(
                "Selected option contract from chain",
                extra={
                    "extra": {
                        "symbol": best["symbol"],
                        "strike": best["strike"],
                        "target": target_strike,
                        "mark_price": best["mark_price"],
                        "chain_size": len(chain),
                    }
                },
            )
            return best["product_id"], best["strike"], best["symbol"]

        # Fallback: build the symbol directly with the rounded target strike.
        log.warning(
            "Option chain empty — resolving target strike directly",
            extra={"extra": {"target_strike": target_strike, "expiry": expiry.isoformat()}},
        )
        product_id = await asyncio.to_thread(
            self._rest.resolve_option_product_id, underlying, expiry, target_strike, option_type
        )
        symbol = f"{option_type.value}-{underlying}-{target_strike}-{expiry.strftime('%d%m%y')}"
        return product_id, float(target_strike), symbol

    async def _maybe_set_leverage(self, product_id: int) -> None:
        """Best-effort: set the configured leverage on the option product before
        selling. A failure is logged but NEVER blocks the trade (the order then
        uses the exchange's current/default margin). No-op when option_leverage<=0."""
        lev = self._settings.option_leverage
        if lev <= 0:
            self.last_leverage_ok = None
            return
        try:
            await asyncio.to_thread(self._rest.set_leverage, product_id, lev)
            log.info("Set option leverage", extra={"extra": {"product_id": product_id, "leverage": lev}})
            self.last_leverage_ok = True
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "set_leverage failed — proceeding at exchange default margin",
                extra={"extra": {"error": str(exc), "product_id": product_id, "leverage": lev}},
            )
            self.last_leverage_ok = False

    async def _check_balance(self) -> None:
        """Best-effort margin gate: skip the sell if available balance is below the
        configured floor. The exchange's own margin check remains the authority."""
        floor = self._settings.option_min_available_balance
        if floor <= 0:
            return
        avail = await asyncio.to_thread(
            self._rest.get_available_balance, self._settings.option_margin_asset or None
        )
        if avail < floor:
            raise OptionsMarginError(
                f"Available balance {avail} below required floor {floor} — skipping option sell"
            )
        log.debug("Margin pre-check passed", extra={"extra": {"available": avail, "floor": floor}})

    def _select_expiry(self) -> date:
        """Return the nearest daily expiry date in IST.

        If the current IST hour is at/past ``option_expiry_cutoff_hour``, use
        tomorrow to avoid entering a position that expires today (Delta options
        settle at 17:30 IST / 12:00 UTC).
        """
        now_ist = datetime.now(tz=_IST)
        if now_ist.hour >= self._settings.option_expiry_cutoff_hour:
            return (now_ist + timedelta(days=1)).date()
        return now_ist.date()

    def _calc_strike(self, btc_price: float, option_type: OptionType) -> int:
        """Compute the TARGET strike (the bot then snaps to the nearest listed one).

        PUT (sold on a BUY signal):  strike = price + offset  (ITM put)
        CALL (sold on a SELL signal): strike = price - offset  (ITM call)

        Rounded to ``option_strike_interval`` for a tidy target; the actual traded
        strike is the nearest LISTED strike chosen by :meth:`_select_contract`, so
        the interval is only a hint, not a hard requirement.
        """
        interval = self._settings.option_strike_interval
        offset = self._settings.option_offset
        raw = btc_price + offset if option_type == OptionType.PUT else btc_price - offset
        return int(round(raw / interval) * interval)


class PaperExecutor(OptionsExecutor):
    """Shadow (paper) executor: selects REAL contracts and reads REAL marks for
    realistic premiums, but NEVER places an order. Used by the paper-mode
    shadow bot so its Telegram signals mirror the model without any exchange
    risk. Cannot trade by construction -- it never calls place_market_order."""

    async def open_option_by_premium(
        self, signal_dir: int, target_premium: float
    ) -> tuple[float | None, str | None]:
        if self._product_id is not None:
            return None, None
        best = await self.select_by_premium(signal_dir, target_premium)
        if best is None:
            return None, None
        # Track it, but place NO order -- the "fill" is the current mark price.
        self._product_id = best["product_id"]
        self._size = self._settings.option_contracts
        self._option_type = self._option_type_for(signal_dir)
        self._symbol = best["symbol"]
        self._strike = best["strike"]
        log.info("PAPER open (no order)", extra={"extra": {
            "symbol": best["symbol"], "mark": best["mark_price"], "side": self._settings.option_side}})
        return best["mark_price"], best["symbol"]

    async def open_option(self, signal_dir: int, btc_price: float) -> float | None:
        raise NotImplementedError("paper mode uses open_option_by_premium")

    async def close_option(self) -> float | None:
        if self._product_id is None:
            return None
        symbol = self._symbol
        fill = None
        try:
            fill = await asyncio.to_thread(self._rest.get_mark_price, symbol)
        except Exception as exc:  # noqa: BLE001 — paper close is best-effort
            log.warning("PAPER close: mark fetch failed", extra={"extra": {"error": str(exc)}})
        self._product_id = None
        self._size = 0
        self._option_type = None
        log.info("PAPER close (no order)", extra={"extra": {"symbol": symbol, "mark": fill}})
        return fill

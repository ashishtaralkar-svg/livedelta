"""Configuration via environment variables (``DELTA_`` prefix) and ``.env``."""

from __future__ import annotations

from typing import Literal

from pydantic import SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Base URLs keyed by (region, testnet).
_REST_URLS: dict[tuple[str, bool], str] = {
    ("india", False): "https://api.india.delta.exchange",
    ("india", True): "https://cdn-ind.testnet.deltaex.org",
    ("global", False): "https://api.delta.exchange",
    ("global", True): "https://testnet-api.delta.exchange",
}

_WS_URLS: dict[tuple[str, bool], str] = {
    ("india", False): "wss://socket.india.delta.exchange",
    ("india", True): "wss://socket-ind.testnet.deltaex.org",
    ("global", False): "wss://socket.delta.exchange",
    ("global", True): "wss://testnet-api.delta.exchange",
}


class Settings(BaseSettings):
    """Runtime configuration. All fields overridable via ``DELTA_*`` env vars."""

    model_config = SettingsConfigDict(
        env_prefix="DELTA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Credentials ---
    api_key: SecretStr = SecretStr("")
    api_secret: SecretStr = SecretStr("")

    # --- Exchange / market ---
    testnet: bool = True
    region: Literal["india", "global"] = "india"
    symbol: str = "BTCUSD"
    product_id: int | None = None  # resolved at startup if unset

    # --- Strategy / sizing ---
    contracts: int = 1  # 0.001 BTC == 1 contract (contract_value 0.001)
    leverage: int = 10
    atr_period: int = 10
    # Supertrend ATR multiplier. HeikinAshi's validated value is 2.0 (beat 3.0 on
    # both 1mo +10% and 4mo +18% backtests). RevBreak-Sell pins its own value via
    # DELTA_ST_MULTIPLIER=3.0 in .env.revbreak so it is unaffected by this default.
    st_multiplier: float = 2.0
    ema_length: int = 50  # 50-EMA of high and of low (entry filters); also HeikinAshi's trend/trail EMA
    ema200_length: int = 200  # HeikinAshi's EMA200 trend filter
    # HeikinAshi's session-open directional gate. False validated to beat True
    # (+34% 1mo, +29% 4mo backtests) -- the Supertrend + chained EMA50>EMA200
    # filters already enforce trend alignment, making this gate mostly redundant.
    session_gate: bool = True
    use_close: bool = True  # compare bar close (False = high/low) against the levels
    resolution: str = "1m"
    warmup_candles: int = 200
    warmup_days: int = 3  # also pull at least this many days so prev-day levels exist

    # --- Custom day boundary (previous-day open/close) & forced square-off ---
    day_tz: str = "Asia/Kolkata"
    day_start_hour: int = 5  # a new custom "day" begins at 05:30 in day_tz
    day_start_minute: int = 30
    square_off_hour: int = 17  # force-exit any open position at 17:25 in day_tz
    square_off_minute: int = 25
    # Entries resume at this IST time (after the 17:30 options settlement). Between
    # the square-off and this time the bot stays flat (the settlement window).
    entry_resume_hour: int = 17
    entry_resume_minute: int = 30
    # Day-of-week entry filter: comma-separated IST day names whose NEW entries are
    # blocked (exits still run). e.g. "Sat" or "Sat,Sun". Empty = trade every day.
    skip_weekdays: str = ""

    # --- Notifications ---
    telegram_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    # Prefixes every Telegram message with "[label]" -- lets one chat receive
    # signals from multiple bots (e.g. RevBreak-Sell + HeikinAshi) without
    # ambiguity about which strategy sent it. Empty = no prefix (unchanged format).
    bot_label: str = ""

    # --- Options execution mode ---
    options_mode: bool = False  # True = trade C/P (call/put) options instead of futures
    option_offset: int = 400  # points from current price for strike (e.g. 400 ITM)
    option_contracts: int = 1  # number of option lots to sell
    option_strike_interval: int = 200  # fallback rounding only; primary path snaps to nearest listed strike
    option_expiry_cutoff_hour: int = 17  # IST hour; if past this, use next-day expiry
    option_min_available_balance: float = 0.0  # skip selling if available balance below this (0 = no check)
    option_margin_asset: str | None = None  # wallet asset to check balance for (None = max across wallets)
    # If > 0, set this leverage on the option product right before selling (best-
    # effort; a failure never blocks the trade). 0 = leave the exchange default
    # untouched. NOTE: leverage is a futures concept -- for options Delta's margin
    # is risk-engine-based, so this may be a no-op/rejected; verify on the exchange
    # that margin actually changes. Higher leverage locks less margin but moves the
    # liquidation price much closer (can liquidate before the strategy SL fires).
    option_leverage: int = 0
    # "sell" (default, all current bots): SELL the option, profit on premium decay.
    # "buy": BUY the option instead (bullish signal -> buy CALL, bearish -> buy
    # PUT), profit when the premium RISES; max loss is capped at the premium
    # paid, no margin/leverage concept applies.
    option_side: str = "sell"
    # paper_mode: SHADOW bot -- run the full strategy + Telegram notifications
    # but place NO real orders (PaperExecutor selects real contracts and reads
    # real marks for realistic premiums, but never trades). Reconcile/self-heal
    # are skipped (nothing on the exchange). Pair with intracandle=false to
    # mirror the backtest exactly, and a distinct DELTA_BOT_LABEL (e.g. DCv2-SIM)
    # so its signals are comparable-but-separable from the live bot's.
    paper_mode: bool = False

    # --- Strategy ---
    # "revbreak" (default, RevBreakSellStrategy): prev-day-zone / open-gate
    # reversal-breakout that SELLS a premium-targeted option with a
    # premium-decay TP and BTC-pattern stop.
    # "heikin_ashi" (HeikinAshiStrategy): Supertrend(10,3) + chained EMA50/200
    # trend filter + single-HA-candle pattern -> SELLS a premium-targeted
    # option; ASAP (real-price, not bar-close) fixed-SL / EMA-trail / EOD exits.
    # No profit target.
    # "sar" (SupertrendSarStrategy, SupertrendSarEngine): Supertrend
    # Stop-And-Reverse, single position, sell-mode, TP-roll + evening
    # restart -- see the sar_* settings block below for the full rules.
    strategy: str = "revbreak"

    # RevBreak-specific settings (ignored when strategy="pine")
    target_premium: float = 900.0       # target option mark price at entry
    take_profit_pct: float = 70.0       # option TP: exit when premium falls by this %
    revbreak_gate: str = "open"         # "open" = vs today's 05:30 open; "zone" = prev-day O/C zone
    revbreak_st_filter: bool = True     # require Supertrend aligned to enter
    revbreak_reentry_block: bool = True  # block same-dir re-entry after a TP until an ST flip
    revbreak_tp_poll_seconds: float = 15.0  # how often to poll the option mark for the TP (0 = only at 5m close)
    revbreak_max_sl_distance: float = 0.0  # skip trades where BTC SL is > this many points from entry (0 = no limit)
    # Percentage-of-price SL band for REAL execution (adapts to BTC price). When
    # max_sl_pct > 0 this band takes precedence over the fixed max_sl_distance:
    # a trade whose BTC SL distance is < min_sl_pct or > max_sl_pct of the entry
    # price is out-of-band (paper-traded if enabled, else skipped). E.g. 0.25 / 0.75.
    revbreak_min_sl_pct: float = 0.0  # floor: skip/paper trades with SL closer than this % of price
    revbreak_max_sl_pct: float = 0.0  # ceiling: skip/paper trades with SL wider than this % of price
    revbreak_paper_trade_wide_sl: bool = False  # paper-trade out-of-band SL trades instead of real; monitor only
    # ASAP intracandle entry/SL (fires mid-bar instead of waiting for the 5m
    # close). The backtest only ever evaluates signals at closed-candle
    # boundaries, so this path is NOT modeled there. Live analysis (2026-07 order
    # history vs backtest, same window) found every trade held <10 minutes was a
    # whipsaw loser (0% win, -$85 gross) coming from this path, while the
    # candle-close-matched trades performed in line with the backtest (31% win,
    # +$53 gross). Default OFF so live behavior matches the validated backtest.
    revbreak_intracandle_enabled: bool = False

    # --- Dchannel-specific settings (ignored unless strategy="dchannel") ---
    # DchannelStrategy on 5m synthetic Heikin Ashi: Williams %R + Donchian-touch
    # + open==low/high confirm + EMA(200) trend filter. Best backtest (5m, WR OFF,
    # EMA200, sell 1000 prem, 70% premium-decay TP): +$546 / 6mo at 10 lots.
    dchannel_dc_period: int = 20
    dchannel_wr_period: int = 14
    dchannel_wr_level: float = 80.0
    dchannel_ema_length: int = 200
    dchannel_ma_length: int = 0        # 0 = price-vs-EMA filter; >0 = EMA-vs-SMA(this) cross
    dchannel_wr_enabled: bool = False  # False (best backtest): no %R gate, hunt on every DC touch
    # Signal-range anchor: "ratchet" (legacy) or "highest_touch" (anchor at the
    # most-extreme DC-band-touching candle, full-span hi/lo, no reset).
    dchannel_anchor_mode: str = "ratchet"
    # The DC-band-touching (anchor) candle must itself close on the right side of
    # the EMA: DC-upper touch closes BELOW (bear), DC-lower touch ABOVE (bull).
    dchannel_touch_ema_filter: bool = False
    # ASAP intracandle entry: open the option the instant REAL price breaks the
    # signal-range trigger, instead of waiting for the 5m close (matches the
    # backtest's trigger-price fill). Entry only; SL/TP still on close/poll.
    dchannel_intracandle_enabled: bool = False
    dchannel_tp_poll_seconds: float = 15.0  # poll option mark for the premium-decay TP (0 = only at 5m close)

    # DCv2 (strategy=dcv2): 5m Donchian(20) + open==low/high on HA, EMA(50)/EMA(200)
    # STATE-based hunt gate, fixed signal-range SL, EMA-reversal + two-stage TRAIL
    # exits; option SELL with a 70% premium-decay TP, 17:25 daily square-off and a
    # 17:30 same-direction rollover, and a Friday-flat before the weekend. Best
    # backtest (5m, 25 lots, fri-flat, 70% TP): +$1,056 net / 6mo.
    dcv2_dc_period: int = 20
    dcv2_ema_trend_length: int = 50
    dcv2_ema_long_length: int = 200
    # Optional SECOND EMA trend filter, on top of the existing EMA(50)/(200)
    # logic: a BUY entry requires EMA(filter_fast) > EMA(filter_slow), a SELL
    # requires EMA(filter_fast) < EMA(filter_slow) (both on HA close). e.g.
    # 150/600. 0/0 (default) = filter OFF, existing behavior unchanged. When on,
    # the strategy needs filter_slow bars of warmup before it will trade.
    dcv2_ema_filter_fast: int = 0
    dcv2_ema_filter_slow: int = 0
    # ASAP intracandle ENTRY + SL: open the instant REAL price breaks the trigger,
    # buy back the instant it touches the fixed range SL (TRAIL/EMA-reversal stay
    # closed-bar). False = strictly closed-bar (exactly matches the backtest).
    dcv2_intracandle_enabled: bool = True
    dcv2_tp_poll_seconds: float = 15.0   # poll option mark for the 70% decay TP (0 = only at 5m close)
    dcv2_weekend_flat: bool = True       # flatten the whole trade at Friday's 17:25 (no weekend carry)
    dcv2_rollover_enabled: bool = True   # re-sell a fresh option at 17:30 while the trade is still open
    # Remove the 17:25-17:30 settlement gap: close AND immediately re-sell the
    # still-open directional trade's option in the SAME 17:25 event (no 5-minute
    # wait), and let the strategy's own hunt/pending machinery run through that
    # window too (matches the backtest's --continuous-roll, validated +14-51%
    # over the gapped version). False (default) = today's live behavior unchanged.
    dcv2_continuous_roll: bool = False
    # A setup that fully arms (pending, waiting for its trigger) is NOT cleared
    # by an EMA flip in the meantime -- only in-progress range-forming state
    # resets on a flip. On: re-verify EMA(trend)-vs-EMA(long) still agrees
    # with the trade direction AT THE TRIGGER MOMENT itself -- both the
    # closed-bar trigger AND the ASAP intracandle trigger (what live uses by
    # default via dcv2_intracandle_enabled); disagreeing consumes the setup
    # untraded. Backtested +5.0% net over 3mo on the live config (269 vs 275
    # legs, $930.07 vs $886.16) via the closed-bar path only -- the backtest
    # doesn't simulate intracandle fills, so real live improvement may differ.
    # False (default) = today's live behavior unchanged.
    dcv2_require_ema_direction_at_trigger: bool = False
    # Drop an armed setup when EMA(trend) crosses EMA(long), so it can't fire against
    # the new trend. Off by default (backtest-verify before enabling).
    dcv2_clear_pending_on_trend_flip: bool = False
    # No new entries on the evening before a skip day (Friday after the 17:25 weekend
    # flat) -> nothing is opened into the weekend. Off by default.
    dcv2_no_entry_friday_evening: bool = False
    # ATM BUY leg in sync with the sold leg (backtest --combo-buy --combo-buy-atm):
    # BUY signal -> also BUY the ATM CALL, SELL signal -> BUY the ATM PUT, same expiry.
    # Opened right after every sell fill (entry + rollover) and closed on EVERY exit
    # of the sold leg (TP / SL / TRAIL / EMA_CROSS / EOD / WEEKEND). Lot count of the
    # ATM leg; 0 (default) = off. Never used in paper mode.
    dcv2_atm_buy_lots: int = 0
    # Log a full strategy-state snapshot (HA/EMA/Donchian/touched/pending/pos)
    # on EVERY closed 5m candle -- diagnostic only, ~288 lines/day. Lets a
    # missed/unexpected signal be reconstructed minute-by-minute from the live
    # bot's own data instead of REST history. Off by default (verbose).
    dcv2_debug_state: bool = False

    # Ema21Breakdown (strategy="ema21"): EMA(21) anchor -> wait-for-confirmation ->
    # breakout pattern (src/deltabot/strategy/ema21_breakdown.py), executed via
    # option_side="buy" (bullish -> buy CALL, bearish -> buy PUT). The validated
    # live config: 15m candles, target_premium=100, take_profit_pct=300 (rally
    # TP -- shares the global take_profit_pct/target_premium/option_side fields
    # above, same as dcv3), ema_sl=True, entries 12:00-17:00 IST. Best backtest
    # (15m, buy, premium~100, 300% TP, ema_sl, 12-17h window): +$90.69 / 79 legs
    # over 3mo at 25 lots -- the thinnest live track record of any bot in the
    # fleet (never executed a real order); start at 1 lot.
    ema21_ema_len: int = 21
    ema21_max_wait: int = 3
    # BTC-price 2R target -- 0 (default, matches the validated config) disables
    # it entirely; profit comes from take_profit_pct (the rally TP) instead.
    ema21_target_rr: float = 0.0
    ema21_trade_ce: bool = True
    ema21_trade_pe: bool = True
    ema21_trend_filter: bool = False
    ema21_ema200_filter: bool = False
    ema21_ema50_len: int = 50
    ema21_ema200_len: int = 200
    # Dynamic SL: exit the moment a candle CLOSES back through EMA(ema21_ema_len)
    # instead of a fixed anchor-price stop. True = the validated live config.
    ema21_ema_sl: bool = True
    ema21_entry_start_hour: int = 12
    ema21_entry_end_hour: int = 17
    ema21_tp_poll_seconds: float = 15.0   # poll option mark for the rally TP (0 = only at 15m close)
    ema21_debug_state: bool = False       # log a full strategy-state snapshot on every closed 15m candle
    # Balance-based position sizing (added on request): 0 (default) = use the
    # static option_contracts lot count, unchanged behavior. > 0 (e.g. 10.0
    # for 10%) = spend that %% of current available balance on each entry's
    # premium instead -- lots are computed fresh per trade from the real
    # selected contract's mark price (see OptionsExecutor.
    # open_option_by_balance_fraction), NOT from option_contracts. If the
    # computed lot count is 0 (balance too small), the entry is skipped
    # entirely rather than forcing a minimum size.
    ema21_balance_pct: float = 0.0
    # Strike-selection data source (added on request, to align live's picked
    # strike with what the backtest would predict): False (default) = the
    # existing real-time mark_price path (OptionsExecutor.select_by_premium),
    # fastest and always-available. True = prefer each nearby candidate's
    # most recent HISTORICAL TRADE-PRICE candle instead (the same data
    # source backtest scripts use), falling back to mark_price for any
    # candidate whose most recent trade is missing or older than 120s (an
    # illiquid contract that hasn't traded recently). Adds real latency
    # (several historical-candle fetches instead of one bulk chain fetch,
    # even though they run concurrently) -- NEVER tested live. INDEPENDENT
    # of ema21_balance_pct above -- strike SELECTION and lot SIZING are
    # orthogonal; both can be on together (see OptionsExecutor.
    # open_option_by_trade_price_and_balance_fraction).
    ema21_use_trade_price: bool = False

    # SupertrendFixedSl (strategy="supertrend"): Supertrend(10,3) flip timing on
    # real (non-HA) OHLC, a FROZEN stop (read once at the flip, never re-derived
    # from Supertrend's still-updating value), sell-only, NO profit target --
    # the only exits are that frozen SL or the daily square-off. Unlike every
    # other bot, this one holds a CE and a PE leg SIMULTANEOUSLY as independent
    # contracts (see src/deltabot/strategy/supertrend_fixed_sl.py's own
    # docstring) -- the live engine tracks them via two separate
    # OptionsExecutor instances, not the shared option_side/take_profit_pct
    # fields (those are unused here; always sell-mode, no TP setting at all).
    # Best backtest (5m, sell, premium~1400, 25 lots, 1 week): +$65.56/27 legs.
    # Never executed a real order -- treat live results with real caution.
    supertrend_atr_period: int = 10
    supertrend_factor: float = 3.0
    supertrend_gap_start_hour: int = 17
    supertrend_gap_start_minute: int = 25
    supertrend_gap_end_hour: int = 17
    supertrend_gap_end_minute: int = 30
    supertrend_trade_ce: bool = True
    supertrend_trade_pe: bool = True
    supertrend_debug_state: bool = False   # log a full strategy-state snapshot on every closed 5m candle

    # trend_filter (+ trend_flip_exit): EMA(150) vs EMA(600) regime gate on
    # new entries, optionally also force-closing an open leg the instant the
    # regime itself flips (tagged TREND). See supertrend_fixed_sl.py's own
    # docstring. Backtested (5m, premium~1400, 25 lots, 3mo): gate-only
    # +$418.55/196 legs/36.2% win; gate+flip-exit +$396.42/198 legs/35.4% win
    # but the smallest max drawdown of any variant tested (-$91.96 vs -$98.52
    # gate-only vs -$101.01 unfiltered baseline). Off (default) = unchanged
    # (unfiltered) behavior.
    supertrend_trend_filter: bool = False
    supertrend_trend_fast_len: int = 150
    supertrend_trend_slow_len: int = 600
    supertrend_trend_flip_exit: bool = False

    # Range Engulfing Fade (sell-only, intracandle): no tunable params --
    # pattern definition and 1:1 R:R are fixed. Requires DELTA_OPTION_OFFSET=0
    # for pure ATM execution (see range_engulfing_fade_sell_trader.py).
    range_fade_debug_state: bool = False   # log a full strategy-state snapshot on every closed 15m candle

    # SupertrendSar (strategy="sar", src/deltabot/strategy/supertrend_sar.py,
    # engine runs on 1-MINUTE candles -- see core/supertrend_sar_trader.py):
    # Stop-And-Reverse, STRICT SINGLE POSITION (never CE+PE at once, unlike
    # strategy="supertrend"/SupertrendFixedSlEngine -- this one uses ONE
    # OptionsExecutor, same architecture as ema21bot). Always sell-mode
    # (never buys) -- leave DELTA_OPTION_SIDE at its "sell" default, unset
    # here.
    #
    # FINAL/DEPLOYED config ("Original" + weekend blackout): the session's
    # first entry is candle-color based -- the candle that closes at
    # sar_start_hour:sar_start_minute (default 17:35 IST) arms a position
    # by its own color (green->PE, red->CE). SL = Supertrend's value at
    # entry, frozen. Every SL hit reverses immediately with a fresh SL =
    # the running day-low/day-high (widened to sar_min_sl_atr_mult * ATR
    # if that would be tighter).
    #
    # sar_orb_enabled=True switches the first entry to an Opening Range
    # Breakout instead (v7, opt-in): sar_orb_start_hour/minute to
    # sar_orb_end_hour/minute (default 17:30-18:00 IST) is watched as a
    # range, and the first candle at/after the range closes whose high/low
    # breaks it arms the position (broke below -> sell CE, broke above ->
    # sell PE) -- sar_start_hour/minute are then unused. This was the
    # DEFAULT for a while (v7/v8) but real backtest results came back
    # mixed-to-worse vs the candle-color baseline on every window tested
    # (1wk/1mo/3mo), and it also required moving sar_restart_hour/minute
    # later (to 18:05) to avoid colliding with its own range window --
    # both reverted. Kept available, not deleted, in case it's worth
    # re-evaluating later.
    #
    # sar_reset_hour/minute is back at the ORIGINAL 05:30 (NOT 17:30).
    # v8 moved it to 17:30 to fix a real bug: a reversal's day-high/day-low
    # SL could be set by a price spike from early that same morning, hours
    # before the evening session it was actually trading in even started --
    # more theoretically correct. But re-tested head-to-head against 05:30
    # on matched 1wk/1mo/3mo windows, 17:30 came out WORSE every time (more
    # legs, lower win rate -- tighter day-high/low from a fresh reset means
    # more same-session whipsaw reversals): 3mo net $298.94/659 legs/47.6%
    # win (17:30) vs $331.42/492 legs/55.7% win (05:30) at 10 lots. Reverted
    # to 05:30 for that reason -- see supertrend_sar.py's v8/v9 history
    # notes for the full story, including why this is a "less correct but
    # backtests better" tradeoff, not a mistake being undone.
    #
    # sar_weekend_blackout=True (new, on by default): blocks FRESH entries
    # (day's-first-entry / evening-restart, never a same-bar reversal)
    # during Fri 17:35 IST -> Sun 17:35 IST. Backtested as a strict
    # improvement with no downside on every window: 3mo net +$363.25/441
    # legs/58.3% win at 10 lots, vs +$331.42 without it -- this is now
    # folded into the "best validated" figure below.
    #
    # Best validated backtest (1m, candle-color entry at 17:35, TP 70%,
    # min-SL 1.0xATR, evening restart at 17:30, reset at 05:30, weekend
    # blackout on, 10 lots, 3 months): +$363.25 net / 441 legs / 58.3% win
    # ($12.11/lot/mo) -- beats the original 5m/05:35-entry/TP-50% baseline's
    # +$150.22/324 legs/48.8% win ($5.01/lot/mo) by well over 2x per lot per
    # month, and beats the 17:30-reset variant on every window re-tested.
    # Never executed a real order -- start cautious regardless.
    sar_atr_period: int = 10
    sar_factor: float = 3.0
    sar_start_hour: int = 17
    sar_start_minute: int = 35
    # Opening Range Breakout -- opt-in, see the block comment above.
    sar_orb_enabled: bool = False
    sar_orb_start_hour: int = 17
    sar_orb_start_minute: int = 30
    sar_orb_end_hour: int = 18
    sar_orb_end_minute: int = 0
    # Session (not calendar-day) reset -- day-high/day-low and the "first
    # entry already fired" flag all roll over here. Back at the ORIGINAL
    # 05:30 -- see the block comment above for why the more "correct" 17:30
    # was tried and then reverted after re-testing.
    sar_reset_hour: int = 5
    sar_reset_minute: int = 30
    # Weekend blackout: Friday 17:35 IST through Sunday 17:35 IST, blocking
    # only FRESH entries (day's-first-entry / evening-restart) -- a same-bar
    # stop-and-reverse or a TP-roll re-entry is NEVER blocked by this, since
    # both are just managing already-open risk, not opening new exposure
    # (mirrors DELTA_SKIP_WEEKDAYS's own exemption). See the block comment
    # above for the backtest numbers.
    sar_weekend_blackout: bool = True
    # Widen a reversal's day-low/day-high SL to at least this many ATRs from
    # price if it would otherwise be tighter (fixes same-session whipsaw
    # right after a session reset). 0 disables (raw day-extreme SL). Tuned
    # on 5m candles; never independently re-tuned for 1m's much smaller/
    # noisier ATR(10) -- carried forward unchanged because the combination
    # still backtested better, not because 1.0 was re-derived for 1m.
    sar_min_sl_atr_mult: float = 1.0
    # Evening restart: once square-off leaves the strategy flat, resume
    # trading in the SAME direction as whatever was open going into it, at
    # this time instead of waiting for next session's first entry. Default
    # 17:30 (5 min after the usual 17:25 square-off) -- if sar_orb_enabled
    # is turned on, consider moving this to 5 min after sar_orb_end_hour/
    # minute instead, or restart will normally win the race and the ORB
    # range will rarely get a chance to finish building before restart
    # already claimed the day's first entry (see supertrend_sar.py's v7
    # history note).
    sar_restart_hour: int = 17
    sar_restart_minute: int = 30
    # Roll-on-target: an OPTION-level mechanic layered on top of the
    # strategy above, which itself has no profit target of its own -- the
    # strategy never sees this. Once the held premium decays to this pct of
    # what it was sold for, book the profit ("TP") and IMMEDIATELY resell a
    # fresh contract in the SAME direction at target_premium again. 0
    # disables (pure SAR, no rolling). 70% (book profit sooner, on a
    # smaller decay) beat 50% on every window tested against the
    # candle-color-entry predecessor config.
    sar_tp_pct: float = 70.0
    sar_tp_poll_seconds: float = 15.0   # poll option mark for the TP-roll (0 = only at candle close)
    sar_debug_state: bool = False       # log a full strategy-state snapshot on every closed 1m candle

    # Supertrend15mFilterFixedSl (strategy="st15f",
    # src/deltabot/strategy/supertrend_15m_filter_fixed_sl.py, engine runs on
    # 1-MINUTE candles -- see core/supertrend_15m_filter_fixed_sl_trader.py):
    # STRICT SINGLE POSITION (one OptionsExecutor, same architecture as
    # ema21bot/sarbot). Always sell-mode -- leave DELTA_OPTION_SIDE at its
    # "sell" default, unset here.
    #
    # A 1-minute Supertrend(10,3) fires the entry on its own FRESH flip, but
    # ONLY when a 15-minute Supertrend(10,3) already agrees at that exact
    # moment (a LOCKED, bucket-boundary confirmation -- see the strategy's
    # own docstring for why this deliberately diverges from Pine's live-
    # repainting request.security()). SL is FROZEN at the 1-minute
    # Supertrend's own value on the flip candle -- a real BTC price level,
    # not re-derived on later bars -- and does not auto-reverse on a stop-out
    # (unlike strategy="sar"). Runs on REAL (non-HA) candles -- Heikin Ashi
    # was only ever applied to the separate supertrend_flip strategy, never
    # this one.
    #
    # Profit target (st15f_target_pct) is an OPTION-PREMIUM mechanic checked
    # once per closed 1-minute candle (not a continuous poll, to exactly
    # match the validated backtest) -- REDUCTION convention, the OPPOSITE of
    # sar_tp_pct's decay-TO convention: "target 70% reduce price of option
    # means if sold at 100 then target is 30", i.e.
    # target = entry_premium * (1 - st15f_target_pct/100). After a target
    # hit, no new trade until the 15-minute Supertrend itself has its own
    # next fresh flip (handled inside the strategy's own
    # notify_target_hit()) -- no roll/re-sell, just flat.
    #
    # Expiry needed MINUTE precision ("if at 17:26 you should take trade in
    # next day option") that the shared option_expiry_cutoff_hour (hour-only)
    # can't express, so this engine uses a small OptionsExecutor subclass
    # local to core/supertrend_15m_filter_fixed_sl_trader.py that overrides
    # ONLY _select_expiry() with st15f_expiry_cutoff_hour/minute -- no other
    # bot is affected (OptionsExecutor has no shared/singleton state).
    #
    # No daily square-off, no rollover -- neither was described and the
    # validated backtest has neither; a still-open leg just runs until its
    # own SL/target fires, or (live-only, not modeled in the backtest) the
    # exchange's own settlement plus this bot's regular self-heal/reconcile
    # catches an expired contract.
    #
    # Best validated backtest (1m, 15m filter, frozen SL, target 70%, premium
    # ~1400, 25 lots): 1wk +$32.67/38 legs/26.3% win, 1mo +$243.25/150
    # legs/30.0% win, 3mo +$635.26/483 legs/28.8% win -- the most consistent
    # pace (~5.4 legs/day) and win rate across all three windows of any
    # strategy tested this session. Never executed a real order -- treat
    # live results with real caution.
    st15f_atr_period: int = 10
    st15f_factor: float = 3.0
    st15f_atr_period_15m: int = 10
    st15f_factor_15m: float = 3.0
    st15f_expiry_cutoff_hour: int = 17
    st15f_expiry_cutoff_minute: int = 26
    st15f_target_pct: float = 70.0   # REDUCTION convention -- see block comment above. 0 = no target.
    # On-request comparison variant, backtested 2026-09-08: instead of
    # exiting on the premium target, hold whatever's open and force-close it
    # at square_off_hour:square_off_minute IST (the shared field, default
    # 17:25) every day -- pair with st15f_target_pct=0 to fully disable the
    # target. NOT the validated base strategy (neither was ever described)
    # -- backtested statistically a WASH vs target 70% on real candles (1mo
    # $242.36 vs $243.25, 3mo $629.86 vs $635.26 at 25 lots) with MORE
    # variance (fewer, bigger daily-mark swings instead of many small early
    # profit-takes) and capital held longer per trade -- and WORSE on
    # Heikin Ashi candles on every window. Off by default -- the live
    # st15fbot config is unchanged unless this is explicitly turned on.
    st15f_eod_square_off: bool = False
    # On-request compounding variant, added 2026-09-11: instead of a static
    # option_contracts lot size, resize every NEW entry to
    # floor(REAL available balance / st15f_capital_per_lot) lots, capped at
    # st15f_max_lots -- "at every $3 capital take 1 lot" / "once we have $30
    # profit increase lot by 10" (both describe the same $3-per-lot ratio).
    #
    # Daily rollover (DCv2-style): at square_off_hour:square_off_minute IST close the open option and, if the
    # trade is still alive (SL/target not hit) and a new entry is allowed (weekend blackout / skip weekdays),
    # immediately re-sell the SAME direction on the next expiry. The target is re-based on the new fill.
    # Without this a position rides into the 17:30 settlement and is only noticed by self-heal.
    st15f_daily_rollover: bool = False
    # Recomputed FRESH right before every entry attempt (updated 2026-09-17,
    # on request after a real incident): a manual trade outside the bot ate
    # into the account balance mid-day; the balance was then only ever
    # re-checked once daily at the st15f_eod_square_off checkpoint, so the
    # stale snapshot read as near-zero and every qualifying signal for
    # hours afterward was silently SKIPPED instead of attempted. Two fixes:
    # (1) _open_entry() now re-fetches the real balance immediately before
    # every entry, not just once a day (the daily checkpoint still runs
    # too, purely for the log trail); (2) the floor is 1 lot, never 0 -- a
    # qualifying signal is always ATTEMPTED, and the exchange's own margin
    # check (already handled safely, no partial fill/stuck state) is the
    # real, final gate, not this bot's own advance guess. Still requires
    # st15f_eod_square_off=True for the daily checkpoint's own log line
    # (logged as a startup warning if misconfigured).
    #
    # DELIBERATE DIVERGENCE FROM THE BACKTEST SCRIPT'S OWN --start-capital:
    # the backtest has no real account, so it SIMULATES a running capital
    # figure seeded from --start-capital. Live, there's no need to simulate
    # anything -- st15f_capital_per_lot divides the REAL, LIVE available
    # balance (fetched via RestClient.get_available_balance, the same call
    # OptionsExecutor's own margin pre-check uses), which automatically
    # reflects actual deposits/withdrawals/fees/fills. There is no
    # st15f_start_capital setting -- it would be meaningless here.
    #
    # st15f_max_lots (default 100, chosen over 25/50 on request) exists
    # because the raw rule has NO ceiling of its own: a 3-month backtest of
    # this same $3/lot ratio (simulated $30 start, uncapped) reached 3,447
    # lots and a nominal +31,860% return -- a number driven entirely by
    # unconstrained exponential compounding, not evidence the strategy
    # itself is that good. That run also had a genuine 58% single-day
    # drawdown baked into its own equity curve, and modeled zero
    # margin/liquidity/slippage impact at scale (a real account would hit
    # margin or exchange order-size limits long before reaching lot counts
    # like that). st15f_max_lots keeps growth bounded to a size that's
    # merely aggressive rather than certain to eventually blow up -- it is
    # a HARD safety ceiling, not a target to reach.
    st15f_compound_capital: bool = False
    st15f_capital_per_lot: float = 3.0
    st15f_max_lots: int = 100
    # On-request variant, added 2026-09-17: the SL already only ever gets
    # checked once per CLOSED 1-minute candle (this engine has no
    # intracandle/tick path at all). This flag instead changes WHAT that
    # check compares against the frozen level: by default it's the closed
    # candle's high/low (a wick through the level that closes back safe
    # still stops out, since price genuinely traded through it). With this
    # on, only that candle's CLOSE is compared -- a wick through the frozen
    # SL that closes back on the safe side no longer exits; the position
    # only stops out once a 1-minute candle actually CLOSES beyond the
    # level. Off by default -- the live st15fbot config is unchanged unless
    # this is explicitly turned on.
    st15f_sl_on_close_only: bool = False
    st15f_debug_state: bool = False  # log a full strategy-state snapshot on every closed 1m candle

    # --- Daily 9PM IST Short Strangle (strangle9pm) ---
    # New bot, built + backtested 2026-09-17 (scripts/backtest_daily_strangle_9pm.py,
    # 1wk/1mo/3mo all positive, ~62-77% win rate). Pure TIME-based entry, no
    # BTC candle signal -- sells a CALL+PUT strangle once daily, both legs at
    # the listed strike closest to strangle9pm_otm_pct%% OTM from spot.
    # Combined (not per-leg) target/SL: evaluated on the SUM of both legs'
    # current buyback premium against the SUM of both legs' entry premium.
    strangle9pm_entry_hour: int = 21
    strangle9pm_entry_minute: int = 0
    # Next-day fallback square-off if neither the target nor SL has fired by
    # this IST time -- matches the backtest's own "exit next-day 17:00 IST" rule.
    strangle9pm_exit_hour: int = 17
    strangle9pm_exit_minute: int = 0
    strangle9pm_otm_pct: float = 2.0
    strangle9pm_target_pct: float = 70.0   # REDUCTION convention, combined premium.
    strangle9pm_sl_pct: float = 50.0       # RISE convention, combined premium.
    # Trailing SL: when True the SL level is the LOWEST combined premium seen
    # since entry x (1 + sl_pct/100), instead of entry x (1 + sl_pct/100).
    # With sl_pct=100: entry 200 -> SL 400; if combined melts to 100 -> SL 200.
    strangle9pm_sl_trail: bool = False
    # On/off switch for the combined target/SL poll loop -- any value > 0
    # enables it (the actual check interval is now fixed at 60s internally,
    # updated 2026-09-29 to match the backtest's own once-per-closed-1m-
    # candle methodology; this field no longer controls the interval, only
    # whether the loop runs at all). 0 disables it entirely (only the
    # next-day fallback would then ever close a position -- not recommended).
    strangle9pm_poll_seconds: float = 30.0
    # Opt-in dynamic lot sizing (added 2026-09-20, on request): instead of the
    # static option_contracts below, resize EVERY entry to
    # floor(REAL available balance / strangle9pm_capital_per_lot) lots, capped
    # at strangle9pm_max_lots -- "$1 per lot" (user's own ratio). Recomputed
    # FRESH right before every entry attempt (mirrors the st15f fix: never a
    # stale once-a-day snapshot). Floor is 1 lot, never 0 -- a qualifying
    # entry is always ATTEMPTED, the exchange's own margin check is the real,
    # final gate. BOTH legs (CE and PE) get the SAME computed lot count (one
    # balance check up front, before either leg opens) so the strangle never
    # ends up mismatched (e.g. 15 CE / 12 PE) from the CE leg's margin lock
    # shrinking the balance the PE leg would otherwise see.
    strangle9pm_compound_capital: bool = False
    strangle9pm_capital_per_lot: float = 1.0
    # Hard safety ceiling, not a target -- start conservative (matches the
    # 20-lot size this bot was first deployed at) and raise explicitly on
    # request, same discipline as st15f_max_lots's own history in this file.
    strangle9pm_max_lots: int = 20

    # --- Daily 9PM IST LADDERED Short Strangle (strangle9pmladder) ---
    # New bot, built 2026-10-02 (scripts/backtest_daily_strangle_9pm_laddered.py):
    # sells a CALL+PUT pair at EACH OTM%% tier below (default "1,1.5,2" -- 3
    # tiers x 2 legs = 6 legs total), all opened/closed together as ONE
    # combined position, same target/SL/entry/exit-hour convention as the
    # 2-leg strangle9pm bot above. Backtested beating the 2-leg bot at
    # matched TOTAL exposure (+$89.34 vs +$67.43 over 30 days, 60 total lots
    # either way) -- reuses strangle9pm_entry_hour/minute, exit_hour/minute,
    # target_pct, sl_pct, compound_capital, capital_per_lot, max_lots,
    # poll_seconds from above (same values, same meaning -- only the OTM
    # ladder itself is new config surface).
    strangle9pm_laddered_otm_pcts: str = "1,1.5,2"

    # --- 9PM EMA50/EMA200 one-side option sell (emaside9pm) ---
    # scripts/backtest_9pm_ema_side_sell.py --stacked --sl-pct 100: from the 21:00 IST
    # session start, the first closed 5m BTC candle with close > EMA50 > EMA200 sells a
    # PUT, close < EMA50 < EMA200 sells a CALL (strike otm_pct%% from that close, 0 =
    # ATM, next-day expiry). One trade per session; premium TARGET (decay %%) / SL
    # (rise %%); otherwise bought back at exit_hour:minute the next day.
    emaside_entry_hour: int = 21
    emaside_entry_minute: int = 0
    emaside_exit_hour: int = 17
    emaside_exit_minute: int = 0
    emaside_otm_pct: float = 0.0
    emaside_target_pct: float = 70.0
    emaside_sl_pct: float = 100.0
    emaside_fast: int = 50
    emaside_slow: int = 200
    emaside_resolution: str = "5m"

    # --- Weekly short strangle + breakeven hedge (weeklyhedge) ---
    # scripts/backtest_weekly_strangle_breakeven_hedge.py --hedge-offset 2000:
    # every entry weekday (Fri) sell CE+PE ~otm_pct%% away on NEXT Friday's
    # weekly expiry; breakevens = CE strike + combined premium / PE strike -
    # combined premium. A closed 1m BTC candle beyond a breakeven buys ONE
    # hedge on that side (strike = breakeven +/- hedge_offset, same expiry,
    # same lots), held to expiry. Everything closes at exit_hour:minute on
    # expiry Friday. No target / SL.
    weekly_entry_weekday: int = 4
    weekly_entry_hour: int = 21
    weekly_entry_minute: int = 0
    weekly_exit_hour: int = 17
    weekly_exit_minute: int = 25
    weekly_otm_pct: float = 2.0
    weekly_hedge_offset: float = 2000.0
    # "daily": enter EVERY day at entry_hour:minute on the NEXT-DAY expiry (closes 17:25 next day).
    weekly_cycle: str = "weekly"
    # >0: hedge strike is this %% of entry spot beyond the breakeven (overrides weekly_hedge_offset).
    weekly_hedge_offset_pct: float = 0.0

    # Self-heal: how often (seconds) to verify the tracked position still exists on
    # the exchange. If it vanished (closed manually / settled / any external exit),
    # the bot force-flattens and resumes hunting instead of polling a dead position
    # forever and silently refusing to trade. 0 = disabled. Requires two consecutive
    # empty checks so a single flaky fetch can never drop a live position.
    position_verify_seconds: float = 60.0

    # State file for position ownership (prevents reconcile conflict when two bots share one account).
    # Each bot should have a DIFFERENT path. Empty = no state persistence (adopt any short on restart).
    state_file: str = ""
    # Comma-separated state-file paths of OTHER bots sharing this same Delta account. Symbols those bots own
    # are never treated as foreign/untracked and never adopted by this bot (see core/position_state.py).
    # Empty (default) = unchanged behaviour (each bot on its own sub-account).
    sibling_state_files: str = ""
    # Premium band for the sold contract (mark price). Max 0 = off. When on, only contracts with
    # min <= mark <= max are eligible; the one closest to target_premium wins, none eligible -> no trade.
    option_premium_min: float = 0.0
    option_premium_max: float = 0.0
    # Price source for strike selection and take-profit checks of option-SELL bots. False (default) = exchange
    # MARK price. True = last closed 1-minute TRADE candle (the price the backtests use), falling back to mark when
    # the contract has not traded within ~2 minutes. Fills are still real market fills either way.
    option_use_trade_price: bool = False
    # Weekly no-new-entry window (IST), e.g. Friday 17:30 -> Sunday 23:59. Off by default.
    weekend_blackout: bool = False
    weekend_blackout_start: str = "Fri 17:30"
    weekend_blackout_end: str = "Sun 23:59"

    # --- Operational ---
    close_on_shutdown: bool = False
    daily_summary_hour_utc: int = 0
    heartbeat_timeout_s: float = 35.0
    fill_confirm_timeout_s: float = 10.0
    log_level: str = "INFO"

    @property
    def skip_weekday_ints(self) -> frozenset[int]:
        """``skip_weekdays`` parsed to weekday ints (Mon=0 .. Sun=6)."""
        idx = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
        out = {idx[t.strip().lower()[:3]] for t in self.skip_weekdays.replace(";", ",").split(",")
               if t.strip().lower()[:3] in idx}
        return frozenset(out)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rest_base_url(self) -> str:
        return _REST_URLS[(self.region, self.testnet)]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ws_url(self) -> str:
        return _WS_URLS[(self.region, self.testnet)]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_token and self.telegram_chat_id)


def load_settings() -> Settings:
    """Load settings from environment / .env file.

    DELTABOT_ENV_FILE overrides which dotenv file is read; set it to an empty string to read none (used by
    scripts/run_three_bots.py so a stray ./.env cannot leak another bot's settings into its children)."""
    import os
    env_file = os.environ.get("DELTABOT_ENV_FILE")
    if env_file is None:
        return Settings()
    return Settings(_env_file=env_file or None)

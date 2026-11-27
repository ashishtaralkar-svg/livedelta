"""Run the 15m-filter (st15f), DCv2 BTC (dcv2) and TCP (tcp, dc 15) live engines on ONE Delta account.

Each bot is the normal `python -m deltabot.main` process (its own engine, its own DELTA_STATE_FILE), started
side by side from this launcher with the SAME api key/secret. What this script adds:

  * one account file (default .env.account: DELTA_API_KEY / DELTA_API_SECRET / DELTA_REGION / DELTA_SYMBOL /
    Telegram) shared by all three; each bot's own settings come from its usual env file (.env.dcv2, .env.st15f,
    .env.tcp -- copy the *.example files; .env.tcpsell = copy .env.dcv2.example) and the launcher FORCES the keys that must differ per bot
    (DELTA_STRATEGY, DELTA_STATE_FILE, DELTA_BOT_LABEL) and the sharing guard
    (DELTA_SIBLING_STATE_FILES = the other bots' state files, so a bot never calls a sibling's option
    position "untracked" (DCv2 would block all entries) or adopts it (st15f/tcp would manage it).
  * restart-on-crash with back-off, prefixed logs, clean Ctrl+C shutdown.

Run:  python scripts/run_three_bots.py            # real orders, 5 lots each by default
      python scripts/run_three_bots.py --lots dcv2=25,st15f=10,tcp=5
      python scripts/run_three_bots.py --only dcv2,st15f --dry-run

READ BEFORE GOING LIVE (shared account):
  1. NO SAME CONTRACT. Every bot only picks contracts with a mark price in --premium-band (default 1300-1500),
     closest to its target (1400), never one another bot already sells, and claims the pick atomically in
     state/claims/ so two bots firing at once cannot both take it. If nothing eligible is free the entry is
     skipped (the bot logs "No eligible contract"/"claimed by another bot") rather than doubling up.
  1b. NO NEW TRADE Friday 17:30 -> Sunday 23:59 IST (DELTA_WEEKEND_BLACKOUT, forced on for all three). A signal
     inside that window is dropped, not queued. Positions opened before it keep their own exits: DCv2/TCP flatten
     at Friday 17:25 when DELTA_DCV2_WEEKEND_FLAT=true; st15f has no square-off, so an st15f position opened
     before Friday 17:30 can stay open over the weekend (until its SL / target).
  2. TCP runs as strategy "tcpsell" (core/tcp_sell_trader.py): SELL ~1400 premium, -70% target, dc 15 -- the
     backtested vehicle. It is NEW and has never traded live: run it with DELTA_PAPER_MODE=true first.
  3. Margin is shared; one bot's loss reduces what the others can use.
  Test at 1 lot first. Nothing here is deployed by this script's author.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BOTS = {
    "dcv2": {"env_file": ".env.dcv2", "strategy": "dcv2", "label": "DCv2", "state": "state/dcv2_pos.json",
              "extra": {"DELTA_DCV2_DC_PERIOD": "15"}},
    "st15f": {"env_file": ".env.st15f", "strategy": "st15f", "label": "ST15F", "state": "state/st15f_pos.json",
              "extra": {"DELTA_ST15F_DAILY_ROLLOVER": "true", "DELTA_SQUARE_OFF_HOUR": "17", "DELTA_SQUARE_OFF_MINUTE": "26"}},
    "tcp": {"env_file": ".env.tcpsell", "strategy": "tcpsell", "label": "TCP", "state": "state/tcp_pos.json",
            "extra": {"DELTA_DCV2_DC_PERIOD": "15", "DELTA_OPTION_SIDE": "sell", "DELTA_TARGET_PREMIUM": "1400",
                      "DELTA_TAKE_PROFIT_PCT": "70"}},
}
ACCOUNT_KEYS = ("DELTA_API_KEY", "DELTA_API_SECRET", "DELTA_REGION", "DELTA_TESTNET", "DELTA_SYMBOL",
                "DELTA_TELEGRAM_TOKEN", "DELTA_TELEGRAM_CHAT_ID")


def read_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def build_env(name: str, account: dict[str, str], names: list[str], lots: dict[str, str],
              band: tuple[str, str]) -> dict[str, str]:
    b = BOTS[name]
    env = dict(os.environ)
    env.update(read_env(ROOT / b["env_file"]))             # the bot's own settings
    env.update({k: v for k, v in account.items() if k in ACCOUNT_KEYS and v})   # one shared account
    env.update(b["extra"])
    env["DELTA_STRATEGY"] = b["strategy"]
    env["DELTA_STATE_FILE"] = b["state"]
    env["DELTA_BOT_LABEL"] = b["label"]
    env["DELTA_SIBLING_STATE_FILES"] = ",".join(BOTS[o]["state"] for o in names if o != name)
    env["DELTA_OPTION_PREMIUM_MIN"], env["DELTA_OPTION_PREMIUM_MAX"] = band   # only 1300-1500 premium contracts
    env["DELTA_WEEKEND_BLACKOUT"] = "true"                 # no NEW trade Fri 17:30 -> Sun 23:59 IST
    env["DELTA_WEEKEND_BLACKOUT_START"] = "Fri 17:30"
    env["DELTA_WEEKEND_BLACKOUT_END"] = "Sun 23:59"
    if name in lots:
        env["DELTA_OPTION_CONTRACTS"] = lots[name]
    env["DELTABOT_ENV_FILE"] = ""        # never read ./.env (e.g. another bot's keys/settings) in the children
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def pump(name: str, proc: subprocess.Popen) -> None:
    for line in proc.stdout:  # type: ignore[union-attr]
        sys.stdout.write(f"[{name}] {line}")
        sys.stdout.flush()


def supervise(name: str, env: dict[str, str], stop: threading.Event) -> None:
    backoff = 5
    while not stop.is_set():
        started = time.time()
        proc = subprocess.Popen([sys.executable, "-m", "deltabot.main"], cwd=ROOT, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        t = threading.Thread(target=pump, args=(name, proc), daemon=True)
        t.start()
        while proc.poll() is None and not stop.is_set():
            time.sleep(1)
        if stop.is_set():
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
            return
        print(f"[launcher] {name} exited with {proc.returncode}; restarting in {backoff}s", flush=True)
        backoff = 5 if time.time() - started > 300 else min(backoff * 2, 120)
        stop.wait(backoff)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--account-env", default=".env.account")
    p.add_argument("--only", default="dcv2,st15f,tcp", help="comma list of bots to start")
    p.add_argument("--lots", default="dcv2=50,st15f=50,tcp=50", help="per-bot lots (overrides DELTA_OPTION_CONTRACTS)")
    p.add_argument("--premium-band", default="1300-1500", help="eligible premium range for every bot (min-max)")
    p.add_argument("--dry-run", action="store_true", help="print each bot's resolved settings and exit")
    args = p.parse_args()

    names = [n.strip() for n in args.only.split(",") if n.strip()]
    bad = [n for n in names if n not in BOTS]
    if bad:
        raise SystemExit(f"unknown bot(s): {bad}; choose from {list(BOTS)}")
    lots = dict(kv.split("=", 1) for kv in args.lots.split(",") if "=" in kv)
    account = read_env(ROOT / args.account_env)
    if not account.get("DELTA_API_KEY") or not account.get("DELTA_API_SECRET"):
        raise SystemExit(f"{args.account_env} must define DELTA_API_KEY and DELTA_API_SECRET (one shared account)")
    (ROOT / "state").mkdir(exist_ok=True)

    lo, hi = args.premium_band.split("-")
    envs = {n: build_env(n, account, names, lots, (lo, hi)) for n in names}
    for n, e in envs.items():
        if not (ROOT / BOTS[n]["env_file"]).exists():
            print(f"[launcher] WARNING: {BOTS[n]['env_file']} missing -- {n} runs on defaults + overrides only")
    print("[launcher] shared account, bots:", ", ".join(names))
    if "tcp" in names:
        print("[launcher] NOTE: tcpsell is a NEW engine that has never traded live -- paper-test it first "
              "(DELTA_PAPER_MODE=true in .env.tcpsell).")
    for n, e in envs.items():
        keys = ("DELTA_STRATEGY", "DELTA_OPTION_SIDE", "DELTA_TARGET_PREMIUM", "DELTA_OPTION_PREMIUM_MIN", "DELTA_OPTION_PREMIUM_MAX", "DELTA_OPTION_CONTRACTS", "DELTA_DCV2_DC_PERIOD",
                "DELTA_TAKE_PROFIT_PCT", "DELTA_ST15F_TARGET_PCT", "DELTA_SKIP_WEEKDAYS", "DELTA_WEEKEND_BLACKOUT",
                "DELTA_STATE_FILE",
                "DELTA_SIBLING_STATE_FILES")
        print(f"[launcher] {n}: " + "  ".join(f"{k[6:]}={e.get(k, '-')}" for k in keys))
    if args.dry_run:
        return

    print("[launcher] LIVE TRADING -- real orders on the shared account, lots: "
          + ", ".join(f"{n}={envs[n].get('DELTA_OPTION_CONTRACTS', '?')}" for n in names)
          + f"; paper mode: " + ", ".join(f"{n}={envs[n].get('DELTA_PAPER_MODE', 'false')}" for n in names), flush=True)
    time.sleep(5)
    # `docker stop` sends SIGTERM to this process (PID 1): turn it into the same clean shutdown as Ctrl+C, so
    # every bot gets SIGTERM and its own graceful stop instead of being SIGKILLed with the container.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    stop = threading.Event()
    threads = [threading.Thread(target=supervise, args=(n, envs[n], stop), daemon=True) for n in names]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        print("[launcher] stopping all bots ...", flush=True)
        stop.set()
        for t in threads:
            t.join(40)


if __name__ == "__main__":
    main()

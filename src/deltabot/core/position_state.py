"""Lightweight JSON state file — persists the currently-open option position across
container restarts so each bot only reconciles its OWN position.

Each bot is configured with a unique ``DELTA_STATE_FILE`` path (e.g.
``state/pine_pos.json`` vs ``state/revbreak_pos.json``). On startup reconcile
the bot loads this file and adopts only the matching symbol; any other open
short position is ignored (it belongs to the other bot).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from ..logging_setup import get_logger

log = get_logger(__name__)


def save(path: str, **fields: Any) -> bool:
    """Write ``fields`` to the state file at ``path`` (creates parent dirs).
    Returns False if the write failed (e.g. the mounted dir is not writable)."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(fields))
        return True
    except Exception as exc:  # noqa: BLE001
        log.error("Failed to write position state file", extra={"extra": {"path": path, "error": str(exc)}})
        return False


def check_writable(path: str) -> str | None:
    """Probe that the state file's directory accepts writes. Returns an error
    string if not (a root-owned bind mount after a fresh clone is the usual cause)."""
    try:
        d = Path(path).parent
        d.mkdir(parents=True, exist_ok=True)
        probe = d / f".{Path(path).name}.probe"
        probe.write_text("ok")
        probe.unlink()
        return None
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def load(path: str) -> dict | None:
    """Return the saved state dict, or ``None`` if the file is missing/corrupt."""
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def clear(path: str) -> None:
    """Delete the state file (position closed)."""
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to clear position state file", extra={"extra": {"path": path, "error": str(exc)}})


def sibling_symbols(paths_csv: str) -> set[str]:
    """Symbols currently owned by OTHER bots sharing the account, read from their state files
    (``DELTA_SIBLING_STATE_FILES``, comma-separated). Empty / missing files -> empty set."""
    out: set[str] = set()
    for raw in (paths_csv or "").split(","):
        path = raw.strip()
        if not path:
            continue
        st = load(path)
        if st and st.get("symbol"):
            out.add(str(st["symbol"]))
    return out


# --------------------------------------------------------------------------- #
# Symbol claims -- stop two bots on ONE account from selling the same contract.
# A claim is an atomically created file ``<claims_dir>/<symbol>.claim`` holding the owner (its state-file
# path) and a timestamp. It is honoured while the owner's state file still holds that symbol, or for ``ttl``
# seconds (covers the gap between choosing a contract and the state file being written).
# --------------------------------------------------------------------------- #
def _claim_path(claims_dir: str, symbol: str) -> Path:
    return Path(claims_dir) / f"{symbol}.claim"


def _claim_valid(path: Path, ttl: float) -> tuple[bool, str | None]:
    try:
        d = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False, None
    owner = d.get("owner")
    if time.time() - float(d.get("ts", 0)) < ttl:
        return True, owner
    st = load(owner) if owner else None
    symbol = path.name[:-len(".claim")]
    return bool(st and st.get("symbol") == symbol), owner


def claim_symbol(claims_dir: str, symbol: str, owner: str, ttl: float = 180.0) -> bool:
    """Try to claim ``symbol`` for ``owner``. True = ours (new, or already ours); False = another bot has it."""
    path = _claim_path(claims_dir, symbol)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return True   # cannot coordinate -> do not block trading
    payload = json.dumps({"owner": owner, "ts": time.time()})
    for _ in range(2):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                f.write(payload)
            return True
        except FileExistsError:
            valid, cur = _claim_valid(path, ttl)
            if valid and cur != owner:
                return False
            try:
                path.unlink()          # ours (refresh) or stale -> replace
            except FileNotFoundError:
                pass
        except OSError:
            return True
    return False


def release_symbol(claims_dir: str, symbol: str, owner: str) -> None:
    path = _claim_path(claims_dir, symbol)
    try:
        if json.loads(path.read_text()).get("owner") == owner:
            path.unlink()
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass

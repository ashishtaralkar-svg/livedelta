from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from deltabot.core.trading_window import in_weekend_blackout

IST = ZoneInfo("Asia/Kolkata")
ON = SimpleNamespace(weekend_blackout=True, weekend_blackout_start="Fri 17:30", weekend_blackout_end="Sun 23:59")


def at(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=IST)


def test_window_edges():
    # 2026-11-27 is a Friday
    assert not in_weekend_blackout(at(2026, 11, 27, 17, 29), ON)
    assert in_weekend_blackout(at(2026, 11, 27, 17, 30), ON)
    assert in_weekend_blackout(at(2026, 11, 28, 12, 0), ON)      # Saturday
    assert in_weekend_blackout(at(2026, 11, 29, 23, 59), ON)     # Sunday 23:59
    assert not in_weekend_blackout(at(2026, 11, 30, 0, 0), ON)   # Monday 00:00
    assert not in_weekend_blackout(at(2026, 11, 25, 20, 0), ON)  # Wednesday


def test_off_by_default():
    off = SimpleNamespace(weekend_blackout=False, weekend_blackout_start="Fri 17:30", weekend_blackout_end="Sun 23:59")
    assert not in_weekend_blackout(at(2026, 11, 28, 12, 0), off)


def test_load_settings_can_skip_dotenv(tmp_path, monkeypatch):
    from deltabot.config import load_settings
    (tmp_path / ".env").write_text("DELTA_OPTION_LEVERAGE=77\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DELTA_OPTION_LEVERAGE", raising=False)
    monkeypatch.setenv("DELTABOT_ENV_FILE", "")
    assert load_settings().option_leverage != 77
    monkeypatch.delenv("DELTABOT_ENV_FILE")
    assert load_settings().option_leverage == 77

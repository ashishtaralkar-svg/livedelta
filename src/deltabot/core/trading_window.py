"""Weekly no-new-entry window shared by the live engines (off unless DELTA_WEEKEND_BLACKOUT=true).

Default window: Friday 17:30 IST -> Sunday 23:59 IST (inclusive of the whole 23:59 minute). Only NEW entries
and rollovers are blocked; positions already open keep their own SL / target / square-off handling.
"""

from __future__ import annotations

from datetime import datetime

_DAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


def _parse(spec: str) -> int:
    """'Fri 17:30' -> minutes since Monday 00:00."""
    day, hhmm = spec.strip().split()
    h, m = (int(x) for x in hhmm.split(":"))
    return _DAYS[day[:3].lower()] * 1440 + h * 60 + m


def in_weekend_blackout(now: datetime, settings) -> bool:
    if not getattr(settings, "weekend_blackout", False):
        return False
    start = _parse(settings.weekend_blackout_start)
    end = _parse(settings.weekend_blackout_end)
    cur = now.weekday() * 1440 + now.hour * 60 + now.minute
    if start <= end:
        return start <= cur <= end
    return cur >= start or cur <= end       # window wraps past Sunday -> Monday

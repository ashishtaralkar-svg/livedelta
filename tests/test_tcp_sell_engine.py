from deltabot.core.tcp_sell_trader import TCPLiveStrategy, TCPSellEngine  # noqa: F401
from deltabot.enums import PositionState


def test_snapshot_restore_roundtrip():
    s = TCPLiveStrategy(dc_period=15)
    s._in_short, s._sl_level, s._target_level = True, 70000.0, None
    snap = s.position_snapshot()
    s.force_flat()
    assert s.position_state == PositionState.FLAT
    s.restore_position(snap)
    assert s.position_state == PositionState.SHORT and s.sl_level == 70000.0
    s.mark_intracandle_exit()          # no-op, must not raise
    assert s.position_state == PositionState.SHORT


def test_has_all_methods_the_dcv2_engine_calls():
    s = TCPLiveStrategy(dc_period=15)
    for m in ("apply_intracandle_pending", "check_intracandle_sl", "debug_state", "force_flat", "has_pending",
              "mark_intracandle_exit", "position_snapshot", "position_state", "ready", "reset", "restore_position",
              "sl_level", "update"):
        assert hasattr(s, m), m

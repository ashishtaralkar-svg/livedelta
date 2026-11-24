import asyncio
from unittest.mock import MagicMock

from deltabot.config import Settings
from deltabot.core import position_state
from deltabot.core.options_executor import OptionsExecutor
from deltabot.enums import SignalDir


def _settings(tmp, name, siblings, lo=1300, hi=1500):
    return Settings(_env_file=None, api_key="k", api_secret="s", option_premium_min=lo, option_premium_max=hi,
                    state_file=str(tmp / f"{name}.json"),
                    sibling_state_files=",".join(str(tmp / f"{s}.json") for s in siblings))


def _chain(marks):
    return [{"symbol": f"C-BTC-{60000 + i * 200}-250101", "mark_price": m, "product_id": i, "strike": 60000 + i * 200}
            for i, m in enumerate(marks)]


def _exe(settings, marks):
    rest = MagicMock()
    rest.get_option_chain.return_value = _chain(marks)
    return OptionsExecutor(rest, settings)


def test_band_filters_and_picks_closest(tmp_path):
    e = _exe(_settings(tmp_path, "a", ["b"]), [1200, 1290, 1330, 1405, 1520])
    best = asyncio.run(e.select_by_premium(SignalDir.SHORT.value, 1400))
    assert best["mark_price"] == 1405


def test_nothing_in_band_means_no_trade(tmp_path):
    e = _exe(_settings(tmp_path, "a", ["b"]), [900, 1250, 1600])
    assert asyncio.run(e.select_by_premium(SignalDir.SHORT.value, 1400)) is None


def test_sibling_held_symbol_is_skipped(tmp_path):
    a, b = _settings(tmp_path, "a", ["b"]), _settings(tmp_path, "b", ["a"])
    marks = [1395, 1410, 1350]
    first = asyncio.run(_exe(a, marks).select_by_premium(SignalDir.SHORT.value, 1400))
    position_state.save(a.state_file, symbol=first["symbol"])           # bot a now sells it
    second = asyncio.run(_exe(b, marks).select_by_premium(SignalDir.SHORT.value, 1400))
    assert second["symbol"] != first["symbol"] and 1300 <= second["mark_price"] <= 1500


def test_simultaneous_selection_cannot_collide(tmp_path):
    a, b = _settings(tmp_path, "a", ["b"]), _settings(tmp_path, "b", ["a"])
    marks = [1400, 1410]
    one = asyncio.run(_exe(a, marks).select_by_premium(SignalDir.SHORT.value, 1400))
    two = asyncio.run(_exe(b, marks).select_by_premium(SignalDir.SHORT.value, 1400))   # a has no state file yet
    assert one["symbol"] != two["symbol"]


def test_claim_released_when_nothing_opened(tmp_path):
    a = _settings(tmp_path, "a", ["b"])
    e = _exe(a, [1400])
    best = asyncio.run(e.select_by_premium(SignalDir.SHORT.value, 1400))
    e._release_claim(best["symbol"])
    b = _settings(tmp_path, "b", ["a"])
    again = asyncio.run(_exe(b, [1400]).select_by_premium(SignalDir.SHORT.value, 1400))
    assert again["symbol"] == best["symbol"]


def test_default_settings_unchanged(tmp_path):
    s = Settings(_env_file=None, api_key="k", api_secret="s", state_file=str(tmp_path / "x.json"))
    e = _exe(s, [100, 1400, 5000])
    assert asyncio.run(e.select_by_premium(SignalDir.SHORT.value, 1400))["mark_price"] == 1400


def test_failed_order_releases_claim(tmp_path):
    from pathlib import Path
    a = _settings(tmp_path, "a", ["b"])
    e = _exe(a, [1400])
    e._rest.place_market_order.side_effect = RuntimeError("boom")
    e._rest.get_option_positions.return_value = []
    e._check_balance = MagicMock(side_effect=lambda: asyncio.sleep(0))
    e._maybe_set_leverage = MagicMock(side_effect=lambda pid: asyncio.sleep(0))
    try:
        asyncio.run(e.open_option_by_premium(SignalDir.SHORT.value, 1400))
    except RuntimeError:
        pass
    assert not list(Path(tmp_path / "claims").glob("*.claim"))


def test_close_releases_claim(tmp_path):
    from pathlib import Path
    a = _settings(tmp_path, "a", ["b"])
    e = _exe(a, [1400])
    e._rest.place_market_order.return_value = MagicMock(average_fill_price=1400.0, order_id=1)
    e._check_balance = MagicMock(side_effect=lambda: asyncio.sleep(0))
    e._maybe_set_leverage = MagicMock(side_effect=lambda pid: asyncio.sleep(0))
    fill, sym = asyncio.run(e.open_option_by_premium(SignalDir.SHORT.value, 1400))
    assert fill == 1400.0 and list(Path(tmp_path / "claims").glob("*.claim"))
    asyncio.run(e.close_option())
    assert not list(Path(tmp_path / "claims").glob("*.claim"))

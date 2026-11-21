from importlib import util
from pathlib import Path


spec = util.spec_from_file_location("tender_pilot_run", Path(__file__).with_name("run.py"))
pilot = util.module_from_spec(spec)
spec.loader.exec_module(pilot)
D = pilot.D


def test_entry_limit_and_exchange_minima():
    assert pilot.decision("SH603050", D("27.17"), D("25.68"), D("28.27"), False) == ("触发", 300)
    assert pilot.decision("SH603050", D("27.17"), D("25.81"), D("28.27"), False)[1] == 0
    assert pilot.entry_shares("SH688656", D("50")) == 0
    assert pilot.entry_shares("SH688656", D("45")) == 222
    assert pilot.decision("SH603050", D("53"), D("40"), D("60"), False) == ("触发", 100)


def test_allocation_keeps_whole_shares():
    assert pilot.allocation(300) == [262, 263]

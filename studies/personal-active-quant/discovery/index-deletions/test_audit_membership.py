from importlib import util
from pathlib import Path


spec = util.spec_from_file_location('index_deletion_membership', Path(__file__).with_name('audit_membership.py'))
audit_membership = util.module_from_spec(spec)
spec.loader.exec_module(audit_membership)
classify = audit_membership.classify
members = audit_membership.members


def test_touching_and_overlapping_membership_intervals_remain_one_member():
    rows = [("A", "2018-06-01", "2018-06-10"), ("A", "2018-06-10", "2018-06-30")]
    assert members(rows, "2018-06-10") == members(rows, "2018-06-11") == {"A"}


def test_classification_requires_actual_new_membership_and_keeps_overlap():
    assert classify({"A", "B", "C", "D"}, {"A"}, {"A", "B", "C"}, {"C"}, {"B", "C"}) == (
        {"B", "C"}, {"B"}, {"A", "D"},
    )

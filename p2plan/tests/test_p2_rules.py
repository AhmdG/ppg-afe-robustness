import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import p2_rules as R


def test_single_case():
    assert R.classify_case_identity(["c101"] * 120) == R.SINGLE_CASE


def test_confirmed_multi_case_synthetic_structure():
    assert R.classify_case_identity(["c102"] * 97 + ["c103"] * 88) == R.EXCLUDE_MULTIPLE_CASES


def test_ambiguous_case_identity_is_unresolved_not_excluded():
    for bad in (["c1", None], ["c1", ""], ["c1", "case7"], []):
        assert R.classify_case_identity(bad) == R.UNRESOLVED_CASE_IDENTITY


def test_no_pooling_decision_depends_only_on_identifiers():
    # same identifiers, any order -> same class; no label argument exists
    a = ["c1"] * 60 + ["c2"] * 60
    assert R.classify_case_identity(a) == R.classify_case_identity(list(reversed(a)))


def test_multi_case_exclusions_do_not_count_toward_the_five_percent_limit():
    batch = [R.EXCLUDE_MULTIPLE_CASES] * 10 + ["ELIGIBLE"] * 38 + [R.UNRESOLVED_CASE_IDENTITY] * 2
    assert not R.batch_unresolved_stop(batch)                       # 2/50 = 4%
    batch = [R.EXCLUDE_MULTIPLE_CASES] * 10 + ["ELIGIBLE"] * 37 + [R.UNRESOLVED_CASE_IDENTITY] * 3
    assert R.batch_unresolved_stop(batch)                           # 3/50 = 6% > 5%
    assert not R.batch_unresolved_stop([R.EXCLUDE_MULTIPLE_CASES] * 50)

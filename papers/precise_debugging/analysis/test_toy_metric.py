"""toy_metric.py가 보이려는 성질을 확인합니다. 실행: python3 -I -m pytest -q analysis/test_toy_metric.py (또는 파일을 직접 실행)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_metric as t


def ev(name_prefix):
    for k, v in t.cases().items():
        if k.startswith(name_prefix):
            return t.evaluate(t.BUGGY, v)
    raise KeyError(name_prefix)


def test_buggy_fails_gt_passes():
    assert not t.tests_pass(t.BUGGY) and t.tests_pass(t.GT)
    assert len(t.hunks(t.BUGGY, t.GT)) == 2


def test_minimal_fix_is_perfect():
    r = ev("A ")
    assert (r["precision"], r["recall"], r["unit"]) == (1.0, 1.0, 1)


def test_eps_tolerates_adjacent_guard_but_not_separate_guard():
    assert ev("B1")["precision"] == 1.0
    assert abs(ev("B2")["precision"] - 2 / 3) < 1e-9


def test_rewrite_passes_with_recall_one_and_low_precision():
    r = ev("C ")
    assert r["unit"] == 1 and r["recall"] == 1.0 and r["precision"] <= 0.5


def test_equivalent_fix_elsewhere_passes_tests_but_loses_recall():
    r = ev("D ")
    assert r["unit"] == 1 and r["recall"] == 0.5 and r["precision"] == 0.5


def test_under_repair_fails_unit_with_precision_one():
    r = ev("E ")
    assert r["unit"] == 0 and r["precision"] == 1.0 and r["recall"] == 0.5


def test_unrelated_rename_and_hardcode_lower_precision_only():
    for p in ("F ", "G "):
        r = ev(p)
        assert r["unit"] == 1 and r["recall"] == 1.0 and r["precision"] < 0.6


def test_cross_block_refactor_fails_isolated_verification():
    r = ev("H ")
    assert r["unit"] == 1 and r["recall"] == 0.5


def test_credit_cap_scales_with_bug_count():
    # 같은 12줄 재작성이라도 정답 블록이 k개면 신용 상한이 k*(1+eps)로 커진다(정밀도 상한 = min(1, k*(1+eps)/12))
    eps, R = 2, 12
    caps = [min(1.0, k * (1 + eps) / R) for k in (1, 2, 3, 4)]
    assert caps == [0.25, 0.5, 0.75, 1.0]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)

"""Pure helpers of the demo/calibration CLI (no mic or models needed)."""

from voice.demo import suggest_threshold


def test_suggest_threshold_sits_between_the_distributions():
    assert suggest_threshold([0.94, 0.97, 0.999], [0.1, 0.5, 0.7]) == 0.82


def test_suggest_threshold_refuses_a_gap_too_small_for_a_margin():
    # 0.96 vs 0.94 leaves no room for a 0.02 margin on both sides.
    assert suggest_threshold([0.96], [0.94]) is None


def test_suggest_threshold_refuses_overlapping_distributions():
    assert suggest_threshold([0.8, 0.9], [0.85, 0.99]) is None


def test_suggest_threshold_handles_no_negatives():
    assert suggest_threshold([0.9, 0.95], []) == 0.45


def test_suggest_threshold_handles_no_positives():
    assert suggest_threshold([], [0.2]) is None

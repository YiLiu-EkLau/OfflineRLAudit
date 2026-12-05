"""Public reuse contracts and independently calculable operating points."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from score_iql_bench import api, _metrics


def sample():
    return dict(
        scores={"mine": np.array([0.9, 0.7, 0.2, 0.1])},
        is_rare=np.array([True, False, True, False]),
        is_dense=np.array([False, True, False, True]),
        is_corrupt=np.array([False, True, False, False]),
    )


def test_api_import_does_not_load_training_libraries():
    code = (
        "import sys; from score_iql_bench.api import detector_report; "
        "assert not {'torch', 'scipy', 'sklearn'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_report_matches_hand_computed_demo():
    point = api.detector_report(**sample())["mine"]["operating_audit"]
    assert point["budget_frontier"]["0.12"]["rare_clean_fir"] == pytest.approx(0.24)
    assert point["budget_frontier"]["0.12"]["dense_corrupt_recall"] == 0
    assert point["fixed_rare_clean_fir"]["0.10"] == {
        "rare_clean_fir": 0.1, "dense_corrupt_recall": 0.0,
    }


@pytest.mark.parametrize("score", [[], [[1, 2]], [np.nan, 1], [np.inf, 1],
                                   [True, False], [1j, 2j], ["1", "2"]])
def test_invalid_score_vectors_raise_value_error(score):
    with pytest.raises(ValueError, match="score"):
        api.randomized_top_budget(score, 0.5)


@pytest.mark.parametrize("target", [-0.1, 1.1, np.nan, np.inf, True, "0.5", [0.5]])
@pytest.mark.parametrize("function", [api.randomized_fixed_fir, api.randomized_fixed_recall])
def test_fixed_operating_targets_are_not_silently_clipped(function, target):
    with pytest.raises(ValueError, match="target"):
        function([1, 0], [True, False], [False, True], target)


@pytest.mark.parametrize("field,value", [
    ("is_rare", [1, 0, 1, 0]), ("is_corrupt", [True, False]),
    ("is_dense", [[False, True, False, True]]),
])
def test_report_rejects_index_masks_and_misalignment(field, value):
    args = sample()
    args[field] = value
    with pytest.raises(ValueError, match=field):
        api.detector_report(**args)


def test_report_rejects_empty_scores_and_second_score_misalignment():
    args = sample()
    args["scores"] = {}
    with pytest.raises(ValueError, match="nonempty mapping"):
        api.detector_report(**args)
    args["scores"] = {"one": [1, 2, 3, 4], "two": [1, 2]}
    with pytest.raises(ValueError, match="two"):
        api.detector_report(**args)


def test_operating_groups_must_be_nonempty_and_disjoint():
    with pytest.raises(ValueError, match="at least one"):
        api.operating_audit([1, 0], [False, False], [False, True])
    with pytest.raises(ValueError, match="disjoint"):
        api.operating_audit([1, 0], [True, False], [True, True])


@pytest.mark.parametrize("argument", ["budgets", "fir_targets", "recall_targets"])
def test_rounded_keys_cannot_silently_overwrite(argument):
    with pytest.raises(ValueError, match="distinct keys"):
        api.operating_audit([1, 0], [True, False], [False, True], **{argument: [0.121, 0.124]})


def test_all_ties_have_equal_probabilities_and_exact_endpoints():
    score = np.ones(4)
    rare, dense = np.array([True, True, False, False]), np.array([False, False, True, True])
    for target in (0.0, 0.17, 1.0):
        np.testing.assert_allclose(api.randomized_top_budget(score, target), target)
        assert api.randomized_fixed_fir(score, dense, rare, target) == pytest.approx((target, target))
        assert api.randomized_fixed_recall(score, dense, rare, target) == pytest.approx((target, target))
    audit = api.operating_audit(score, rare, dense, budgets=(0, 1),
                                fir_targets=(0, 1), recall_targets=(0, 1))
    assert set(audit["fixed_rare_clean_fir"]) == {"0.00", "1.00"}
    assert audit["largest_tie_fraction"] == 1


def test_fixed_recall_stops_when_target_is_first_reached():
    score = [4, 3, 2, 1, 0]
    positive = np.array([False, True, False, True, False])
    negative = ~positive
    assert api.randomized_fixed_recall(score, positive, negative, 0) == (0, 0)
    assert api.randomized_fixed_recall(score, positive, negative, 0.5) == pytest.approx((0.5, 1 / 3))
    assert api.randomized_fixed_recall(score, positive, negative, 1) == pytest.approx((1, 2 / 3))
    assert _metrics.randomized_fixed_recall(np.array(score), positive, negative, 0.5) == pytest.approx((0.5, 1 / 3))


def test_fixed_fir_includes_free_positives_at_exact_boundary():
    score = [3, 2, 1, 0]
    positive = np.array([True, False, True, False])
    assert api.randomized_fixed_fir(score, positive, ~positive, 0) == (0, 0.5)
    assert api.randomized_fixed_fir(score, positive, ~positive, 0.5) == (0.5, 1)
    assert api.randomized_fixed_fir(score, positive, ~positive, 1) == (1, 1)


def test_fixed_recall_interpolates_a_mixed_boundary_tie():
    positive = np.array([False, True, True, False])
    assert api.randomized_fixed_recall([2, 1, 1, 1], positive, ~positive, 0.25) == (0.25, 0.625)


def test_budget_and_fixed_fir_equal_original_calculations():
    rng = np.random.default_rng(91)
    score = rng.integers(0, 9, size=100)
    rare = np.arange(100) % 3 == 0
    dense = np.arange(100) % 3 == 1
    old = _metrics.operating_audit(score, rare, dense)
    new = api.operating_audit(score, rare, dense)
    for field in ("budget_frontier", "fixed_rare_clean_fir", "unique_score_count", "largest_tie_fraction"):
        assert new[field] == old[field]


def test_permuting_rows_preserves_tie_results():
    score = np.array([2, 1, 1, 1, 0])
    rare = np.array([False, True, False, True, False])
    dense = np.array([True, False, True, False, False])
    permutation = np.array([2, 0, 4, 1, 3])
    first = api.operating_audit(score, rare, dense)
    second = api.operating_audit(score[permutation], rare[permutation], dense[permutation])
    assert first == second


def test_no_matches_report_nan_without_runtime_warnings():
    with np.errstate(all="raise"):
        report = api.matching_balance_report(
            [0, 0.1, 0.9, 1], [True, True, False, False],
            [False, False, True, True], 0.02, covariates={"x": np.ones((4, 2))},
        )
    assert report["matched_pair_n"] == 0
    assert np.isnan(report["covariates_after"]["x"]["mean_abs_smd"])


@pytest.mark.parametrize("kwargs", [
    {"support_score": [0, 1]}, {"support_score": [0, 1, np.nan, 2]},
    {"support_match_mode": "unknown"}, {"support_match_caliper": -0.1},
    {"support_match_caliper": np.nan},
])
def test_invalid_matching_parameters_fail_before_scoring(kwargs):
    with pytest.raises(ValueError):
        api.detector_report(**sample(), **kwargs)


def test_unsigned_scores_do_not_wrap_paired_comparison():
    args = sample()
    args["scores"] = {"mine": np.array([9, 2, 8, 1], dtype=np.uint8)}
    report = api.detector_report(**args, support_score=[0.1, 0.1, 0.2, 0.9], support_match_mode="caliper")
    assert report["mine"]["matched_support_paired_concordance"] == 0


def test_cli_writes_strict_json_and_respects_custom_operating_points(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples" / "audit_scores.py"
    output = tmp_path / "audit.json"
    subprocess.run([sys.executable, str(example), "--demo", "--out", str(output),
                    "--budgets", "0", "1", "--fir-targets", "0.07", "--recall-targets", "0.4"], check=True)
    result = json.loads(output.read_text(), parse_constant=lambda value: pytest.fail(value))
    audit = result["report"]["user_score"]["operating_audit"]
    assert set(audit["budget_frontier"]) == {"0.00", "1.00"}
    assert set(audit["fixed_rare_clean_fir"]) == {"0.07"}
    assert set(audit["fixed_dense_corrupt_recall"]) == {"0.40"}


def test_cli_no_matches_are_json_null_and_invalid_labels_are_explained(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples" / "audit_scores.py"
    args = sample()
    arrays = {key: value for key, value in args.items() if key != "scores"}
    arrays.update(score=args["scores"]["mine"], support_score=np.array([0, 1, 0, 1]))
    source = tmp_path / "scores.npz"
    np.savez(source, **arrays)
    run = subprocess.run([sys.executable, str(example), "--input", str(source)],
                         check=True, text=True, capture_output=True)
    result = json.loads(run.stdout, parse_constant=lambda value: pytest.fail(value))
    assert result["report"]["user_score"]["matched_support_paired_concordance"] is None
    arrays["is_corrupt"] = arrays["is_corrupt"].astype(int)
    np.savez(source, **arrays)
    run = subprocess.run([sys.executable, str(example), "--input", str(source)],
                         text=True, capture_output=True)
    assert run.returncode == 2
    assert "is_corrupt must have boolean dtype" in run.stderr
    assert "Traceback" not in run.stderr

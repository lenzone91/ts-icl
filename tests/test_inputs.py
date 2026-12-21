"""Channel alignment for dictionary inputs with mixed covariate availability."""

import pytest
import torch

from tsicl.inputs import adapt_inputs


@pytest.mark.parametrize("length", [3, 5])
def test_covariates_follow_first_sample_key_order(length):
    samples = [
        {
            "target": torch.zeros(3),
            "past_covariates": {"a": torch.ones(3), "b": torch.zeros(3)},
            "future_covariates": {"a": torch.tensor([2.0])},
        },
        {
            "target": torch.zeros(length),
            "past_covariates": {"b": torch.zeros(length), "a": torch.ones(length)},
            "future_covariates": {"b": torch.tensor([3.0])},
        },
    ]
    _, covars, _ = adapt_inputs(samples, prediction_length=1)
    for row, expected in zip(covars, ([2.0, torch.nan], [torch.nan, 3.0]), strict=True):
        a, b = row.reshape(2, -1)
        assert (a[:-1] == 1).all() and (b[:-1] == 0).all()
        torch.testing.assert_close(torch.stack((a[-1], b[-1])), torch.tensor(expected), equal_nan=True)


@pytest.mark.parametrize(
    "key, size, error",
    [("unknown", 2, "prediction_length"), ("a", 2, "prediction_length")],
)
def test_reject_misaligned_future_covariates(key, size, error):
    sample = {
        "target": torch.zeros(3),
        "past_covariates": {"a": torch.ones(3)},
        "future_covariates": {key: torch.ones(size)},
    }
    with pytest.raises(ValueError, match=error):
        adapt_inputs([sample], prediction_length=1)


def test_disjoint_channel_names_and_missing_segments():
    samples = [
        {"target": torch.zeros(3), "past_covariates": {"x": torch.ones(3)}, "future_covariates": {"y": torch.ones(2)}},
        {"target": torch.zeros(3), "future_covariates": {"x": torch.ones(2)}},
    ]
    _, covars, _ = adapt_inputs(samples, prediction_length=2)
    assert covars.shape == (2, 2, 5, 1)
    assert covars.isfinite().sum(2).squeeze(-1).tolist() == [[3, 2], [2, 0]]


def test_static_covariates_dict_alignment_and_ragged_lists():
    samples = [
        {"target": torch.zeros(3), "static_covariates": {"store": 10.0, "tier": 2.0}},
        {"target": torch.zeros(5), "static_covariates": {"tier": 1.0}},
    ]
    targets, covars, statics, num_var = adapt_inputs(samples, prediction_length=2, return_static=True)
    assert covars is None and num_var == 1
    assert isinstance(targets, list) and isinstance(statics, list)
    assert statics[0].shape == (1, 2) and statics[1].shape == (1, 2)
    torch.testing.assert_close(statics[0][0], torch.tensor([10.0, 2.0]))
    torch.testing.assert_close(statics[1][0], torch.tensor([torch.nan, 1.0]), equal_nan=True)

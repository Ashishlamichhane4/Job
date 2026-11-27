import pytest
import torch

from src.data import generate_dataset


@pytest.mark.parametrize(
    "n, train_fraction, expected_train, expected_val, expected_test",
    [
        (50, 0.58, 29, 7, 14),
        (90, 0.70, 63, 13, 14),
        (100, 0.29, 29, 15, 56),
        (150, 0.82, 123, 22, 5),
        (180, 0.35, 63, 27, 90),
        (300, 0.41, 123, 45, 132),
    ],
)
def test_split_sizes_use_exact_decimal_floor(
    n,
    train_fraction,
    expected_train,
    expected_val,
    expected_test,
):
    # The validation fraction is fixed at 0.15.
    # These cases expose floating-point rounding errors in train-size calculation.

    data = generate_dataset(
        n=n,
        d=8,
        train_fraction=train_fraction,
        val_fraction=0.15,
        seed=42,
    )

    assert len(data.train.indices) == expected_train
    assert len(data.val.indices) == expected_val
    assert len(data.test.indices) == expected_test

    # All samples must appear exactly once across the three splits.
    all_indices = torch.cat(
        [
            data.train.indices,
            data.val.indices,
            data.test.indices,
        ]
    )

    assert len(all_indices) == n
    assert torch.equal(
        torch.sort(all_indices).values,
        torch.arange(n),
    )
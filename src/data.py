
import math
from dataclasses import dataclass
from fractions import Fraction

import torch


@dataclass
class DatasetSplit:
    """A single train, validation, or test dataset split."""

    X: torch.Tensor
    y: torch.Tensor
    noise: torch.Tensor
    indices: torch.Tensor


@dataclass
class SyntheticDataset:
    """Complete synthetic dataset with three splits and true parameters."""

    train: DatasetSplit
    val: DatasetSplit
    test: DatasetSplit
    w_true: torch.Tensor
    b_true: torch.Tensor
    dtype: torch.dtype


def generate_dataset(
    n=5000,
    d=8,
    sigma=2.0,
    seed=42,
    train_fraction=0.70,
    val_fraction=0.15,
    w_true=None,
    b_true=4.5,
    dtype=torch.float64,
):
    """
    Generate a reproducible synthetic linear regression dataset.

    The data follows:

        X ~ Normal(0, 1)
        noise ~ Normal(0, sigma^2)
        y = X @ w_true + b_true + noise

    The dataset is randomly divided into train, validation, and test sets.

    Args:
        n: Number of samples.
        d: Number of features.
        sigma: Standard deviation of the noise.
        seed: Random seed.
        train_fraction: Fraction of samples for training.
        val_fraction: Fraction of samples for validation.
        w_true: True weight vector. Shape must be (d,) or (d, 1).
        b_true: True bias. Must contain one value.
        dtype: Floating-point PyTorch data type.

    Returns:
        SyntheticDataset containing all three splits and true parameters.
    """

    # --------------------------------------------------
    # 1. Validate basic integer inputs
    # --------------------------------------------------

    if isinstance(n, bool) or not isinstance(n, int) or n < 3:
        raise ValueError("n must be an integer greater than or equal to 3.")

    if isinstance(d, bool) or not isinstance(d, int) or d < 1:
        raise ValueError("d must be a positive integer.")

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed <= 2**64 - 1
    ):
        raise ValueError("seed must be an integer between 0 and 2**64 - 1.")

    # --------------------------------------------------
    # 2. Validate sigma
    # --------------------------------------------------

    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise ValueError("sigma must be a number.")

    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and non-negative.")

    # --------------------------------------------------
    # 3. Validate dtype
    # --------------------------------------------------

    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64.")

    # --------------------------------------------------
    # 4. Validate split fractions
    # --------------------------------------------------

    for name, value in [
        ("train_fraction", train_fraction),
        ("val_fraction", val_fraction),
    ]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number.")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    if train_fraction <= 0 or val_fraction <= 0:
        raise ValueError("Split fractions must be positive.")

    if train_fraction + val_fraction >= 1:
        raise ValueError(
            "train_fraction + val_fraction must be less than 1."
        )

    # Use exact decimal arithmetic to avoid floating-point rounding errors.
    train_fraction = Fraction(str(train_fraction))
    val_fraction = Fraction(str(val_fraction))

    train_size = math.floor(n * train_fraction)
    val_size = math.floor(n * val_fraction)
    test_size = n - train_size - val_size

    if min(train_size, val_size, test_size) < 1:
        raise ValueError("Each dataset split must contain at least one sample.")

    # --------------------------------------------------
    # 5. Create true weights
    # --------------------------------------------------

    if w_true is None:

        if d == 8:
            weights = torch.tensor(
                [2.5, -1.8, 0.7, -3.2, 1.4, -0.9, 2.1, -1.3],
                dtype=dtype,
            )
        else:
            weights = torch.tensor(
                [
                    (-1) ** i * (i + 1) / d
                    for i in range(d)
                ],
                dtype=dtype,
            )

    else:
        weights = torch.as_tensor(w_true, dtype=dtype)

        if weights.shape not in ((d,), (d, 1)):
            raise ValueError(
                f"w_true must have shape ({d},) or ({d}, 1)."
            )

        weights = weights.detach().to(device="cpu").clone().reshape(d, 1)

    if w_true is None:
        weights = weights.reshape(d, 1)

    if not torch.isfinite(weights).all():
        raise ValueError("w_true must contain only finite values.")

    # --------------------------------------------------
    # 6. Create true bias
    # --------------------------------------------------

    bias = torch.as_tensor(b_true, dtype=dtype)

    if bias.numel() != 1 or bias.ndim > 2:
        raise ValueError("b_true must contain exactly one value.")

    if bias.ndim == 2 and bias.shape != (1, 1):
        raise ValueError("b_true must be a scalar, (1,), or (1, 1).")

    bias = bias.detach().to(device="cpu").clone().reshape(1, 1)

    if not torch.isfinite(bias).all():
        raise ValueError("b_true must contain a finite value.")

    # --------------------------------------------------
    # 7. Create a local random generator
    # --------------------------------------------------

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    # --------------------------------------------------
    # 8. Generate features and noise
    # --------------------------------------------------

    X = torch.randn(
        n,
        d,
        generator=generator,
        dtype=dtype,
    )

    noise = sigma * torch.randn(
        n,
        1,
        generator=generator,
        dtype=dtype,
    )

    # --------------------------------------------------
    # 9. Generate target values
    # --------------------------------------------------

    y = X @ weights + bias + noise

    # --------------------------------------------------
    # 10. Shuffle and split the dataset
    # --------------------------------------------------

    permutation = torch.randperm(n, generator=generator)

    train_indices = permutation[:train_size]
    val_indices = permutation[train_size:train_size + val_size]
    test_indices = permutation[train_size + val_size:]

    # --------------------------------------------------
    # 11. Create individual dataset splits
    # --------------------------------------------------

    def make_split(split_indices):
        return DatasetSplit(
            X=X[split_indices],
            y=y[split_indices],
            noise=noise[split_indices],
            indices=split_indices.clone(),
        )

    train = make_split(train_indices)
    val = make_split(val_indices)
    test = make_split(test_indices)

    # --------------------------------------------------
    # 12. Return complete dataset
    # --------------------------------------------------

    return SyntheticDataset(
        train=train,
        val=val,
        test=test,
        w_true=weights,
        b_true=bias,
        dtype=dtype,
    )

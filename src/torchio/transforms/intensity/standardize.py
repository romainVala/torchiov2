"""Standardize: subtract mean and divide by standard deviation."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
from einops import rearrange
from torch import Tensor

from ...data.batch import ImagesBatch
from ...data.batch import SubjectsBatch
from ..transform import IntensityTransform


class Standardize(IntensityTransform):
    r"""Subtract mean and divide by standard deviation (z-score).

    $$v_{\text{out}} = \frac{v - \mu}{\sigma}$$

    The statistics $\mu$ and $\sigma$ are computed from the (optionally
    masked) voxels and applied to the entire image.

    Args:
        masking_method: Which voxels to include when computing the
            mean and standard deviation. `None` uses all voxels.
            A `str` is interpreted as a key to a
            [`LabelMap`][torchio.LabelMap] in the subject.
            A callable receives the image tensor and returns a boolean
            mask.
        **kwargs: See [`Transform`][torchio.Transform].

    Examples:
        >>> import torchio as tio
        >>> transform = tio.Standardize()
        >>> # Use only brain voxels for statistics
        >>> transform = tio.Standardize(masking_method="brain")
        >>> # Use voxels above mean
        >>> transform = tio.Standardize(masking_method=lambda x: x > x.mean())
    """

    def __init__(
        self,
        *,
        masking_method: str | Callable[[Tensor], Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.masking_method = masking_method

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Compute the mean and std of each image in each sample.

        Returns:
            Dict mapping image names to `(mean, std)` pairs. In a batch of
            more than one sample, a list with one such dict per sample.
        """
        images = self._get_images(batch)
        per_sample: list[dict[str, tuple[float, float]]] = [
            {} for _ in range(batch.batch_size)
        ]
        for name, img_batch in images.items():
            masks = _get_mask(self.masking_method, img_batch, batch)
            for index, tensor in enumerate(img_batch.data):
                mask = None if masks is None else masks[index]
                values = (
                    tensor[mask.expand_as(tensor)]
                    if mask is not None
                    else tensor.reshape(-1)
                )
                if values.numel() == 0:
                    warnings.warn(
                        f'Mask is empty for "{name}". Using all voxels.',
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    values = tensor.reshape(-1)
                mean = float(values.float().mean().item())
                std = float(values.float().std().item())
                per_sample[index][name] = (mean, std)
        if batch.batch_size == 1:
            return {"stats": per_sample[0]}
        params: dict[str, Any] = {"stats": per_sample}
        self._tag_batched(params, batch, batch.batch_size, None, ["stats"])
        return params

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Subtract mean and divide by std for each selected image."""
        stats = params["stats"]
        for name, img_batch in self._get_images(batch).items():
            mean_std = _stats_per_sample(stats, name, img_batch)
            if mean_std is None:
                continue
            mean, std = mean_std
            if (std == 0).any():
                msg = (
                    f'Standard deviation is zero for masked values in "{name}".'
                    " Cannot standardize."
                )
                raise RuntimeError(msg)
            img_batch.data = (img_batch.data.float() - mean) / std
        return batch

    @property
    def invertible(self) -> bool:
        """Whether this transform can be inverted."""
        return True

    def inverse(self, params: dict[str, Any]) -> _StandardizeInverse:
        """Build the inverse using the recorded mean and std."""
        return _StandardizeInverse(stats=params["stats"], copy=False)


class _StandardizeInverse(IntensityTransform):
    """Inverse of Standardize for history replay."""

    def __init__(
        self,
        *,
        stats: dict[str, tuple[float, float]] | list[dict[str, tuple[float, float]]],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._stats = stats

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Return empty params; all state is in instance attributes."""
        return {}

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Reverse the standardization: `data * std + mean`."""
        for name, img_batch in self._get_images(batch).items():
            mean_std = _stats_per_sample(self._stats, name, img_batch)
            if mean_std is None:
                continue
            mean, std = mean_std
            # Leave samples with a zero std unchanged
            restored = img_batch.data.float() * std + mean
            img_batch.data = torch.where(std == 0, img_batch.data.float(), restored)
        return batch


def _stats_per_sample(
    stats: dict[str, tuple[float, float]] | list[dict[str, tuple[float, float]]],
    name: str,
    img_batch: ImagesBatch,
) -> tuple[Tensor, Tensor] | None:
    """Return the mean and std of an image as `(B, 1, 1, 1, 1)` tensors.

    Args:
        stats: One dict of `(mean, std)` per image name, shared by every
            sample, or one such dict per sample.
        name: Name of the image.
        img_batch: The image batch, used for the batch size and device.

    Returns:
        The `(mean, std)` pair, or `None` if the image has no statistics.
    """
    per_sample = stats if isinstance(stats, list) else [stats] * img_batch.batch_size
    if any(name not in sample for sample in per_sample):
        return None
    values = torch.tensor(
        [sample[name] for sample in per_sample],
        dtype=torch.float32,
        device=img_batch.data.device,
    )
    values = rearrange(values, "b two -> two b 1 1 1 1")
    return values[0], values[1]


def _get_mask(
    masking_method: str | Callable[[Tensor], Tensor] | None,
    img_batch: ImagesBatch,
    batch: SubjectsBatch,
) -> Tensor | None:
    """Resolve a masking method to a boolean tensor or `None`.

    Args:
        masking_method: `None`, a string key, or a callable.
        img_batch: The image batch being processed.
        batch: The full subject batch (for string-key lookup).

    Returns:
        `(B, ...)` boolean mask tensor, with one mask per sample, or `None`
        for no masking.
    """
    if masking_method is None:
        return None
    if callable(masking_method) and not isinstance(masking_method, str):
        return torch.stack([masking_method(data).bool() for data in img_batch.data])
    if isinstance(masking_method, str):
        if masking_method not in batch.images:
            msg = (
                f'Masking method "{masking_method}" not found in batch images.'
                f" Available: {list(batch.images.keys())}"
            )
            raise KeyError(msg)
        mask_batch = batch.images[masking_method]
        if not mask_batch.is_label:
            msg = f'Masking method "{masking_method}" must refer to a LabelMap.'
            raise TypeError(msg)
        return mask_batch.data.bool()
    msg = f"masking_method must be None, str, or callable, got {type(masking_method)}"
    raise TypeError(msg)


# Backwards-compatible alias.
ZNormalization = Standardize

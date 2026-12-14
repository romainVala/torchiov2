"""Normalize: linearly map voxel intensities to a target range."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any
from typing import cast

import torch
from einops import rearrange
from torch import Tensor

from ...data.batch import ImagesBatch
from ...data.batch import SubjectsBatch
from .._statistics import compute_quantile
from ..parameter_range import Choice
from ..parameter_range import _ParameterRange
from ..transform import IntensityTransform

TypeParameterValue = float | tuple | Choice | torch.distributions.Distribution


def _to_range(
    value: TypeParameterValue,
) -> _ParameterRange:
    """Convert a scalar, tuple, Choice, or Distribution to a _ParameterRange."""
    if isinstance(value, (torch.distributions.Distribution, Choice)):
        return _ParameterRange(value)
    if isinstance(value, (int, float)):
        return _ParameterRange(float(value))
    return _ParameterRange(tuple(float(v) for v in value))


class Normalize(IntensityTransform):
    r"""Linearly rescale voxel intensities to a target range.

    The transform clips values to an input range, then applies the
    affine map:

    $$v_{\text{out}} = \frac{v - m_{\min}}{m_{\max} - m_{\min}}
    \cdot (n_{\max} - n_{\min}) + n_{\min}$$

    All six numeric parameters are independently randomizable via
    scalar, `(low, high)` range, or `torch.distributions.Distribution`.

    Args:
        out_min: Lower bound of the output range.
        out_max: Upper bound of the output range.
        in_min: Lower bound of the input range. If `None`, determined
            from *percentile_low* of the (masked) input data.
        in_max: Upper bound of the input range. If `None`, determined
            from *percentile_high* of the (masked) input data.
        percentile_low: Lower percentile for auto input range.
        percentile_high: Upper percentile for auto input range.
            Use `(0.5, 99.5)` for the nn-UNet convention.
        masking_method: Which voxels to include when computing
            percentiles. `None` uses all voxels. A `str` is
            interpreted as a key to a
            [`LabelMap`][torchio.LabelMap] in the subject. A callable
            receives the image tensor and returns a boolean mask.
        **kwargs: See [`Transform`][torchio.Transform].

    Examples:
        >>> import torchio as tio
        >>> # Rescale to [-1, 1] (default)
        >>> transform = tio.Normalize()
        >>> # CT windowing
        >>> transform = tio.Normalize(
        ...     out_min=0.0, out_max=1.0,
        ...     in_min=-1000.0, in_max=1000.0,
        ... )
        >>> # nn-UNet percentile clipping
        >>> transform = tio.Normalize(
        ...     percentile_low=0.5, percentile_high=99.5,
        ... )
        >>> # Random output range
        >>> transform = tio.Normalize(
        ...     out_min=(-1.0, 0.0), out_max=(0.5, 1.0),
        ... )
    """

    def __init__(
        self,
        *,
        out_min: TypeParameterValue = -1.0,
        out_max: TypeParameterValue = 1.0,
        in_min: TypeParameterValue | None = None,
        in_max: TypeParameterValue | None = None,
        percentile_low: TypeParameterValue = 0.0,
        percentile_high: TypeParameterValue = 100.0,
        masking_method: str | Callable[[Tensor], Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.out_min = _to_range(out_min)
        self.out_max = _to_range(out_max)
        self.in_min = _to_range(in_min) if in_min is not None else None
        self.in_max = _to_range(in_max) if in_max is not None else None
        self.percentile_low = _to_range(percentile_low)
        self.percentile_high = _to_range(percentile_high)
        self.masking_method = masking_method

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Sample random parameters and compute the input range.

        When per-instance augmentation is active, the output range is
        sampled independently per batch element. The data-driven input
        range is always computed for each element, as for a single
        subject.

        Returns:
            Dict with `out_min`, `out_max`, and either `in_min`/`in_max`
            or `in_ranges` (per image name; in a batch of more than one
            element, a list with one such dict per element).
        """
        n = self._resolve_n(batch)
        out_min = self.out_min.sample_1d(n)
        out_max = self.out_max.sample_1d(n)
        pct_low = self.percentile_low.sample_1d()
        pct_high = self.percentile_high.sample_1d()

        params: dict[str, Any] = {
            "out_min": self._serialize_param(out_min),
            "out_max": self._serialize_param(out_max),
        }
        batched_keys: list[str] = []
        # If explicit in_min/in_max are given, sample them directly.
        if self.in_min is not None and self.in_max is not None:
            params["in_min"] = self.in_min.sample_1d()
            params["in_max"] = self.in_max.sample_1d()
        else:
            # Otherwise, compute per-image input range from percentiles.
            per_sample: list[dict[str, tuple[float, float]]] = [
                {} for _ in range(batch.batch_size)
            ]
            for name, img_batch in self._get_images(batch).items():
                masks = self._get_mask(img_batch, batch)
                for index, tensor in enumerate(img_batch.data):
                    per_sample[index][name] = _percentile_range(
                        tensor,
                        None if masks is None else masks[index],
                        pct_low,
                        pct_high,
                        name,
                    )
            if batch.batch_size == 1:
                params["in_ranges"] = per_sample[0]
            else:
                params["in_ranges"] = per_sample
                batched_keys.append("in_ranges")

        if n is not None:
            batched_keys += ["out_min", "out_max"]
        if batched_keys:
            self._tag_batched(params, batch, batch.batch_size, None, batched_keys)
        return params

    @property
    def supports_per_instance_params(self) -> bool:
        return True

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Clip and linearly rescale each selected image."""
        for name, img_batch in self._get_images(batch).items():
            in_bounds = _in_min_and_max(
                params.get("in_min"),
                params.get("in_max"),
                params.get("in_ranges", {}),
                name,
                img_batch,
            )
            if in_bounds is None:
                continue
            in_min, in_max = in_bounds
            in_range = in_max - in_min
            zero = in_range == 0
            if zero.any():
                warnings.warn(
                    f'Cannot rescale "{name}": input range is zero.',
                    RuntimeWarning,
                    stacklevel=2,
                )
                if zero.all():
                    continue

            data = img_batch.data.float()
            out_min, out_range = _out_min_and_range(
                params["out_min"],
                params["out_max"],
                data,
            )
            safe_range = torch.where(zero, torch.ones_like(in_range), in_range)
            rescaled = torch.minimum(torch.maximum(data, in_min), in_max)
            rescaled = (rescaled - in_min) / safe_range * out_range + out_min
            # Leave the samples with a zero input range unchanged
            img_batch.data = torch.where(zero, data, rescaled)

        return batch

    @property
    def invertible(self) -> bool:
        """Whether this transform can be inverted."""
        return True

    def inverse(self, params: dict[str, Any]) -> _RescaleInverse:
        """Build the inverse transform from recorded parameters."""
        return _RescaleInverse(
            out_min=params["out_min"],
            out_max=params["out_max"],
            in_min=params.get("in_min"),
            in_max=params.get("in_max"),
            in_ranges=params.get("in_ranges"),
            copy=False,
        )

    def _get_mask(
        self,
        img_batch: ImagesBatch,
        batch: SubjectsBatch,
    ) -> Tensor | None:
        """Resolve masking_method to a boolean tensor or None."""
        if self.masking_method is None:
            return None
        if callable(self.masking_method) and not isinstance(self.masking_method, str):
            return torch.stack(
                [self.masking_method(data).bool() for data in img_batch.data],
            )
        # String key: look up a LabelMap in the batch.
        if isinstance(self.masking_method, str):
            key = self.masking_method
            if key not in batch.images:
                msg = (
                    f'Masking method "{key}" not found in batch images.'
                    f" Available: {list(batch.images.keys())}"
                )
                raise KeyError(msg)
            mask_batch = batch.images[key]
            if not mask_batch.is_label:
                msg = f'Masking method "{key}" must refer to a LabelMap.'
                raise TypeError(msg)
            return mask_batch.data.bool()
        msg = (
            "masking_method must be None, str, or callable, got"
            f" {type(self.masking_method)}"
        )
        raise TypeError(msg)


class _RescaleInverse(IntensityTransform):
    """Inverse of Normalize for history replay."""

    def __init__(
        self,
        *,
        out_min: float | list[float],
        out_max: float | list[float],
        in_min: float | None,
        in_max: float | None,
        in_ranges: dict[str, tuple[float, float]]
        | list[dict[str, tuple[float, float]]]
        | None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._out_min = out_min
        self._out_max = out_max
        self._in_min = in_min
        self._in_max = in_max
        self._in_ranges = in_ranges

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Return empty params; all state is in instance attributes."""
        return {}

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Reverse the linear rescaling."""
        for name, img_batch in self._get_images(batch).items():
            in_bounds = _in_min_and_max(
                self._in_min,
                self._in_max,
                self._in_ranges or {},
                name,
                img_batch,
            )
            if in_bounds is None:
                continue
            in_min, in_max = in_bounds
            in_range = in_max - in_min
            original = img_batch.data.float()
            data = original
            out_min, out_range = _out_min_and_range(
                self._out_min,
                self._out_max,
                data,
            )
            if isinstance(out_range, float):
                if out_range == 0:
                    continue
                data = (data - out_min) / out_range * in_range + in_min
            else:
                # Per-element: leave zero-range elements (out_min == out_max)
                # unchanged instead of dividing by zero.
                out_range_t = cast("Tensor", out_range)
                out_min_t = cast("Tensor", out_min)
                zero = out_range_t == 0
                safe_range = torch.where(
                    zero, torch.ones_like(out_range_t), out_range_t
                )
                reversed_data = (data - out_min_t) / safe_range * in_range + in_min
                data = torch.where(zero, data, reversed_data)
            # Samples with a zero input range were left unchanged
            img_batch.data = torch.where(in_range == 0, original, data)

        return batch


def _in_min_and_max(
    in_min: float | None,
    in_max: float | None,
    in_ranges: dict[str, tuple[float, float]] | list[dict[str, tuple[float, float]]],
    name: str,
    img_batch: ImagesBatch,
) -> tuple[Tensor, Tensor] | None:
    """Resolve the input range of an image as `(B, 1, 1, 1, 1)` tensors.

    Args:
        in_min: Explicit input minimum shared by every element, or `None`.
        in_max: Explicit input maximum shared by every element, or `None`.
        in_ranges: Data-driven `(in_min, in_max)` per image name, shared by
            every element or one dict per element.
        name: Name of the image.
        img_batch: The image batch, used for the batch size and device.

    Returns:
        The `(in_min, in_max)` pair, or `None` if the image has no range.
    """
    batch_size = img_batch.batch_size
    if in_min is not None and in_max is not None:
        values = [(in_min, in_max)] * batch_size
    else:
        per_sample = in_ranges if isinstance(in_ranges, list) else [in_ranges]
        if any(name not in sample for sample in per_sample):
            return None
        values = [sample[name] for sample in per_sample]
        if len(values) == 1:
            values = values * batch_size
    tensor = torch.tensor(values, dtype=torch.float32, device=img_batch.data.device)
    tensor = rearrange(tensor, "b two -> two b 1 1 1 1")
    return tensor[0], tensor[1]


def _out_min_and_range(
    out_min: float | list[float],
    out_max: float | list[float],
    data: Tensor,
) -> tuple[float | Tensor, float | Tensor]:
    """Resolve the output min and range, broadcasting per element if needed.

    Args:
        out_min: Scalar (batch-shared) or per-element output minimum.
        out_max: Scalar or per-element output maximum.
        data: The `(B, C, I, J, K)` tensor being rescaled.

    Returns:
        A `(out_min, out_range)` pair, each a float (scalar case) or a
        `(B, 1, 1, 1, 1)` tensor (per-element case).
    """
    if isinstance(out_min, list):
        from einops import rearrange

        min_t = torch.tensor(out_min, dtype=torch.float32, device=data.device)
        max_t = torch.tensor(out_max, dtype=torch.float32, device=data.device)
        min_b = rearrange(min_t, "b -> b 1 1 1 1")
        max_b = rearrange(max_t, "b -> b 1 1 1 1")
        return min_b, max_b - min_b
    low = out_min
    high = cast("float", out_max)
    return low, high - low


def _percentile_range(
    tensor: Tensor,
    mask: Tensor | None,
    pct_low: float,
    pct_high: float,
    image_name: str,
) -> tuple[float, float]:
    """Compute the input range from percentiles of (masked) data.

    Args:
        tensor: `(C, I, J, K)` image tensor of one sample.
        mask: Optional boolean mask with compatible shape, or `None`.
        pct_low: Lower percentile (0-100).
        pct_high: Upper percentile (0-100).
        image_name: Used in warning messages.

    Returns:
        `(in_min, in_max)` tuple.
    """
    values = tensor[mask.expand_as(tensor)] if mask is not None else tensor.reshape(-1)

    if values.numel() == 0:
        warnings.warn(
            f'Cannot compute percentiles for "{image_name}": mask is empty.'
            " Using full range.",
            RuntimeWarning,
            stacklevel=3,
        )
        values = tensor.reshape(-1)

    low = float(compute_quantile(values.float(), pct_low / 100.0).item())
    high = float(compute_quantile(values.float(), pct_high / 100.0).item())
    return low, high


# Backwards-compatible alias.
RescaleIntensity = Normalize

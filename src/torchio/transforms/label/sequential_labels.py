"""SequentialLabels: renumber labels to consecutive integers."""

from __future__ import annotations

from typing import Any

import torch

from ...data.batch import ImagesBatch
from ...data.batch import SubjectsBatch
from ..transform import Transform


class SequentialLabels(Transform):
    r"""Renumber labels in label maps to consecutive integers starting from 0.

    For example, if a label map has values `{0, 5, 10}`, this
    transform remaps them to `{0, 1, 2}`.

    Only [`LabelMap`][torchio.LabelMap] images are affected.

    Note:
        The background (label 0) is always mapped to 0. Even if there
        are no zeros in the input, zero will appear in the output.

    Args:
        **kwargs: See [`Transform`][torchio.Transform].

    Examples:
        >>> import torchio as tio
        >>> transform = tio.SequentialLabels()
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Compute the remapping of each label map in each sample.

        Each sample has its own set of labels, so in a batch of more than
        one sample the remappings are stored per sample.
        """
        per_sample: list[dict[str, dict[int, int]]] = [
            {} for _ in range(batch.batch_size)
        ]
        for name, img_batch in self._get_images(batch).items():
            if not img_batch.is_label:
                continue
            for index, sample in enumerate(img_batch.data):
                unique = sorted(int(v) for v in sample.unique().tolist())
                per_sample[index][name] = {old: new for new, old in enumerate(unique)}
        if batch.batch_size == 1:
            return {"remappings": per_sample[0]}
        params: dict[str, Any] = {"remappings": per_sample}
        self._tag_batched(params, batch, batch.batch_size, None, ["remappings"])
        return params

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Apply sequential renumbering."""
        per_sample = _remappings_per_sample(params["remappings"], batch.batch_size)
        _apply_remappings(self._get_images(batch), per_sample, invert=False)
        return batch

    @property
    def invertible(self) -> bool:
        """Whether this transform can be inverted."""
        return True

    def inverse(self, params: dict[str, Any]) -> _SequentialLabelsInverse:
        """Invert by restoring original label values."""
        return _SequentialLabelsInverse(
            remappings=params["remappings"],
            copy=False,
        )


class _SequentialLabelsInverse(Transform):
    """Inverse of SequentialLabels."""

    def __init__(
        self,
        *,
        remappings: dict[str, dict[int, int]] | list[dict[str, dict[int, int]]],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._remappings = remappings

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        return {}

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        per_sample = _remappings_per_sample(self._remappings, batch.batch_size)
        _apply_remappings(self._get_images(batch), per_sample, invert=True)
        return batch


def _remappings_per_sample(
    remappings: dict[str, dict[int, int]] | list[dict[str, dict[int, int]]],
    batch_size: int,
) -> list[dict[str, dict[int, int]]]:
    """Return one remapping dict per sample.

    A single dict (from a single subject, or a subject sliced from a
    batch history) is used for every sample.
    """
    if isinstance(remappings, dict):
        return [remappings] * batch_size
    if len(remappings) != batch_size:
        msg = f"Expected remappings for {batch_size} samples, got {len(remappings)}"
        raise ValueError(msg)
    return remappings


def _apply_remappings(
    images: dict[str, ImagesBatch],
    per_sample: list[dict[str, dict[int, int]]],
    *,
    invert: bool,
) -> None:
    """Remap the label values of each sample in place."""
    for name, img_batch in images.items():
        data = torch.zeros_like(img_batch.data)
        changed = False
        for index, remappings in enumerate(per_sample):
            if name not in remappings:
                data[index] = img_batch.data[index]
                continue
            changed = True
            remapping = remappings[name]
            if invert:
                remapping = {new: old for old, new in remapping.items()}
            sample = img_batch.data[index]
            for old, new in remapping.items():
                data[index][sample == old] = new
        if changed:
            img_batch.data = data

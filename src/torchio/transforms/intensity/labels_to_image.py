"""LabelsToImage: generate a synthetic image from a label map."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from ...data.batch import SubjectsBatch
from ...data.image import ScalarImage
from ..parameter_range import to_range
from ..transform import Transform


class LabelsToImage(Transform):
    r"""Generate a synthetic image from a label map.

    For each label, Gaussian-distributed tissue is created with a
    sampled mean and standard deviation, weighted by the label mask.
    The per-label contributions are summed to produce the output
    image.

    This is the building block behind
    [SynthSeg](https://github.com/BBillot/SynthSeg)-style synthesis.
    For best results, compose with
    [`Blur`][torchio.Blur] and
    [`BiasField`][torchio.BiasField].

    The generated image is added to the subject under the key given
    by *image_key*.  Existing images are **not** modified.

    Only [`LabelMap`][torchio.LabelMap] images are used as input.

    Args:
        label_key: Name of the label map to use.  If `None`, the
            first `LabelMap` selected with `include` and `exclude` is
            used.
        image_key: Name for the generated `ScalarImage`.
        mean: Per-label mean ranges.  If `None`, each label gets a
            mean sampled from *default_mean*.
        std: Per-label std ranges.  If `None`, each label gets a
            std sampled from *default_std*.
        default_mean: Fallback range for label means.
        default_std: Fallback range for label stds.
        ignore_background: If `True`, label 0 is left as zero.
        **kwargs: See [`Transform`][torchio.Transform].

    Examples:
        >>> import torchio as tio
        >>> transform = tio.LabelsToImage(label_key="seg")
        >>> transform = tio.LabelsToImage(
        ...     label_key="seg",
        ...     mean=[(0.8, 1.0), (0.3, 0.5)],
        ...     std=[(0.01, 0.05), (0.02, 0.08)],
        ... )
    """

    def __init__(
        self,
        label_key: str | None = None,
        *,
        image_key: str = "image_from_labels",
        mean: Sequence[float | tuple[float, float]] | None = None,
        std: Sequence[float | tuple[float, float]] | None = None,
        default_mean: float | tuple[float, float] = (0.1, 0.9),
        default_std: float | tuple[float, float] = (0.01, 0.1),
        ignore_background: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.label_key = label_key
        self.image_key = image_key
        self.mean_ranges = [to_range(m) for m in mean] if mean is not None else None
        self.std_ranges = [to_range(s) for s in std] if std is not None else None
        self.default_mean = to_range(default_mean)
        self.default_std = to_range(default_std)
        self.ignore_background = ignore_background

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Sample per-label mean and std values (per element when batched).

        The labels are read from every element of the batch. The seed of
        the Gaussian noise is stored too, so that the generated image can
        be replayed exactly from the parameters.
        """
        label_batch = self._find_label_batch(batch)
        n = self._resolve_n(batch)
        if n is None:
            # Shared parameters: one value per label present in any element
            unique = sorted(int(v) for v in label_batch.data.unique().tolist())
            means, stds = self._sample_label_values(unique)
            return {"means": means, "stds": stds, "seed": _sample_seed()}
        means_list: list[dict[int, float]] = []
        stds_list: list[dict[int, float]] = []
        seeds: list[int] = []
        for element in label_batch.data:
            unique = sorted(int(v) for v in element.unique().tolist())
            means, stds = self._sample_label_values(unique)
            means_list.append(means)
            stds_list.append(stds)
            seeds.append(_sample_seed())
        params = {"means": means_list, "stds": stds_list, "seed": seeds}
        self._tag_batched(params, batch, n, None, ["means", "stds", "seed"])
        return params

    @property
    def supports_per_instance_params(self) -> bool:
        return True

    def _sample_label_values(
        self,
        unique: list[int],
    ) -> tuple[dict[int, float], dict[int, float]]:
        """Sample one mean and std per label.

        Args:
            unique: Sorted list of unique label values.

        Returns:
            A `(means, stds)` pair of per-label dictionaries.
        """
        means: dict[int, float] = {}
        stds: dict[int, float] = {}
        for idx, label in enumerate(unique):
            if self.ignore_background and label == 0:
                means[label] = 0.0
                stds[label] = 0.0
                continue
            if self.mean_ranges is not None and idx < len(self.mean_ranges):
                means[label] = self.mean_ranges[idx].sample_1d()
            else:
                means[label] = self.default_mean.sample_1d()
            if self.std_ranges is not None and idx < len(self.std_ranges):
                stds[label] = self.std_ranges[idx].sample_1d()
            else:
                stds[label] = abs(self.default_std.sample_1d())
        return means, stds

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Generate a synthetic image and add it to the batch."""
        label_batch = self._find_label_batch(batch)
        batch_size = label_batch.batch_size
        if self._is_per_instance_params(params):
            means, stds = params["means"], params["stds"]
            seeds = params.get("seed", [None] * batch_size)
        else:
            means = [params["means"]] * batch_size
            stds = [params["stds"]] * batch_size
            seeds = [params.get("seed")] * batch_size
        generated = torch.stack(
            [
                _generate_element(element, element_means, element_stds, seed)
                for element, element_means, element_stds, seed in zip(
                    label_batch.data,
                    means,
                    stds,
                    seeds,
                    strict=True,
                )
            ],
        )
        # Create a new image batch entry.
        from ...data.batch import ImagesBatch

        new_batch = ImagesBatch(
            data=generated,
            affines=label_batch.affines,
            image_class=ScalarImage,
        )
        batch.images[self.image_key] = new_batch
        return batch

    def _find_label_batch(self, batch: SubjectsBatch) -> Any:
        """Find the label map batch to use."""
        if self.label_key is not None:
            if self.label_key not in batch.images:
                msg = (
                    f"Label key '{self.label_key}' not found. "
                    f"Available: {list(batch.images.keys())}"
                )
                raise KeyError(msg)
            return batch.images[self.label_key]
        # Auto-detect first selected LabelMap.
        for _name, img_batch in self._get_images(batch).items():
            if img_batch.is_label:
                return img_batch
        msg = "No LabelMap found in the subject"
        raise KeyError(msg)


def _sample_seed() -> int:
    """Sample a seed for the Gaussian noise from the global RNG."""
    return int(torch.randint(0, 2**31, (1,)).item())


def _generate_element(
    label_data: Tensor,
    means: dict[int, float],
    stds: dict[int, float],
    seed: int | None,
) -> Tensor:
    """Generate Gaussian tissue for each label of one element.

    The noise of each label is drawn in increasing label order from a
    generator seeded with *seed*, so the result depends only on the
    parameters of the element. Without a seed (parameters recorded
    before the seed was added), the global RNG is used.

    Args:
        label_data: `(C, I, J, K)` label tensor.
        means: Per-label mean values.
        stds: Per-label std values.
        seed: Seed of the Gaussian noise.

    Returns:
        `(1, I, J, K)` synthetic image tensor.
    """
    spatial = label_data.shape[1:]
    result = torch.zeros(1, *spatial, device=label_data.device)
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
    for label_val in sorted(int(label) for label in means):
        mean = means[label_val]
        std = stds.get(label_val, 0.0)
        if mean == 0.0 and std == 0.0:
            continue
        mask = (label_data[0:1] == label_val).to(dtype=result.dtype)
        noise = torch.randn(1, *spatial, generator=generator).to(result.device)
        result += (noise * std + mean) * mask
    return result

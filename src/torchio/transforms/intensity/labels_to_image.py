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
    A single-channel label map holds one label per voxel. A label map
    with several channels holds partial volumes: channel $c$ is the
    weight $w_c$ of label $c$ in each voxel, and the voxel intensity is
    $\sum_c w_c (\mu_c + \sigma_c \epsilon_c)$, with independent
    standard normal noise $\epsilon_c$. Floating-point weights are used
    as they are, e.g. the fractions computed by
    [`Resample`][torchio.Resample] with `label_interpolation="label"`;
    integer weights are voxel counts and are divided by their sum over
    the channels.

    By default the standard deviation $\sigma_c$ applies at the
    resolution of the label map. With *subvoxels* $n$, it applies to
    each of the $n$ voxels of a finer grid that make up an output voxel,
    as if the image had been generated on that grid and averaged: the
    noise of label $c$ becomes $\sigma_c \sqrt{w_c / n}\,\epsilon_c$,
    the distribution of the mean of the $w_c n$ fine voxels of that
    label. For partial volumes pooled from a grid $p$ times finer along
    each axis, $n = p^3$.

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
        subvoxels: Number of fine voxels per voxel at which the standard
            deviations apply. If `None`, they apply to the voxels of the
            label map.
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
        subvoxels: int | None = None,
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
        if subvoxels is not None and subvoxels < 1:
            msg = f"subvoxels must be a positive integer, got {subvoxels}"
            raise ValueError(msg)
        self.subvoxels = subvoxels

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
            unique = _labels_present(label_batch.data)
            means, stds = self._sample_label_values(unique)
            return {"means": means, "stds": stds, "seed": _sample_seed()}
        means_list: list[dict[int, float]] = []
        stds_list: list[dict[int, float]] = []
        seeds: list[int] = []
        for element in label_batch.data:
            unique = _labels_present(element[None])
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
        # Each element is written in place, without a stacked copy
        data = label_batch.data
        generated = torch.zeros(
            data.shape[0],
            1,
            *data.shape[2:],
            device=data.device,
        )
        for index, (element, element_means, element_stds, seed) in enumerate(
            zip(data, means, stds, seeds, strict=True),
        ):
            _generate_element(
                element,
                element_means,
                element_stds,
                seed,
                out=generated[index, 0],
                subvoxels=self.subvoxels,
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


_SLAB_VOXELS = 2**24


def _slabs(size: int, plane: int) -> list[slice]:
    """Slices of whole planes along the first spatial axis.

    The number of planes depends only on the shape, so the noise drawn
    for a given seed does not depend on the device.
    """
    step = max(1, _SLAB_VOXELS // max(1, plane))
    return [slice(start, start + step) for start in range(0, size, step)]


def _labels_present(data: Tensor) -> list[int]:
    """Sorted labels present in a `(B, C, I, J, K)` label batch.

    For a single-channel label map these are the voxel values; with
    several channels (partial volumes), the indices of the channels
    with a nonzero weight in some voxel. The volume is read in slabs to
    bound the memory.
    """
    plane = data.shape[0] * data.shape[3] * data.shape[4]
    slabs = _slabs(data.shape[2], plane)
    if data.shape[1] == 1:
        values = torch.cat([torch.unique(data[:, :, slab]) for slab in slabs])
        return sorted(int(v) for v in torch.unique(values).tolist())
    present = []
    for channel in range(data.shape[1]):
        weights = data[:, channel]
        if any(bool(weights[:, slab].any()) for slab in slabs):
            present.append(channel)
    return present


def _sample_seed() -> int:
    """Sample a seed for the Gaussian noise from the global RNG."""
    return int(torch.randint(0, 2**31, (1,)).item())


def _generate_element(
    label_data: Tensor,
    means: dict[int, float],
    stds: dict[int, float],
    seed: int | None,
    out: Tensor | None = None,
    subvoxels: int | None = None,
) -> Tensor:
    """Generate Gaussian tissue for each label of one element.

    The volume is processed in slabs of planes along the first axis. In
    each slab, the noise of each label is drawn inside the label (the
    voxels with a nonzero weight for partial volumes), in increasing
    label order, from a generator seeded with *seed*, so the result
    depends only on the parameters of the element and its shape. Without
    a seed (parameters recorded before the seed was added), the global
    RNG is used.

    Args:
        label_data: `(C, I, J, K)` label tensor: one label per voxel if
            `C == 1`, otherwise the partial volume of label `c` in
            channel `c`.
        means: Per-label mean values.
        stds: Per-label std values.
        seed: Seed of the Gaussian noise.
        out: Zero-filled `(I, J, K)` tensor to write the image into.
        subvoxels: Number of fine voxels per voxel at which the standard
            deviations apply, or `None`.

    Returns:
        `(1, I, J, K)` synthetic image tensor.
    """
    spatial = label_data.shape[1:]
    if out is None:
        out = torch.zeros(spatial, device=label_data.device)
    result = out
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
    partial_volumes = label_data.shape[0] > 1
    normalize = partial_volumes and not label_data.dtype.is_floating_point
    labels = []
    for label_val in sorted(int(label) for label in means):
        mean = means[label_val]
        std = stds.get(label_val, 0.0)
        if mean == 0.0 and std == 0.0:
            continue
        if partial_volumes and not 0 <= label_val < label_data.shape[0]:
            continue
        labels.append((label_val, mean, std))
    for slab in _slabs(spatial[0], spatial[1] * spatial[2]):
        data = label_data[:, slab]
        output = result[slab]
        total = None
        if normalize:
            # Channel by channel: a float copy of all the channels of the
            # slab would need 4 bytes per voxel and channel
            total = torch.zeros(data.shape[1:], device=data.device)
            for channel in data:
                total += channel
        for label_val, mean, std in labels:
            if partial_volumes:
                weights = data[label_val]
                mask = weights != 0
            else:
                weights = None
                mask = data[0] == label_val
            count = int(mask.count_nonzero())
            if count == 0:
                continue
            noise = torch.randn(count, generator=generator).to(result.device)
            if weights is None:
                scale = 1.0 if subvoxels is None else subvoxels**-0.5
                output[mask] = noise * (std * scale) + mean
                continue
            selected = weights[mask].to(result.dtype)
            if total is not None:
                selected = selected / total[mask]
            if subvoxels is None:
                noise_scale = selected
            else:
                noise_scale = (selected / subvoxels).sqrt()
            output[mask] += mean * selected + std * noise_scale * noise
    return result[None]

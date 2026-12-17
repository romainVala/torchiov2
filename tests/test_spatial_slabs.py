"""The spatial transforms give the same result whatever the slab size.

`Spatial` computes its output in slabs of planes (`_SLAB_ELEMENTS`) and the
`"label"` interpolation encodes the labels a group at a time
(`_ONE_HOT_ELEMENTS`). These tests force tiny slabs and groups and check
that the output is identical, bit for bit, to the one computed in one go.
They also check the elementwise helpers that replace whole-volume PyTorch
calls against those calls.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as functional

import torchio as tio
from torchio.transforms.spatial import spatial

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")

_AFFINE = torch.tensor(
    [
        [0.9, 0.05, 0.0, -12.0],
        [0.0, 1.1, 0.1, 5.0],
        [0.02, 0.0, 1.4, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=torch.float64,
)


def _subject(device: str, seed: int) -> tio.Subject:
    generator = torch.Generator().manual_seed(seed)
    shape = (19, 23, 17)
    coarse = torch.randint(0, 5, (1, 1, 6, 7, 5), generator=generator).float()
    labels = functional.interpolate(coarse, size=shape, mode="nearest")[0]
    labels = labels.to(torch.int16)
    labels[0, 3:6, 2:20, 4:7] = 11
    one_hot = torch.cat([(labels == value).float() for value in (0, 1, 2)])
    scalar = torch.rand((2, *shape), generator=generator) * 100
    scalar_int = (torch.rand((1, *shape), generator=generator) * 1000).short()
    return tio.Subject(
        labels=tio.LabelMap(labels.to(device), affine=_AFFINE),
        one_hot=tio.LabelMap(one_hot.to(device), affine=_AFFINE),
        scalar=tio.ScalarImage(scalar.to(device), affine=_AFFINE),
        scalar_int=tio.ScalarImage(scalar_int.to(device), affine=_AFFINE),
    )


_TRANSFORMS: dict[str, Callable[[str, str], tio.Transform]] = {
    "affine": lambda image, label: tio.Affine(
        degrees=(-9, 9),
        translation=(-4, 4),
        scales=(0.9, 1.1),
        default_pad_value="mean",
        image_interpolation=image,
        label_interpolation=label,
    ),
    "elastic": lambda image, label: tio.ElasticDeformation(
        max_displacement=1.5,
        num_control_points=(5, 6, 7),
        image_interpolation=image,
        label_interpolation=label,
    ),
    "elastic_trilinear": lambda image, label: tio.ElasticDeformation(
        max_displacement=1.5,
        num_control_points=(5, 6, 7),
        elastic_model="trilinear",
        image_interpolation=image,
        label_interpolation=label,
    ),
    "spatial_elastic_first_trilinear": lambda image, label: tio.Spatial(
        degrees=(-9, 9),
        max_displacement=1.5,
        num_control_points=5,
        affine_first=False,
        elastic_model="trilinear",
        image_interpolation=image,
        label_interpolation=label,
    ),
    "spatial_elastic_first": lambda image, label: tio.Spatial(
        degrees=(-9, 9),
        max_displacement=1.5,
        num_control_points=5,
        affine_first=False,
        default_pad_label=2,
        image_interpolation=image,
        label_interpolation=label,
    ),
    "resample_up": lambda image, label: tio.Resample(
        target=(0.7, 0.8, 0.9),
        image_interpolation=image,
        label_interpolation=label,
    ),
    "resample_half": lambda image, label: tio.Resample(
        target=(1.8, 2.2, 2.8),
        image_interpolation=image,
        label_interpolation=label,
    ),
}


def _run(
    name: str,
    image: str,
    label: str,
    device: str,
    *,
    batched: bool,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(42)
    transform = _TRANSFORMS[name](image, label)
    if batched:
        batch = tio.SubjectsBatch.from_subjects(
            [_subject(device, 1), _subject(device, 2)],
        )
        result = transform(batch)
        return {key: value.data for key, value in result.images.items()}
    result = transform(_subject(device, 1))
    return {key: result[key].data for key in result.images}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("name", list(_TRANSFORMS))
@pytest.mark.parametrize(
    ("image", "label"),
    [("nearest", "nearest"), ("linear", "label"), ("cubic", "label")],
)
def test_slabs_give_identical_output(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    batched: bool,
    name: str,
    image: str,
    label: str,
) -> None:
    whole = _run(name, image, label, device, batched=batched)
    # One plane per slab and one label per one-hot group
    monkeypatch.setattr(spatial, "_SLAB_ELEMENTS", 1)
    monkeypatch.setattr(spatial, "_ONE_HOT_ELEMENTS", 1)
    sliced = _run(name, image, label, device, batched=batched)
    for key, expected in whole.items():
        assert sliced[key].dtype == expected.dtype
        assert torch.equal(sliced[key], expected), key


@pytest.mark.parametrize("device", DEVICES)
def test_label_groups_keep_first_maximum(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
) -> None:
    """Ties between labels (here, downsampling by 2) go to the first label."""
    labels = torch.zeros(1, 8, 8, 8, dtype=torch.int16)
    labels[:, 1::2] = 3
    labels[:, :, 1::2] = 7
    subject = tio.Subject(labels=tio.LabelMap(labels.to(device)))
    transform = tio.Resample(target=2, label_interpolation="label")
    whole = transform(subject)["labels"].data
    monkeypatch.setattr(spatial, "_SLAB_ELEMENTS", 1)
    monkeypatch.setattr(spatial, "_ONE_HOT_ELEMENTS", 1)
    grouped = transform(subject)["labels"].data
    assert torch.equal(grouped, whole)


@pytest.mark.parametrize("device", DEVICES)
def test_upsampled_field_matches_interpolate(device: str) -> None:
    generator = torch.Generator().manual_seed(0)
    control_points = (torch.randn(7, 6, 5, 3, generator=generator) * 3).to(device)
    shape = (97, 83, 71)
    field = functional.interpolate(
        control_points.permute(3, 0, 1, 2)[None],
        size=shape,
        mode="trilinear",
        align_corners=True,
    )[0].permute(1, 2, 3, 0)
    dense = spatial._upsample_displacement_field(control_points, shape)
    assert torch.equal(dense, field)
    slab = spatial._upsample_displacement_field(
        control_points, shape, start=40, stop=47
    )
    assert torch.equal(slab, field[40:47])


@pytest.mark.parametrize("device", DEVICES)
def test_bspline_slab_matches_whole_field(device: str) -> None:
    generator = torch.Generator().manual_seed(0)
    control_points = (torch.randn(7, 6, 5, 3, generator=generator) * 3).to(device)
    shape = (97, 83, 71)
    planes = spatial._bspline_planes(control_points, shape)
    whole = spatial._bspline_slab(planes, shape[0], 0, shape[0])
    for start, stop in ((0, 1), (40, 47), (96, 97)):
        slab = spatial._bspline_slab(planes, shape[0], start, stop)
        assert torch.equal(slab, whole[:, start:stop])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_voxel_mapping_matches_matmul_on_cuda() -> None:
    generator = torch.Generator().manual_seed(0)
    matrix = torch.randn(4, 4, generator=generator).cuda()
    coords = (torch.rand(200, 30, 20, 3, generator=generator) * 300).cuda()
    ones = torch.ones(*coords.shape[:-1], 1, device="cuda")
    expected = (torch.cat([coords, ones], dim=-1) @ matrix.T)[..., :3]
    assert torch.equal(spatial._apply_voxel_mapping(coords, matrix), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_voxel_mapping_does_not_depend_on_slab(device: str) -> None:
    generator = torch.Generator().manual_seed(0)
    matrix = torch.randn(4, 4, generator=generator).to(device)
    coords = (torch.rand(50, 30, 20, 3, generator=generator) * 300).to(device)
    whole = spatial._apply_voxel_mapping(coords, matrix)
    for start in range(0, 50, 7):
        part = spatial._apply_voxel_mapping(coords[start : start + 7], matrix)
        assert torch.equal(part, whole[start : start + 7])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.int16, torch.float32, torch.uint8])
def test_gather_nearest_matches_grid_sample(device: str, dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(0)
    input_shape = (9, 12, 7)
    data = (torch.rand(2, 3, *input_shape, generator=generator) * 200).to(dtype)
    data = data.to(device)
    # Random coordinates, half-integers (ties) and points outside the volume
    random = torch.rand(6, 10, 11, 3, generator=generator) * 16 - 3
    ties = torch.floor(random) + 0.5
    voxel_grid = torch.cat([random, ties]).to(device)
    gathered = spatial._gather_nearest(
        data.reshape(2, 3, -1),
        voxel_grid,
        input_shape,
    )
    source = data.permute(0, 1, 4, 3, 2).float()
    sampled = spatial._grid_sample_slab(source, voxel_grid, input_shape, "nearest")
    assert gathered.dtype == dtype
    assert torch.equal(gathered, sampled.to(dtype))


def test_large_integers_are_not_gathered() -> None:
    small = torch.tensor([1, 2**24], dtype=torch.int64)
    large = torch.tensor([1, 2**24 + 1], dtype=torch.int64)
    assert spatial._float32_round_trip_is_exact(small)
    assert not spatial._float32_round_trip_is_exact(large)
    assert not spatial._float32_round_trip_is_exact(small.double())

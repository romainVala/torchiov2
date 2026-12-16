"""Properties that every transform must satisfy.

These tests run the same checks on all the transforms, to find bugs that
nobody has reported yet:

- a `Subject` and a batch of one subject give the same result;
- each element of a batch is transformed as if it were alone, even when
  the subjects of the batch have different data and affines;
- `apply_with_params` replays the recorded parameters exactly;
- images left out with `exclude` are not modified;
- CPU and GPU give the same result;
- lossless transforms are inverted exactly.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
import torch

import torchio as tio
from torchio.data.affine import AffineMatrix

SHAPE = (12, 14, 10)

pytestmark = [
    pytest.mark.filterwarnings("ignore:The maximum displacement:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:Swap is applied:UserWarning"),
]


@dataclass(frozen=True)
class Case:
    """A transform factory and what can be checked on it."""

    factory: Callable[..., tio.Transform]
    #: Parameters are sampled at random (otherwise ranges are degenerate)
    random: bool = False
    #: The transform is lossless and its inverse must restore the input
    exact_inverse: bool = False
    #: The transform resamples, so the samples of a batch must share their
    #: affines (one grid is used for the whole batch)
    spatial: bool = False


CASES: dict[str, Case] = {
    # Spatial
    "affine": Case(
        lambda **kw: tio.Affine(
            scales=(1.1, 1.1),
            degrees=(10, 10),
            translation=(2, 2),
            **kw,
        ),
        spatial=True,
    ),
    "affine-random": Case(
        lambda **kw: tio.Affine(scales=0.1, degrees=10, translation=2, **kw),
        random=True,
        spatial=True,
    ),
    "elastic": Case(
        lambda **kw: tio.ElasticDeformation(max_displacement=2, **kw),
        random=True,
        spatial=True,
    ),
    "spatial": Case(
        lambda **kw: tio.Spatial(
            degrees=(5, 5),
            max_displacement=2,
            affine_first=False,
            **kw,
        ),
        random=True,
        spatial=True,
    ),
    "resample": Case(lambda **kw: tio.Resample(1.5, **kw), spatial=True),
    "resample-label-mode": Case(
        lambda **kw: tio.Resample(1.5, label_interpolation="label", **kw),
        spatial=True,
    ),
    "resample-box": Case(
        lambda **kw: tio.Resample(
            2.3,
            label_interpolation="label",
            antialias="box",
            **kw,
        ),
        spatial=True,
    ),
    "crop": Case(lambda **kw: tio.Crop(cropping=(1, 2, 0, 1, 2, 0), **kw)),
    "pad": Case(lambda **kw: tio.Pad(padding=(1, 2, 0, 1, 2, 0), **kw)),
    "crop-or-pad": Case(lambda **kw: tio.CropOrPad((10, 16, 10), **kw)),
    "ensure-shape-multiple": Case(lambda **kw: tio.EnsureShapeMultiple(8, **kw)),
    "flip": Case(lambda **kw: tio.Flip(axes=(0, 2), **kw), exact_inverse=True),
    "flip-random": Case(
        lambda **kw: tio.Flip(axes=(0, 1, 2), flip_probability=0.5, **kw),
        random=True,
        exact_inverse=True,
    ),
    "reorient": Case(lambda **kw: tio.Reorient("LPI", **kw), exact_inverse=True),
    "resize": Case(lambda **kw: tio.Resize((8, 9, 7), **kw)),
    "transpose": Case(lambda **kw: tio.Transpose(**kw), exact_inverse=True),
    "anisotropy": Case(
        lambda **kw: tio.Anisotropy(axes=(1,), downsampling=(2, 2), **kw),
    ),
    # Intensity
    "bias-field": Case(lambda **kw: tio.BiasField(std=0.3, **kw), random=True),
    "blur": Case(lambda **kw: tio.Blur(std=(1, 1), **kw)),
    "clamp": Case(lambda **kw: tio.Clamp(out_min=0.2, out_max=0.8, **kw)),
    "gamma": Case(lambda **kw: tio.Gamma(log_gamma=(0.3, 0.3), **kw)),
    "ghosting": Case(
        lambda **kw: tio.Ghosting(intensity=(0.5, 1), **kw),
        random=True,
    ),
    "motion": Case(
        lambda **kw: tio.Motion(degrees=5, translation=3, **kw),
        random=True,
    ),
    "noise": Case(lambda **kw: tio.Noise(std=(0.1, 0.1), **kw), random=True),
    "normalize": Case(lambda **kw: tio.Normalize(**kw)),
    "normalize-percentiles": Case(
        lambda **kw: tio.Normalize(percentile_low=5, percentile_high=95, **kw),
    ),
    "normalize-masked": Case(lambda **kw: tio.Normalize(masking_method="seg", **kw)),
    "standardize": Case(lambda **kw: tio.Standardize(**kw)),
    "standardize-masked": Case(
        lambda **kw: tio.Standardize(masking_method="seg", **kw),
    ),
    "mask": Case(lambda **kw: tio.Mask(masking_method="seg", **kw)),
    "spike": Case(
        lambda **kw: tio.Spike(intensity=(0.5, 1), **kw),
        random=True,
    ),
    "swap": Case(
        lambda **kw: tio.Swap(patch_size=3, num_iterations=5, **kw),
        random=True,
    ),
    "labels-to-image": Case(
        lambda **kw: tio.LabelsToImage(label_key="seg", **kw),
        random=True,
    ),
    "lambda": Case(lambda **kw: tio.Lambda(lambda x: 2 * x, **kw)),
    # Labels
    "one-hot": Case(lambda **kw: tio.OneHot(num_classes=5, **kw), exact_inverse=True),
    "remap-labels": Case(
        lambda **kw: tio.RemapLabels({1: 3, 3: 1}, **kw),
        exact_inverse=True,
    ),
    "remove-labels": Case(lambda **kw: tio.RemoveLabels([2], **kw)),
    "sequential-labels": Case(
        lambda **kw: tio.SequentialLabels(**kw),
        exact_inverse=True,
    ),
    "contour": Case(lambda **kw: tio.Contour(**kw)),
    "keep-largest": Case(lambda **kw: tio.KeepLargestComponent(**kw)),
}


def _make_subject(index: int, *, shared_affine: bool = False) -> tio.Subject:
    """Make a subject whose data (and affine) depend on *index*."""
    generator = torch.Generator().manual_seed(index)
    affine_index = 1 if shared_affine else index
    spacing = (1.0 + 0.1 * affine_index, 1.2, 0.9)
    affine = AffineMatrix.from_spacing(spacing).numpy()
    affine[:3, 3] = (-5.0 * affine_index, 3.0, 2.0 * affine_index)
    t1 = torch.rand(1, *SHAPE, generator=generator) + index
    t2 = torch.rand(2, *SHAPE, generator=generator)
    seg = torch.zeros(1, *SHAPE)
    seg[:, 2:7, 3:9, 2:6] = 1
    seg[:, 7:10, 3:12, 5:9] = 2
    seg[:, 9 - index : 11 - index, 1:3, 1:3] = 1  # small second component
    if index == 2:
        seg[:, 3:5, 10:13, 6:8] = 4  # label absent from the other subjects
    return tio.Subject(
        t1=tio.ScalarImage(t1, affine=affine),
        t2=tio.ScalarImage(t2, affine=affine),
        seg=tio.LabelMap(seg, affine=affine),
    )


def _assert_same_image(
    actual: tio.Image,
    expected: tio.Image,
    name: str,
    atol: float = 1e-4,
) -> None:
    assert actual.data.shape == expected.data.shape, name
    torch.testing.assert_close(
        actual.data.float().cpu(),
        expected.data.float().cpu(),
        rtol=1e-4,
        atol=atol,
        msg=lambda m: f"{name}: {m}",
    )
    np.testing.assert_allclose(
        actual.affine.numpy(),
        expected.affine.numpy(),
        rtol=1e-6,
        atol=1e-5,
        err_msg=name,
    )


def _assert_same_subject(
    actual: tio.Subject,
    expected: tio.Subject,
    atol: float = 1e-4,
) -> None:
    assert set(actual.images) == set(expected.images)
    for name in expected.images:
        _assert_same_image(actual[name], expected[name], name, atol=atol)


def _replay(
    transform: tio.Transform,
    data: tio.Subject | tio.SubjectsBatch,
    params: dict,
) -> tio.Subject | tio.SubjectsBatch:
    """Replay *params*, or rerun the transform if it cannot replay them."""
    if transform._supports_apply_with_params:
        return transform.apply_with_params(data, params)
    return transform(data)


def _last_params(subject: tio.Subject) -> dict:
    return copy.deepcopy(subject.applied_transforms[-1].params)


ids = list(CASES)
cases = [CASES[name] for name in ids]


@pytest.mark.parametrize("case", cases, ids=ids)
def test_subject_and_batch_of_one_agree(case: Case) -> None:
    subject = _make_subject(1)
    transform = case.factory()
    torch.manual_seed(0)
    expected = transform(subject)
    params = _last_params(expected)
    batch = tio.SubjectsBatch.from_subjects([subject])
    # Deterministic transforms must also give the same parameters
    result = _replay(transform, batch, params) if case.random else transform(batch)
    _assert_same_subject(result.unbatch()[0], expected)


@pytest.mark.parametrize("case", cases, ids=ids)
def test_replay_is_exact(case: Case) -> None:
    subject = _make_subject(1)
    transform = case.factory()
    if not transform._supports_apply_with_params:
        pytest.skip("apply_with_params is not supported")
    torch.manual_seed(0)
    expected = transform(subject)
    result = transform.apply_with_params(subject, _last_params(expected))
    _assert_same_subject(result, expected)


@pytest.mark.parametrize("per_instance", [True, False])
@pytest.mark.parametrize("case", cases, ids=ids)
def test_batch_elements_are_independent(case: Case, per_instance: bool) -> None:
    transform = case.factory(per_instance=per_instance)
    if case.spatial:
        subjects = [_make_subject(index) for index in range(3)]
        batch = tio.SubjectsBatch.from_subjects(subjects)
        with pytest.raises(RuntimeError, match="affine"):
            transform(batch)
    subjects = [_make_subject(i, shared_affine=case.spatial) for i in range(3)]
    batch = tio.SubjectsBatch.from_subjects(subjects)
    torch.manual_seed(0)
    results = transform(batch).unbatch()
    for subject, result in zip(subjects, results, strict=True):
        if case.random:
            expected = _replay(transform, subject, _last_params(result))
        else:
            expected = transform(subject)
        _assert_same_subject(result, expected)


@pytest.mark.parametrize("case", cases, ids=ids)
def test_excluded_image_is_untouched(case: Case) -> None:
    subject = _make_subject(1)
    torch.manual_seed(0)
    result = case.factory(exclude=["t2"])(subject)
    _assert_same_image(result.t2, subject.t2, "t2")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA")
@pytest.mark.parametrize("case", cases, ids=ids)
def test_cpu_and_gpu_agree(case: Case) -> None:
    subject = _make_subject(1)
    transform = case.factory()
    torch.manual_seed(0)
    expected = transform(subject)
    gpu_subject = subject.to("cuda")
    result = _replay(transform, gpu_subject, _last_params(expected))
    _assert_same_subject(result, expected, atol=1e-3)


exact_ids = [name for name in ids if CASES[name].exact_inverse]


@pytest.mark.parametrize("name", exact_ids)
def test_lossless_inverse_is_exact(name: str) -> None:
    subject = _make_subject(1)
    torch.manual_seed(0)
    transformed = CASES[name].factory()(subject)
    restored = transformed.apply_inverse_transform()
    _assert_same_subject(restored, subject)

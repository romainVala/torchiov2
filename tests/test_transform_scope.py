"""Image selection (include/exclude) for spatial transforms and Lambda."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import pytest
import torch

import torchio as tio
from torchio.data.affine import AffineMatrix


def _make_subject() -> tio.Subject:
    ref_affine = AffineMatrix.from_spacing((2.0, 2.0, 2.0))
    return tio.Subject(
        a=tio.ScalarImage(torch.rand(1, 8, 10, 12)),
        b=tio.ScalarImage(torch.rand(1, 8, 10, 12)),
        ref=tio.ScalarImage(torch.rand(1, 8, 10, 12), affine=ref_affine),
    )


def _make_input(as_batch: bool) -> tio.Subject | tio.SubjectsBatch:
    subject = _make_subject()
    if not as_batch:
        return subject
    return tio.SubjectsBatch.from_subjects([subject, _make_subject()])


def _state(data: tio.Subject | tio.SubjectsBatch, name: str) -> tuple:
    """Return a copy of the data and affines of one image."""
    images = data[name]
    is_batch = isinstance(data, tio.SubjectsBatch)
    affines = images.affines if is_batch else [images.affine]
    return images.data.clone(), [affine.numpy().copy() for affine in affines]


def _assert_same(state: tuple, other: tuple) -> None:
    data, affines = state
    other_data, other_affines = other
    assert data.shape == other_data.shape
    torch.testing.assert_close(data, other_data)
    for affine, other_affine in zip(affines, other_affines, strict=True):
        assert (affine == other_affine).all()


@pytest.mark.parametrize("as_batch", [False, True], ids=["subject", "batch"])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(tio.Transpose, id="transpose"),
        pytest.param(partial(tio.Resize, 4), id="resize"),
        pytest.param(
            partial(tio.Anisotropy, axes=(0,), downsampling=(4, 4)),
            id="anisotropy",
        ),
        pytest.param(partial(tio.Lambda, lambda x: -x), id="lambda"),
        pytest.param(partial(tio.Reorient, "LPS"), id="reorient"),
        pytest.param(partial(tio.CopyAffine, "ref"), id="copy-affine"),
    ],
)
@pytest.mark.parametrize(
    "selection",
    [
        pytest.param({"include": ["a", "ref"]}, id="include"),
        pytest.param({"exclude": ["b"]}, id="exclude"),
    ],
)
def test_transform_respects_image_selection(
    as_batch: bool,
    factory: Callable[..., tio.Transform],
    selection: dict[str, list[str]],
) -> None:
    data = _make_input(as_batch)
    original = _state(data, "b")
    expected = _state(factory()(data), "a")

    result = factory(**selection)(data)

    with pytest.raises(AssertionError):
        _assert_same(_state(data, "a"), expected)
    _assert_same(_state(result, "a"), expected)
    _assert_same(_state(result, "b"), original)


def test_reorient_uses_orientation_of_selected_image() -> None:
    lps_affine = AffineMatrix(torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0])))
    subject = tio.Subject(
        lps=tio.ScalarImage(torch.rand(1, 4, 4, 4), affine=lps_affine),
        ras=tio.ScalarImage(torch.rand(1, 4, 4, 4)),
    )
    result = tio.Reorient("LPS", include=["ras"])(subject)
    assert result.ras.affine.orientation == ("L", "P", "S")
    assert result.lps.affine.orientation == ("L", "P", "S")

"""Differential tests of Affine, ElasticDeformation and Spatial against SimpleITK.

The parameters drawn by TorchIO (affine matrix, control points) are read
from the history and turned into an independent SimpleITK transform; the
image resampled by SimpleITK is the reference. This checks the sampling
grid, the order of the affine and elastic parts, and the interpolation.
"""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk
import torch

import torchio as tio

_RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0])
_SITK_INTERPOLATORS = {
    "linear": sitk.sitkLinear,
    "nearest": sitk.sitkNearestNeighbor,
    "cubic": sitk.sitkBSpline,
}


def _smooth_volume(shape: tuple[int, int, int]) -> torch.Tensor:
    """Smooth random volume, so that interpolation errors stay small."""
    generator = torch.Generator().manual_seed(0)
    coarse = torch.rand(1, 1, 5, 5, 5, generator=generator)
    return torch.nn.functional.interpolate(
        coarse,
        size=shape,
        mode="trilinear",
        align_corners=True,
    )[0]


def _to_sitk(data: np.ndarray, affine: np.ndarray) -> sitk.Image:
    """`(I, J, K)` array with a RAS affine -> SimpleITK image (LPS)."""
    image = sitk.GetImageFromArray(np.ascontiguousarray(data.transpose(2, 1, 0)))
    lps = _RAS_TO_LPS @ affine[:3]
    spacing = np.linalg.norm(lps[:, :3], axis=0)
    image.SetSpacing(spacing.tolist())
    image.SetDirection((lps[:, :3] / spacing).flatten().tolist())
    image.SetOrigin(lps[:, 3].tolist())
    return image


def _from_sitk(image: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(image).transpose(2, 1, 0)


def _sitk_affine(matrix: np.ndarray) -> sitk.AffineTransform:
    """World RAS transform applied to the image -> SimpleITK transform.

    SimpleITK maps output points to input points, so the inverse is used,
    expressed in LPS.
    """
    inverse = np.linalg.inv(matrix)
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    lps = flip @ inverse @ flip
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(lps[:3, :3].flatten().tolist())
    transform.SetTranslation(lps[:3, 3].tolist())
    return transform


def _sitk_displacement(
    control_points: np.ndarray,
    reference: sitk.Image,
    shape: tuple[int, ...],
) -> sitk.DisplacementFieldTransform:
    """Displacement in mm along the voxel axes of a RAS-aligned grid.

    The control points span the image: the first and last ones are at the
    first and last voxel centers along each axis. SimpleITK interpolates
    them linearly, which is the trilinear field of TorchIO.
    """
    field = control_points @ _RAS_TO_LPS.T
    image = sitk.GetImageFromArray(
        np.ascontiguousarray(field.transpose(2, 1, 0, 3)),
        isVector=True,
    )
    points = np.array(control_points.shape[:3])
    spacing = (np.array(shape) - 1) * np.array(reference.GetSpacing()) / (points - 1)
    image.SetSpacing(spacing.tolist())
    image.SetDirection(reference.GetDirection())
    image.SetOrigin(reference.GetOrigin())
    return sitk.DisplacementFieldTransform(sitk.Cast(image, sitk.sitkVectorFloat64))


def _sitk_bspline(
    control_points: np.ndarray,
    reference: sitk.Image,
) -> sitk.BSplineTransform:
    """The B-spline transform of TorchIO 1, from the same control points.

    The displacements are in mm along the voxel axes of a RAS-aligned
    grid; SimpleITK expects them in LPS. ITK orders its grid along the
    physical axes, so it is reversed along the voxel axes that point to
    negative LPS coordinates (i and j of a RAS-aligned image), while
    TorchIO orders the control points along the voxel axes.
    """
    mesh = [n - 3 for n in control_points.shape[:3]]
    transform = sitk.BSplineTransformInitializer(reference, mesh)
    direction = np.array(reference.GetDirection()).reshape(3, 3)
    reversed_axes = tuple(np.flatnonzero(np.diag(direction) < 0))
    lps = np.flip(control_points, axis=reversed_axes) @ _RAS_TO_LPS.T
    transform.SetParameters(lps.flatten(order="F").tolist())
    return transform


def _reference(
    data: np.ndarray,
    affine: np.ndarray,
    params: dict,
    interpolation: str,
) -> np.ndarray:
    """Resample with SimpleITK from the parameters recorded by TorchIO."""
    image = _to_sitk(data, affine)
    composite = sitk.CompositeTransform(3)
    matrix = params.get("affine_matrix")
    points = params.get("control_points")
    affine_part = None if matrix is None else _sitk_affine(np.asarray(matrix))
    elastic_part = None
    if points is not None:
        points = np.asarray(points)
        if params.get("elastic_model") == "trilinear":
            elastic_part = _sitk_displacement(points, image, data.shape)
        else:
            elastic_part = _sitk_bspline(points, image)
    # The composite applies the last transform added first. With
    # affine_first, the output point x is sampled at T^-1(x + d(x)).
    parts = [affine_part, elastic_part]
    if not params.get("affine_first", True):
        parts = parts[::-1]
    for part in parts:
        if part is not None:
            composite.AddTransform(part)
    resampled = sitk.Resample(
        image,
        image,
        composite,
        _SITK_INTERPOLATORS[interpolation],
        0.0,
        sitk.sitkFloat64,
    )
    return _from_sitk(resampled)


def _interior(shape: tuple[int, ...], margin: int) -> tuple[slice, ...]:
    return tuple(slice(margin, n - margin) for n in shape)


AFFINE = np.diag([1.0, 1.2, 0.9, 1.0])
AFFINE[:3, 3] = [-10.0, 5.0, 3.0]
SHAPE = (30, 26, 34)


def _run(transform: tio.Transform) -> tuple[np.ndarray, np.ndarray, dict]:
    data = _smooth_volume(SHAPE)
    subject = tio.Subject(t1=tio.ScalarImage(data, affine=AFFINE))
    result = transform(subject)
    params = result.applied_transforms[-1].params
    return data[0].double().numpy(), result.t1.data[0].double().numpy(), params


class TestAgainstSimpleITK:
    @pytest.mark.parametrize("interpolation", ["linear", "nearest", "cubic"])
    def test_affine(self, interpolation: str) -> None:
        torch.manual_seed(0)
        transform = tio.Affine(
            degrees=(5, 10),
            scales=(0.9, 1.1),
            translation=(-3, 3),
            image_interpolation=interpolation,
            default_pad_value=0,
        )
        data, result, params = _run(transform)
        expected = _reference(data, AFFINE, params, interpolation)
        inside = _interior(SHAPE, 4)
        if interpolation == "nearest":
            # Ties at voxel boundaries may round differently
            assert np.mean(result[inside] != expected[inside]) < 1e-3
        else:
            np.testing.assert_allclose(result[inside], expected[inside], atol=2e-5)

    @pytest.mark.parametrize("elastic_model", ["bspline", "trilinear"])
    @pytest.mark.parametrize("interpolation", ["linear", "cubic"])
    def test_elastic(self, interpolation: str, elastic_model: str) -> None:
        torch.manual_seed(1)
        transform = tio.ElasticDeformation(
            num_control_points=7,
            max_displacement=(1, 3),
            elastic_model=elastic_model,
            image_interpolation=interpolation,
            default_pad_value=0,
        )
        data, result, params = _run(transform)
        expected = _reference(data, AFFINE, params, interpolation)
        inside = _interior(SHAPE, 4)
        np.testing.assert_allclose(result[inside], expected[inside], atol=2e-5)

    @pytest.mark.parametrize("elastic_model", ["bspline", "trilinear"])
    @pytest.mark.parametrize("affine_first", [True, False])
    def test_spatial_combined_is_one_interpolation(
        self,
        affine_first: bool,
        elastic_model: str,
    ) -> None:
        torch.manual_seed(2)
        transform = tio.Spatial(
            elastic_model=elastic_model,
            degrees=(5, 10),
            scales=(0.9, 1.1),
            translation=(-3, 3),
            num_control_points=7,
            max_displacement=(1, 3),
            affine_first=affine_first,
            default_pad_value=0,
        )
        data, result, params = _run(transform)
        expected = _reference(data, AFFINE, params, "linear")
        inside = _interior(SHAPE, 5)
        np.testing.assert_allclose(result[inside], expected[inside], atol=2e-5)

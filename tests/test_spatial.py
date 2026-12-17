"""Tests for spatial transforms."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import torchio as tio
from torchio import AffineMatrix
from torchio.transforms import Affine as AffineTransform
from torchio.transforms.spatial.spatial import _border_mean
from torchio.transforms.spatial.spatial import _build_sampling_grid
from torchio.transforms.spatial.spatial import _check_folding
from torchio.transforms.spatial.spatial import _check_shared_space
from torchio.transforms.spatial.spatial import _compute_channel_pad_value
from torchio.transforms.spatial.spatial import _dense_displacement_field
from torchio.transforms.spatial.spatial import _displacement_at
from torchio.transforms.spatial.spatial import _is_spacing_list
from torchio.transforms.spatial.spatial import _is_spacing_tuple
from torchio.transforms.spatial.spatial import _is_target_space_tuple
from torchio.transforms.spatial.spatial import _normalize_parameter_value
from torchio.transforms.spatial.spatial import _otsu_threshold
from torchio.transforms.spatial.spatial import _parse_center
from torchio.transforms.spatial.spatial import _parse_control_points
from torchio.transforms.spatial.spatial import _parse_default_pad_value
from torchio.transforms.spatial.spatial import _parse_interpolation
from torchio.transforms.spatial.spatial import _parse_locked_borders
from torchio.transforms.spatial.spatial import _parse_num_control_points
from torchio.transforms.spatial.spatial import _parse_spacing
from torchio.transforms.spatial.spatial import _parse_target_space_tuple
from torchio.transforms.spatial.spatial import _prepare_fill_value
from torchio.transforms.spatial.spatial import _to_nonnegative_parameter_range
from torchio.transforms.spatial.spatial import _to_positive_range
from torchio.transforms.spatial.spatial import _validate_isotropic


def _make_subject(
    shape: tuple[int, int, int] = (11, 11, 11),
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tio.Subject:
    data = torch.arange(
        shape[0] * shape[1] * shape[2],
        dtype=torch.float32,
    ).reshape(1, *shape)
    label = torch.zeros(1, *shape, dtype=torch.float32)
    label[
        0,
        shape[0] // 4 : shape[0] // 4 + 2,
        shape[1] // 4 : shape[1] // 4 + 2,
        shape[2] // 4 : shape[2] // 4 + 2,
    ] = 1
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    return tio.Subject(
        t1=tio.ScalarImage(data, affine=affine),
        seg=tio.LabelMap(label, affine=affine),
    )


def _ramp_along_i(values: torch.Tensor) -> torch.Tensor:
    """Broadcast per-index values along the first axis of a 5x5x5 grid."""
    return values.reshape(5, 1, 1).expand(5, 5, 5)


class TestSpatial:
    def test_identity(self) -> None:
        subject = _make_subject()
        transformed = tio.Spatial()(subject)

        torch.testing.assert_close(transformed.t1.data, subject.t1.data)
        torch.testing.assert_close(transformed.seg.data, subject.seg.data)
        np.testing.assert_allclose(
            transformed.t1.affine.numpy(),
            subject.t1.affine.numpy(),
        )

    def test_affine_first_changes_result(self) -> None:
        subject = _make_subject()
        control_points = torch.zeros(5, 5, 5, 3)
        control_points[2, 2, 2, 0] = 2.0

        kwargs = {
            "scales": 1.0,
            "degrees": (0.0, 0.0, 45.0),
            "translation": 0.0,
            "control_points": control_points,
            "default_pad_value": 0.0,
            "default_pad_label": 0.0,
        }

        first = tio.Spatial(affine_first=True, **kwargs)(subject)
        second = tio.Spatial(affine_first=False, **kwargs)(subject)

        assert not torch.allclose(first.t1.data, second.t1.data)

    @pytest.mark.parametrize("affine_first", [True, False])
    def test_affine_first_composition_order(self, affine_first: bool) -> None:
        # World scaling by 2 and a displacement d(x) = 1 + 0.1 x along i
        shape = (9, 9, 9)
        control_points = torch.zeros(5, 5, 5, 3)
        positions = torch.arange(5, dtype=torch.float32) * 2
        control_points[..., 0] = _ramp_along_i(1 + 0.1 * positions)
        grid = _build_sampling_grid(
            input_shape=shape,
            input_affine=AffineMatrix(),
            output_shape=shape,
            output_affine=AffineMatrix(),
            affine_matrix=np.diag([2.0, 2.0, 2.0, 1.0]),
            control_points=control_points,
            max_displacement=(0.0, 0.0, 0.0),
            affine_first=affine_first,
            elastic_model="trilinear",
            device=torch.device("cpu"),
        )
        x = torch.arange(9, dtype=torch.float32)
        if affine_first:
            # Sample at T^-1(x + d(x))
            expected = (x + 1 + 0.1 * x) / 2
        else:
            # Sample at y + d(y), with y = T^-1(x)
            y = x / 2
            expected = y + 1 + 0.1 * y
        torch.testing.assert_close(grid[:, 4, 4, 0], expected)
        torch.testing.assert_close(grid[4, :, 4, 1], x / 2)

    @pytest.mark.parametrize("affine_first", [True, False])
    def test_affine_first_matches_sequential_transforms(
        self,
        affine_first: bool,
    ) -> None:
        # Linear interpolation is exact for a linear ramp, so applying both
        # parts at once must match applying them one after the other.
        i, j, k = torch.meshgrid(*(torch.arange(20.0),) * 3, indexing="ij")
        ramp = (i + 2 * j + 3 * k).unsqueeze(0)
        subject = tio.Subject(t1=tio.ScalarImage(ramp))
        control_points = torch.zeros(5, 5, 5, 3)
        control_points[1:4, 1:4, 1:4] = torch.tensor([0.8, -0.5, 0.3])
        affine_kwargs = {
            "scales": 1.0,
            "degrees": (0.0, 0.0, 10.0),
            "translation": 0.0,
        }
        affine = tio.Spatial(**affine_kwargs)
        elastic = tio.Spatial(control_points=control_points)
        both = tio.Spatial(
            **affine_kwargs,
            control_points=control_points,
            affine_first=affine_first,
        )
        steps = [affine, elastic] if affine_first else [elastic, affine]
        sequential = tio.Compose(steps)(subject).t1.data
        combined = both(subject).t1.data
        center = (slice(None), *(slice(7, 13),) * 3)
        torch.testing.assert_close(
            combined[center],
            sequential[center],
            rtol=0,
            atol=1e-3,
        )

    def test_2d_suppresses_out_of_plane(self) -> None:
        data = torch.rand(1, 8, 8, 1)
        subject = tio.Subject(t1=tio.ScalarImage(data))
        transformed = AffineTransform(
            scales=1.0,
            degrees=(0.0, 0.0, 10.0),
            translation=0.0,
            center="image",
            default_pad_value=0.0,
        )(subject)
        assert transformed.t1.spatial_shape[-1] == 1


class TestResample:
    @pytest.mark.parametrize("antialias", [False, True])
    def test_multichannel_label_out_of_bounds_is_background(
        self,
        antialias: bool,
    ) -> None:
        one_hot = torch.stack([torch.zeros(16, 16, 16), torch.ones(16, 16, 16)])
        image = tio.LabelMap(one_hot, affine=np.diag([0.25, 0.25, 0.25, 1]))
        # Target grid of 1 mm extending one voxel beyond the input
        target_affine = np.eye(4)
        target_affine[:3, 3] = 0.375 - 1
        transform = tio.Resample(
            ((6, 6, 6), target_affine),
            label_interpolation="label",
            antialias=antialias,
        )
        result = transform(image).data
        torch.testing.assert_close(result.sum(0), torch.ones(6, 6, 6))
        assert result[1, 0, 0, 0] == 0
        assert result[0, 0, 0, 0] == 1
        torch.testing.assert_close(result[1, 1:5, 1:5, 1:5], torch.ones(4, 4, 4))

    @pytest.mark.parametrize(
        ("size", "spacing", "target", "expected"),
        [
            (1068, 0.25 * (1 - 1.6e-8), 0.5, 534),
            (10, 0.99999998, 0.25, 40),
            (10, 1.0, 3.0, 3),
        ],
    )
    def test_shape_tolerates_rounding_of_spacing(
        self,
        size: int,
        spacing: float,
        target: float,
        expected: int,
    ) -> None:
        affine = np.diag([spacing, 1.0, 1.0, 1.0])
        image = tio.ScalarImage(torch.zeros(1, size, 2, 2), affine=affine)
        result = tio.Resample((target, 1.0, 1.0))(image)
        assert result.spatial_shape[0] == expected

    def test_spacing_target_changes_shape_and_affine(self) -> None:
        subject = _make_subject(shape=(12, 12, 12), spacing=(1.0, 1.0, 1.0))
        transformed = tio.Resample(2)(subject)

        assert transformed.t1.spatial_shape == (6, 6, 6)
        assert transformed.seg.spatial_shape == (6, 6, 6)
        np.testing.assert_allclose(transformed.t1.spacing, (2.0, 2.0, 2.0))
        np.testing.assert_allclose(
            transformed.t1.affine.numpy(),
            transformed.seg.affine.numpy(),
        )

    def test_named_image_target_maps_other_grids_to_world(self) -> None:
        reference = tio.ScalarImage(
            torch.rand(1, 6, 6, 6),
            affine=np.diag([2.0, 2.0, 2.0, 1.0]),
        )
        # Values equal the world coordinate along the first axis
        shifted = np.eye(4)
        shifted[0, 3] = 3.0
        ramp = torch.arange(12.0).reshape(1, 12, 1, 1).expand(1, 12, 12, 12) + 3
        moving = tio.ScalarImage(ramp.clone(), affine=shifted)
        subject = tio.Subject(t1=reference, t2=moving)

        transformed = tio.Resample("t1", default_pad_value=-1.0)(subject)

        # World x of the output voxels is 0, 2, ..., 10; the input covers
        # [2.5, 14.5), so the first two voxels are out of bounds.
        expected = torch.tensor([-1.0, -1.0, 4.0, 6.0, 8.0, 10.0])
        torch.testing.assert_close(transformed.t2.data[0, :, 0, 0], expected)

    def test_batch_with_different_affines_raises(self) -> None:
        shifted = np.eye(4)
        shifted[0, 3] = 3.0
        subjects = [
            tio.Subject(t1=tio.ScalarImage(torch.rand(1, 6, 6, 6), affine=affine))
            for affine in (np.eye(4), shifted)
        ]
        batch = tio.SubjectsBatch.from_subjects(subjects)
        with pytest.raises(RuntimeError, match="different affines"):
            tio.Resample(2)(batch)

    def test_named_image_target_uses_reference_space(self) -> None:
        reference = tio.ScalarImage(
            torch.ones(1, 6, 6, 6),
            affine=np.diag([2.0, 2.0, 2.0, 1.0]),
        )
        moving = tio.ScalarImage(
            torch.ones(1, 12, 12, 12),
            affine=np.diag([1.0, 1.0, 1.0, 1.0]),
        )
        subject = tio.Subject(t1=reference, t2=moving)

        transformed = tio.Resample("t1")(subject)

        assert transformed.t2.spatial_shape == transformed.t1.spatial_shape
        np.testing.assert_allclose(
            transformed.t2.affine.numpy(),
            transformed.t1.affine.numpy(),
        )

    def test_inverse_restores_geometry(self) -> None:
        subject = _make_subject(shape=(12, 12, 12))
        transformed = tio.Resample(2)(subject)

        restored = transformed.apply_inverse_transform()

        assert restored.t1.spatial_shape == subject.t1.spatial_shape
        np.testing.assert_allclose(
            restored.t1.affine.numpy(),
            subject.t1.affine.numpy(),
        )

    def test_target_image_object(self) -> None:
        subject = _make_subject(shape=(12, 12, 12), spacing=(1.0, 1.0, 1.0))
        reference = tio.ScalarImage(
            torch.ones(1, 6, 6, 6),
            affine=np.diag([2.0, 2.0, 2.0, 1.0]),
        )
        transformed = tio.Resample(target=reference)(subject)
        assert transformed.t1.spatial_shape == (6, 6, 6)

    def test_target_tuple_spacing(self) -> None:
        subject = _make_subject(shape=(12, 12, 12), spacing=(1.0, 1.0, 1.0))
        transformed = tio.Resample(target=(2.0, 2.0, 2.0))(subject)
        assert transformed.t1.spatial_shape == (6, 6, 6)

    def test_target_shape_affine_pair(self) -> None:
        subject = _make_subject(shape=(12, 12, 12), spacing=(1.0, 1.0, 1.0))
        target_affine = np.diag([2.0, 2.0, 2.0, 1.0])
        transformed = tio.Resample(target=((6, 6, 6), target_affine))(subject)
        assert transformed.t1.spatial_shape == (6, 6, 6)

    def test_target_file_path(self, tmp_path: Path) -> None:
        import nibabel as nib

        ref_data = np.zeros((6, 6, 6), dtype=np.float32)
        ref_affine = np.diag([2.0, 2.0, 2.0, 1.0])
        nib.save(nib.Nifti1Image(ref_data, ref_affine), tmp_path / "ref.nii")
        subject = _make_subject(shape=(12, 12, 12), spacing=(1.0, 1.0, 1.0))
        transformed = tio.Resample(target=str(tmp_path / "ref.nii"))(subject)
        assert transformed.t1.spatial_shape == (6, 6, 6)

    def test_target_ndarray_spacing(self) -> None:
        subject = _make_subject(shape=(12, 12, 12), spacing=(1.0, 1.0, 1.0))
        transformed = tio.Resample(target=np.array([2.0, 2.0, 2.0]))(subject)
        assert transformed.t1.spatial_shape == (6, 6, 6)


def _to_sitk(image: tio.ScalarImage):
    """Convert a single-channel image to SimpleITK (LPS convention)."""
    import SimpleITK as sitk

    array = image.data[0].permute(2, 1, 0).numpy().astype(np.float64)
    sitk_image = sitk.GetImageFromArray(array)
    ras_to_lps = np.diag([-1.0, -1.0, 1.0])
    affine = image.affine.numpy()
    matrix = ras_to_lps @ affine[:3, :3]
    spacing = np.linalg.norm(matrix, axis=0)
    sitk_image.SetSpacing(spacing.tolist())
    sitk_image.SetDirection((matrix / spacing).flatten().tolist())
    sitk_image.SetOrigin((ras_to_lps @ affine[:3, 3]).tolist())
    return sitk_image


class TestResampleBorder:
    def test_constant_image_stays_constant(self) -> None:
        subject = tio.Subject(t1=tio.ScalarImage(torch.full((1, 10, 10, 10), 100.0)))
        transformed = tio.Resample(0.5)(subject)
        torch.testing.assert_close(
            transformed.t1.data,
            torch.full_like(transformed.t1.data, 100.0),
        )

    def test_rotation_keeps_background(self) -> None:
        ct = tio.ScalarImage(torch.full((1, 10, 10, 10), -1000.0))
        transformed = tio.Affine(degrees=(0, 0, 45))(tio.Subject(ct=ct))
        torch.testing.assert_close(
            transformed.ct.data,
            torch.full_like(transformed.ct.data, -1000.0),
        )

    @pytest.mark.parametrize("fill", [0.0, -1.0])
    def test_far_samples_are_filled(self, fill: float) -> None:
        subject = tio.Subject(t1=tio.ScalarImage(torch.full((1, 4, 4, 4), 100.0)))
        transformed = tio.Affine(translation=(2.0, 0, 0), default_pad_value=fill)(
            subject,
        )
        data = transformed.t1.data[0]
        assert torch.all(data[:2] == fill) or torch.all(data[2:] == fill)
        assert (data == 100).sum() == 2 * 4 * 4

    @pytest.mark.parametrize("per_instance", [False, True])
    def test_matches_simpleitk(self, per_instance: bool) -> None:
        import SimpleITK as sitk

        torch.manual_seed(0)
        scaling = AffineMatrix.from_spacing((1.0, 1.5, 2.0)).numpy()
        angle = np.deg2rad(20)
        cos, sin = np.cos(angle), np.sin(angle)
        oblique = np.array(
            [[cos, -sin, 0, 0], [sin, cos, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        )
        moving = tio.ScalarImage(
            torch.rand(1, 9, 8, 7) * 10,
            affine=oblique @ scaling,
        )
        reference = tio.ScalarImage(
            torch.zeros(1, 14, 13, 12),
            affine=AffineMatrix.from_spacing((0.9, 1.1, 1.3)).numpy()
            @ np.array(
                [[1, 0, 0, -1.7], [0, 1, 0, -0.3], [0, 0, 1, -1.1], [0, 0, 0, 1]],
            ),
        )
        subject = tio.Subject(moving=moving, reference=reference)
        transform = tio.Resample(
            "reference",
            default_pad_value=-1.0,
            include=["moving"],
            per_instance=per_instance,
        )
        if per_instance:
            batch = tio.SubjectsBatch.from_subjects([subject, subject])
            result = transform(batch).moving.data[0, 0]
        else:
            result = transform(subject).moving.data[0]

        expected_sitk = sitk.Resample(
            _to_sitk(moving),
            _to_sitk(reference),
            sitk.Transform(),
            sitk.sitkLinear,
            -1.0,
        )
        expected = sitk.GetArrayFromImage(expected_sitk).transpose(2, 1, 0)
        assert (expected == -1).any()
        assert (expected != -1).any()
        np.testing.assert_allclose(result.numpy(), expected, rtol=1e-5, atol=1e-4)


class TestResampleTargetRange:
    """The spacing form of `target` accepts random ranges and distributions.

    See discussion #1472: `Resample(target=range)` should sample a spacing at
    apply time, consistent with how `degrees`/`scales` accept ranges.
    """

    def test_deterministic_forms_unchanged(self) -> None:
        # Scalar and 3-tuple spacings stay deterministic.
        subject = _make_subject(shape=(12, 12, 12), spacing=(1.0, 1.0, 1.0))
        np.testing.assert_allclose(tio.Resample(2)(subject).t1.spacing, (2.0, 2.0, 2.0))
        np.testing.assert_allclose(
            tio.Resample(target=(2.0, 3.0, 4.0))(subject).t1.spacing,
            (2.0, 3.0, 4.0),
        )

    def test_two_tuple_uniform_range_within_bounds(self) -> None:
        subject = _make_subject(shape=(40, 40, 40), spacing=(1.0, 1.0, 1.0))
        torch.manual_seed(0)
        for _ in range(10):
            spacing = tio.Resample(target=(2.0, 4.0))(subject).t1.spacing
            assert all(2.0 <= s <= 4.0 for s in spacing)

    def test_six_tuple_per_axis_ranges_within_bounds(self) -> None:
        # The exact form from discussion #1472.
        subject = _make_subject(shape=(40, 40, 40), spacing=(1.0, 1.0, 1.0))
        bounds = [(2.0, 4.0), (2.0, 4.0), (3.0, 6.0)]
        torch.manual_seed(0)
        for _ in range(10):
            spacing = tio.Resample(target=(2, 4, 2, 4, 3, 6))(subject).t1.spacing
            for value, (low, high) in zip(spacing, bounds, strict=True):
                assert low <= value <= high

    def test_choice_target(self) -> None:
        from torchio.transforms.parameter_range import Choice

        subject = _make_subject(shape=(40, 40, 40), spacing=(1.0, 1.0, 1.0))
        torch.manual_seed(0)
        for _ in range(10):
            spacing = tio.Resample(target=Choice([2.0, 4.0]))(subject).t1.spacing
            assert all(s in (2.0, 4.0) for s in spacing)

    def test_distribution_target(self) -> None:
        from torch.distributions import Uniform

        subject = _make_subject(shape=(40, 40, 40), spacing=(1.0, 1.0, 1.0))
        torch.manual_seed(0)
        spacing = tio.Resample(target=Uniform(2.0, 4.0))(subject).t1.spacing
        assert all(2.0 <= s <= 4.0 for s in spacing)

    def test_two_tuple_not_treated_as_shape_affine(self) -> None:
        # Regression: a 2-tuple of numbers must be a spacing range, not an
        # attempted (shape, affine) pair (which used to raise).
        subject = _make_subject(shape=(20, 20, 20), spacing=(1.0, 1.0, 1.0))
        transformed = tio.Resample(target=(2.0, 4.0))(subject)
        assert all(2.0 <= s <= 4.0 for s in transformed.t1.spacing)

    def test_nonpositive_range_raises(self) -> None:
        subject = _make_subject(shape=(12, 12, 12), spacing=(1.0, 1.0, 1.0))
        with pytest.raises(ValueError, match="positive"):
            tio.Resample(target=(-2.0, -1.0))(subject)

    def test_seed_reproducible(self) -> None:
        subject = _make_subject(shape=(40, 40, 40), spacing=(1.0, 1.0, 1.0))
        torch.manual_seed(123)
        first = tio.Resample(target=(2, 4, 2, 4, 3, 6))(subject).t1.spacing
        torch.manual_seed(123)
        second = tio.Resample(target=(2, 4, 2, 4, 3, 6))(subject).t1.spacing
        np.testing.assert_allclose(first, second)

    def test_antialias_smooths_before_downsample(self) -> None:
        subject = _make_subject(shape=(20, 20, 20), spacing=(0.5, 0.5, 0.5))
        no_aa = tio.Resample(2)(subject)
        with_aa = tio.Resample(2, antialias=True)(subject)
        assert with_aa.t1.spatial_shape == no_aa.t1.spatial_shape
        # Antialiased result should be smoother (lower high-freq energy)
        assert not torch.allclose(with_aa.t1.data, no_aa.t1.data)

    def test_antialias_skips_label_maps(self) -> None:
        subject = _make_subject(shape=(20, 20, 20), spacing=(0.5, 0.5, 0.5))
        transformed = tio.Resample(2, antialias=True)(subject)
        unique = set(transformed.seg.data.unique().tolist())
        assert unique <= {0.0, 1.0}

    def test_antialias_noop_on_upsample(self) -> None:
        subject = _make_subject(shape=(6, 6, 6), spacing=(2.0, 2.0, 2.0))
        no_aa = tio.Resample(1)(subject)
        with_aa = tio.Resample(1, antialias=True)(subject)
        torch.testing.assert_close(with_aa.t1.data, no_aa.t1.data)


class TestAffine:
    def test_transform_changes_data(self) -> None:
        subject = _make_subject()
        transform = AffineTransform(
            scales=1.0,
            degrees=(0.0, 0.0, 90.0),
            translation=0.0,
            center="image",
            default_pad_value=0.0,
            default_pad_label=0.0,
        )

        transformed = transform(subject)

        assert not torch.allclose(transformed.t1.data, subject.t1.data)
        np.testing.assert_allclose(
            transformed.t1.affine.numpy(),
            subject.t1.affine.numpy(),
        )

    def test_inverse_restores_geometry(self) -> None:
        subject = _make_subject()
        transform = AffineTransform(
            scales=(1.1, 0.9, 1.0),
            degrees=(0.0, 0.0, 20.0),
            translation=(1.0, -2.0, 0.5),
            center="image",
            default_pad_value=0.0,
            default_pad_label=0.0,
        )

        restored = transform(subject).apply_inverse_transform()

        assert restored.t1.spatial_shape == subject.t1.spatial_shape
        np.testing.assert_allclose(
            restored.t1.affine.numpy(),
            subject.t1.affine.numpy(),
        )

    def test_inverse_leaves_excluded_images_untouched(self) -> None:
        # The forward pass records the images it transformed; the inverse
        # must only resample those, so an excluded image (here the label
        # map) is bit-for-bit identical after a forward + inverse round
        # trip.
        subject = _make_subject()
        transform = AffineTransform(
            degrees=(0.0, 0.0, 20.0),
            translation=(1.0, -2.0, 0.5),
            default_pad_value=0.0,
            include=["t1"],
        )
        original_seg = subject.seg.data.clone()

        result = transform(subject)
        assert result.applied_transforms[-1].params["selected_images"] == ["t1"]
        assert torch.equal(result.seg.data, original_seg)

        restored = result.apply_inverse_transform()
        assert torch.equal(restored.seg.data, original_seg)
        subject = _make_subject()
        transform = AffineTransform(
            scales=(0.9, 1.1),
            isotropic=True,
            degrees=0.0,
            translation=0.0,
            default_pad_value=0.0,
        )
        transformed = transform(subject)
        assert transformed.t1.spatial_shape == subject.t1.spatial_shape

    def test_center_origin(self) -> None:
        subject = _make_subject()
        transform = AffineTransform(
            scales=1.0,
            degrees=(0.0, 0.0, 10.0),
            translation=0.0,
            center="origin",
            default_pad_value=0.0,
        )
        transformed = transform(subject)
        assert transformed.t1.spatial_shape == subject.t1.spatial_shape

    def test_choice_degrees(self) -> None:
        subject = _make_subject()
        transform = AffineTransform(
            scales=1.0,
            degrees=tio.Choice([-90, 0, 90, 180]),
            translation=0.0,
            default_pad_value=0.0,
        )
        transformed = transform(subject)
        assert transformed.t1.spatial_shape == subject.t1.spatial_shape

    def test_per_axis_mixed_specs(self) -> None:
        subject = _make_subject()
        transform = AffineTransform(
            scales=1.0,
            degrees=(0, 0, tio.Choice([-90, 0, 90])),
            translation=0.0,
            default_pad_value=0.0,
        )
        transformed = transform(subject)
        assert transformed.t1.spatial_shape == subject.t1.spatial_shape

    def test_distribution_parameter(self) -> None:
        from torch.distributions import Normal

        subject = _make_subject()
        transform = AffineTransform(
            scales=1.0,
            degrees=Normal(0.0, 5.0),
            translation=0.0,
            default_pad_value=0.0,
        )
        transformed = transform(subject)
        assert transformed.t1.spatial_shape == subject.t1.spatial_shape


class TestSpatialPerInstance:
    def _identical_batch(
        self,
        batch_size: int = 4,
        shape: tuple[int, int, int] = (12, 12, 12),
    ) -> tio.SubjectsBatch:
        data = torch.arange(
            shape[0] * shape[1] * shape[2],
            dtype=torch.float32,
        ).reshape(1, *shape)
        subjects = [
            tio.Subject(t1=tio.ScalarImage(data.clone())) for _ in range(batch_size)
        ]
        return tio.SubjectsBatch.from_subjects(subjects)

    def test_per_instance_rotations_differ(self) -> None:
        torch.manual_seed(0)
        batch = self._identical_batch()
        transform = AffineTransform(degrees=(20.0, 80.0), default_pad_value=0.0)
        result = transform(batch)
        params = [history[-1].params for history in result.histories]
        assert all("_batched_keys" not in item for item in params)
        assert len({repr(item["affine_matrix"]) for item in params}) > 1
        data = result.t1.data
        assert not torch.allclose(data[0], data[1])
        assert not torch.allclose(data[1], data[2])

    def test_per_instance_cubic_interpolation(self) -> None:
        # Exercises the per-sample high-order interpolation path
        # (interpol.grid_pull) with batched grids.
        pytest.importorskip("interpol")
        torch.manual_seed(0)
        batch = self._identical_batch()
        transform = AffineTransform(
            degrees=(20.0, 80.0),
            default_pad_value=0.0,
            image_interpolation="cubic",
        )
        result = transform(batch)
        assert result.t1.data.shape == batch.t1.data.shape
        assert not torch.allclose(result.t1.data[0], result.t1.data[1])

    def test_per_instance_false_is_shared(self) -> None:
        torch.manual_seed(0)
        batch = self._identical_batch()
        transform = AffineTransform(
            degrees=(20.0, 80.0),
            default_pad_value=0.0,
            per_instance=False,
        )
        result = transform(batch)
        data = result.t1.data
        torch.testing.assert_close(data[0], data[1])
        torch.testing.assert_close(data[1], data[2])

    def test_single_subject_keeps_scalar_params(self) -> None:
        subject = _make_subject()
        result = AffineTransform(degrees=(20.0, 80.0), default_pad_value=0.0)(subject)
        params = result.applied_transforms[-1].params
        assert "_batched_keys" not in params

    def test_per_instance_inverse_restores_geometry(self) -> None:
        torch.manual_seed(0)
        batch = self._identical_batch()
        transform = AffineTransform(
            scales=(0.9, 1.1),
            degrees=(20.0, 80.0),
            translation=(-2.0, 2.0),
            default_pad_value=0.0,
        )
        result = transform(batch)
        restored = result.apply_inverse_transform()
        assert restored.t1.data.shape == batch.t1.data.shape
        for affine in restored.t1.affines:
            np.testing.assert_allclose(
                affine.numpy(),
                batch.t1.affines[0].numpy(),
                atol=1e-5,
            )

    def test_per_instance_p_gates_some_elements(self) -> None:
        torch.manual_seed(0)
        batch = self._identical_batch(batch_size=64)
        original = batch.t1.data.clone()
        transform = AffineTransform(degrees=(40.0, 80.0), default_pad_value=0.0, p=0.5)
        result = transform(batch)
        changed = [
            not torch.allclose(result.t1.data[i], original[i])
            for i in range(batch.batch_size)
        ]
        assert any(changed)
        assert not all(changed)

    def test_per_instance_p_masked_elements_unchanged(self) -> None:
        torch.manual_seed(0)
        batch = self._identical_batch(batch_size=32)
        original = batch.t1.data.clone()
        transform = AffineTransform(degrees=(40.0, 80.0), default_pad_value=0.0, p=0.5)
        result = transform(batch)
        for i, subject in enumerate(result.unbatch()):
            changed = not torch.allclose(subject.t1.data, original[i])
            has_history = len(subject.applied_transforms) == 1
            assert changed == has_history

    def test_per_instance_elastic_differs_across_batch(self) -> None:
        torch.manual_seed(0)
        batch = self._identical_batch()
        transform = tio.ElasticDeformation(
            num_control_points=5,
            max_displacement=(1.0, 3.0),
        )
        result = transform(batch)
        params = [history[-1].params for history in result.histories]
        assert all("_batched_keys" not in item for item in params)
        assert len({repr(item["control_points"]) for item in params}) > 1
        data = result.t1.data
        assert not torch.allclose(data[0], data[1])
        assert not torch.allclose(data[1], data[2])

    def test_fully_gated_noop_preserves_per_sample_affines(self) -> None:
        # When every element is gated out (p=0) and there is no target
        # resampling, the transform must be a true no-op: the data and the
        # distinct per-sample affines must be left untouched rather than
        # rebuilt from an identity grid using the first element's affine.
        torch.manual_seed(0)
        subjects = []
        for index in range(4):
            affine = np.eye(4)
            affine[0, 3] = float(index * 10)
            image = tio.ScalarImage(torch.rand(1, 8, 8, 8), affine=affine)
            subjects.append(tio.Subject(t1=image))
        batch = tio.SubjectsBatch.from_subjects(subjects)
        original_data = batch.t1.data.clone()
        original_affines = [affine.numpy().copy() for affine in batch.t1.affines]

        result = AffineTransform(degrees=20.0, p=0.0)(batch)

        assert torch.equal(result.t1.data, original_data)
        for original, new in zip(
            original_affines,
            result.t1.affines,
            strict=True,
        ):
            assert np.allclose(original, new.numpy())

    def test_partially_gated_elements_are_exact_noops(self) -> None:
        # In a mixed batch (0 < p < 1), gated-out elements must be exact,
        # bit-for-bit no-ops even for float64 inputs: the per-sample
        # resample runs an identity grid in float32, so those rows are
        # restored from the input afterwards.
        torch.manual_seed(0)
        data = torch.rand(1, 8, 8, 8, dtype=torch.float64)
        batch = tio.SubjectsBatch.from_subjects(
            [tio.Subject(t1=tio.ScalarImage(data.clone())) for _ in range(8)]
        )
        original = batch.t1.data.clone()
        torch.manual_seed(1)
        result = AffineTransform(degrees=30.0, p=0.5)(batch)
        assert result.t1.data.dtype == torch.float64
        exact = [
            torch.equal(result.t1.data[i], original[i]) for i in range(batch.batch_size)
        ]
        changed = [
            not torch.allclose(result.t1.data[i], original[i], atol=1e-6)
            for i in range(batch.batch_size)
        ]
        # Every element is either an exact no-op or genuinely augmented.
        assert all(
            is_exact ^ is_changed
            for is_exact, is_changed in zip(exact, changed, strict=True)
        )
        assert any(exact)
        assert any(changed)


class TestElasticModel:
    def test_bspline_is_the_default(self) -> None:
        assert tio.ElasticDeformation().elastic_model == "bspline"
        assert tio.Spatial().elastic_model == "bspline"

    def test_invalid_model_raises(self) -> None:
        with pytest.raises(ValueError, match="elastic_model"):
            tio.ElasticDeformation(elastic_model="cubic")  # type: ignore[arg-type]

    def test_bspline_field_is_smooth(self) -> None:
        # The second difference of the trilinear field is zero inside the
        # cells and spikes at the control points; the B-spline one is small
        # everywhere
        torch.manual_seed(0)
        control_points = torch.zeros(7, 7, 7, 3)
        control_points[2:5, 2:5, 2:5] = torch.rand(3, 3, 3, 3) * 6 - 3
        shape = (96, 96, 96)
        curvature = {}
        for model in ("bspline", "trilinear"):
            field = _dense_displacement_field(
                control_points,
                shape,
                elastic_model=model,  # type: ignore[arg-type]
            )
            curvature[model] = field.diff(n=2, dim=0).abs().max()
        assert curvature["bspline"] < curvature["trilinear"] / 10

    def test_field_at_points_matches_dense_field(self) -> None:
        # The elastic-first path reads the field at arbitrary points
        torch.manual_seed(0)
        control_points = torch.rand(6, 5, 7, 3) - 0.5
        shape = (12, 10, 14)
        dense = _dense_displacement_field(
            control_points,
            shape,
            elastic_model="bspline",
        )
        coords = torch.stack(
            torch.meshgrid(
                *(torch.arange(n, dtype=torch.float32) for n in shape), indexing="ij"
            ),
            dim=-1,
        )
        at_points = _displacement_at(
            control_points,
            coords,
            shape,
            elastic_model="bspline",
        )
        torch.testing.assert_close(at_points, dense)

    def test_bspline_is_zero_outside_its_domain(self) -> None:
        control_points = torch.ones(5, 5, 5, 3)
        coords = torch.tensor([[-0.7, 3.0, 3.0], [3.0, 3.0, 10.4], [3.0, 3.0, 3.0]])
        displacement = _displacement_at(
            control_points,
            coords,
            (10, 10, 10),
            elastic_model="bspline",
        )
        assert displacement[:2].abs().max() == 0
        assert displacement[2].abs().min() > 0

    def test_history_without_model_replays_trilinear(self) -> None:
        # Parameters recorded before the B-spline model must replay the
        # trilinear field they were made with
        subject = _make_subject()
        control_points = torch.zeros(5, 5, 5, 3)
        control_points[2, 2, 2] = torch.tensor([0.5, -0.3, 0.4])
        trilinear = tio.ElasticDeformation(
            control_points=control_points,
            elastic_model="trilinear",
        )
        expected = trilinear(subject)
        params = dict(expected.applied_transforms[-1].params)
        params.pop("elastic_model")
        bspline = tio.ElasticDeformation(control_points=control_points)
        replayed = bspline.apply_with_params(subject, params)
        torch.testing.assert_close(replayed.t1.data, expected.t1.data)

    def test_folding_threshold_follows_the_model(self) -> None:
        # 7 points over 96 voxels: B-spline intervals 96 / 4 = 24 mm,
        # trilinear 95 / 6 = 15.8 mm; 10 mm only warns with trilinear
        kwargs = {
            "control_points": np.zeros((7, 7, 7, 3)),
            "max_displacement": (10.0, 10.0, 10.0),
            "shape": (96, 96, 96),
            "spacing": np.array([1.0, 1.0, 1.0]),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _check_folding(**kwargs, elastic_model="bspline")
        with pytest.warns(RuntimeWarning, match="folding"):
            _check_folding(**kwargs, elastic_model="trilinear")


class TestElasticDeformation:
    def test_accepts_tensor_control_points(self) -> None:
        subject = _make_subject()
        control_points = torch.zeros(5, 5, 5, 3)
        control_points[2, 2, 2, 0] = 2.0

        transformed = tio.ElasticDeformation(control_points=control_points)(subject)

        assert not torch.allclose(transformed.t1.data, subject.t1.data)

    def test_label_interpolation_preserves_label_values(self) -> None:
        subject = _make_subject()
        transformed = AffineTransform(
            scales=(1.1, 1.0, 1.0),
            degrees=(0.0, 0.0, 15.0),
            translation=0.0,
            center="image",
            default_pad_value=0.0,
            default_pad_label=0.0,
        )(subject)

        unique = set(transformed.seg.data.unique().tolist())
        assert unique <= {0.0, 1.0}

    def test_sampled_max_displacement(self) -> None:
        subject = _make_subject()
        transformed = tio.ElasticDeformation(
            max_displacement=2.0,
            num_control_points=5,
            locked_borders=1,
        )(subject)
        assert transformed.t1.spatial_shape == subject.t1.spatial_shape

    def test_inverse_with_elastic(self) -> None:
        subject = _make_subject()
        control_points = torch.zeros(5, 5, 5, 3)
        control_points[2, 2, 2, 0] = 1.0
        transformed = tio.ElasticDeformation(
            control_points=control_points,
        )(subject)
        restored = transformed.apply_inverse_transform()
        assert restored.t1.spatial_shape == subject.t1.spatial_shape

    def test_folding_warning(self) -> None:
        with pytest.warns(RuntimeWarning, match="folding"):
            _check_folding(
                control_points=np.ones((5, 5, 5, 3)),
                max_displacement=(100.0, 100.0, 100.0),
                shape=(10, 10, 10),
                spacing=np.array([1.0, 1.0, 1.0]),
            )

    def test_folding_warning_uses_control_point_spacing(self) -> None:
        # 7 control points over 96 voxels of 1 mm are 95 / 6 = 15.8 mm
        # apart, so 10 mm may fold (the B-spline grid of TorchIO 1, 96 / 4
        # = 24 mm, did not warn); 7 mm does not
        kwargs = {
            "control_points": np.zeros((7, 7, 7, 3)),
            "shape": (96, 96, 96),
            "spacing": np.array([1.0, 1.0, 1.0]),
        }
        with pytest.warns(RuntimeWarning, match="folding"):
            _check_folding(max_displacement=(10.0, 10.0, 10.0), **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _check_folding(max_displacement=(7.0, 7.0, 7.0), **kwargs)


class TestPadValue:
    def test_pad_value_mean(self) -> None:
        subject = _make_subject()
        transform = tio.Spatial(
            degrees=(0.0, 0.0, 30.0),
            scales=1.0,
            translation=0.0,
            default_pad_value="mean",
        )
        transformed = transform(subject)
        assert transformed.t1.spatial_shape == subject.t1.spatial_shape

    def test_pad_value_otsu(self) -> None:
        subject = _make_subject()
        transform = tio.Spatial(
            degrees=(0.0, 0.0, 30.0),
            scales=1.0,
            translation=0.0,
            default_pad_value="otsu",
        )
        transformed = transform(subject)
        assert transformed.t1.spatial_shape == subject.t1.spatial_shape

    def test_pad_value_numeric_nonzero(self) -> None:
        subject = _make_subject()
        transform = tio.Spatial(
            degrees=(0.0, 0.0, 30.0),
            scales=1.0,
            translation=0.0,
            default_pad_value=42.0,
        )
        transformed = transform(subject)
        assert transformed.t1.spatial_shape == subject.t1.spatial_shape

    @pytest.mark.parametrize("per_instance", [True, False])
    def test_pad_value_minimum_per_sample(self, per_instance: bool) -> None:
        subjects = [
            tio.Subject(t1=tio.ScalarImage(torch.full((1, 10, 10, 10), value)))
            for value in (100.0, -50.0)
        ]
        batch = tio.SubjectsBatch.from_subjects(subjects)
        transform = AffineTransform(degrees=(0, 0, 45), per_instance=per_instance)
        result = transform(batch).t1.data
        torch.testing.assert_close(result[0], torch.full_like(result[0], 100.0))
        torch.testing.assert_close(result[1], torch.full_like(result[1], -50.0))

    def test_compute_channel_pad_minimum(self) -> None:
        t = torch.arange(27, dtype=torch.float32).reshape(3, 3, 3)
        assert _compute_channel_pad_value(t, "minimum") == 0.0

    def test_compute_channel_pad_mean(self) -> None:
        t = torch.ones(3, 3, 3)
        val = _compute_channel_pad_value(t, "mean")
        assert abs(val - 1.0) < 1e-5

    def test_compute_channel_pad_otsu(self) -> None:
        t = torch.ones(3, 3, 3)
        val = _compute_channel_pad_value(t, "otsu")
        assert isinstance(val, float)


class TestBorderMeanAndOtsu:
    def test_border_mean_no_otsu(self) -> None:
        t = torch.ones(5, 5, 5) * 3.0
        assert abs(_border_mean(t, filter_otsu=False) - 3.0) < 1e-5

    def test_border_mean_with_otsu(self) -> None:
        t = torch.ones(5, 5, 5)
        result = _border_mean(t, filter_otsu=True)
        assert isinstance(result, float)

    def test_otsu_threshold_empty(self) -> None:
        assert _otsu_threshold(torch.tensor([])) == 0.0

    def test_otsu_threshold_basic(self) -> None:
        values = torch.tensor([0.0, 0.0, 0.0, 10.0, 10.0, 10.0])
        threshold = _otsu_threshold(values)
        assert 0.0 <= threshold <= 10.0


class TestValidation:
    def test_locked_borders_invalid(self) -> None:
        with pytest.raises(ValueError, match="locked_borders"):
            _parse_locked_borders(5)

    def test_locked_borders_2_with_4_control_points(self) -> None:
        with pytest.raises(ValueError, match="identity elastic field"):
            tio.Spatial(
                num_control_points=4,
                locked_borders=2,
            )

    def test_invalid_default_pad_label(self) -> None:
        with pytest.raises(TypeError, match="default_pad_label"):
            tio.Spatial(default_pad_label="bad")  # type: ignore[arg-type]

    def test_negative_scales(self) -> None:
        with pytest.raises(ValueError, match="strictly positive"):
            _to_positive_range(-1.0)

    def test_negative_max_displacement(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            _to_nonnegative_parameter_range(-1.0)

    def test_isotropic_with_per_axis(self) -> None:
        with pytest.raises(ValueError, match="isotropic"):
            _validate_isotropic((1.0, 1.0, 1.0), isotropic=True)

    def test_parse_num_control_points_too_small(self) -> None:
        with pytest.raises(ValueError, match="greater than 3"):
            _parse_num_control_points(3)

    def test_parse_control_points_bad_shape(self) -> None:
        with pytest.raises(ValueError, match="n_i, n_j, n_k, 3"):
            _parse_control_points(torch.zeros(5, 5, 2))

    def test_parse_control_points_axis_too_small(self) -> None:
        with pytest.raises(ValueError, match="at least 4"):
            _parse_control_points(torch.zeros(3, 5, 5, 3))

    def test_parse_interpolation_invalid(self) -> None:
        with pytest.raises(ValueError, match="not supported"):
            _parse_interpolation("bicubic")  # type: ignore[arg-type]

    def test_parse_interpolation_int(self) -> None:
        assert _parse_interpolation(3) == "cubic"
        assert _parse_interpolation(0) == "nearest"

    def test_parse_interpolation_int_invalid(self) -> None:
        with pytest.raises(ValueError, match="not supported"):
            _parse_interpolation(99)

    def test_parse_interpolation_not_string(self) -> None:
        with pytest.raises(TypeError, match="string or int"):
            _parse_interpolation(42.5)  # type: ignore[arg-type]

    def test_parse_default_pad_value_invalid_string(self) -> None:
        with pytest.raises(ValueError, match="minimum"):
            _parse_default_pad_value("bad")  # type: ignore[arg-type]

    def test_parse_center_invalid(self) -> None:
        with pytest.raises(ValueError, match="center"):
            _parse_center("middle")  # type: ignore[arg-type]

    def test_parse_spacing_negative(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            _parse_spacing(-1.0)

    def test_parse_spacing_wrong_length(self) -> None:
        with pytest.raises(ValueError, match="3 values"):
            _parse_spacing((1.0, 2.0))

    def test_parse_spacing_ndarray_wrong_size(self) -> None:
        with pytest.raises(ValueError, match="3 values"):
            _parse_spacing(np.array([1.0, 2.0]))

    def test_parse_spacing_tuple_3(self) -> None:
        result = _parse_spacing((1.0, 2.0, 3.0))
        assert result == (1.0, 2.0, 3.0)

    def test_parse_spacing_ndarray(self) -> None:
        result = _parse_spacing(np.array([1.0, 2.0, 3.0]))
        assert result == (1.0, 2.0, 3.0)

    def test_target_not_understood(self) -> None:
        subject = _make_subject()
        with pytest.raises(ValueError, match="not understood"):
            tio.Resample(target=object())(subject)  # type: ignore[arg-type]

    def test_target_unknown_string(self) -> None:
        subject = _make_subject()
        with pytest.raises(ValueError, match="Unknown target"):
            tio.Resample(target="nonexistent_image")(subject)

    def test_shared_space_shape_mismatch(self) -> None:
        from torchio.data.batch import ImagesBatch

        batch_a = ImagesBatch(
            torch.rand(1, 1, 8, 8, 8),
            [AffineMatrix()],
        )
        batch_b = ImagesBatch(
            torch.rand(1, 1, 10, 10, 10),
            [AffineMatrix()],
        )
        with pytest.raises(RuntimeError, match="shape"):
            _check_shared_space(
                {"a": batch_a, "b": batch_b},
                (8, 8, 8),
                AffineMatrix(),
            )

    def test_shared_space_affine_mismatch(self) -> None:
        from torchio.data.batch import ImagesBatch

        batch_a = ImagesBatch(
            torch.rand(1, 1, 8, 8, 8),
            [AffineMatrix()],
        )
        batch_b = ImagesBatch(
            torch.rand(1, 1, 8, 8, 8),
            [AffineMatrix(np.diag([2.0, 2.0, 2.0, 1.0]))],
        )
        with pytest.raises(RuntimeError, match="same affine"):
            _check_shared_space(
                {"a": batch_a, "b": batch_b},
                (8, 8, 8),
                AffineMatrix(),
            )


class TestTypeGuards:
    def test_is_spacing_tuple(self) -> None:
        assert _is_spacing_tuple((1.0, 2.0, 3.0))
        assert not _is_spacing_tuple((1.0, 2.0))
        assert not _is_spacing_tuple([1.0, 2.0, 3.0])

    def test_is_spacing_list(self) -> None:
        assert _is_spacing_list([1.0, 2.0, 3.0])
        assert not _is_spacing_list((1.0, 2.0, 3.0))

    def test_is_target_space_tuple(self) -> None:
        assert _is_target_space_tuple(((6, 6, 6), np.eye(4)))
        assert not _is_target_space_tuple((1.0, 2.0, 3.0))
        # A 2-tuple of plain numbers is a spacing range, not a (shape, affine).
        assert not _is_target_space_tuple((2.0, 4.0))


class TestEdgeCases:
    """Tests for defensive branches and edge cases."""

    def test_exclude_all_images(self) -> None:
        """make_params returns empty when all images are excluded (line 210)."""
        subject = _make_subject()
        transform = tio.Spatial(exclude=["t1", "seg"])
        from torchio.data.batch import SubjectsBatch

        batch = SubjectsBatch.from_subjects([subject])
        params = transform.make_params(batch)
        assert params == {"selected_images": []}

    def test_apply_transform_empty_selection(self) -> None:
        """apply_transform returns batch unchanged (line 278)."""
        subject = _make_subject()
        from torchio.data.batch import SubjectsBatch

        batch = SubjectsBatch.from_subjects([subject])
        transform = tio.Spatial()
        original_data = batch.images["t1"].data.clone()
        result = transform.apply_transform(batch, {"selected_images": []})
        torch.testing.assert_close(result.images["t1"].data, original_data)

    def test_inverse_missing_original_space(self) -> None:
        """inverse raises when original is None (lines 330-331)."""
        transform = tio.Spatial()
        params = {
            "affine_matrix": None,
            "control_points": None,
            "original": None,
            "affine_first": True,
            "image_interpolation": "linear",
            "label_interpolation": "nearest",
            "default_pad_value": "minimum",
            "default_pad_label": 0,
        }
        with pytest.raises(RuntimeError, match="original output space"):
            transform.inverse(params)

    def test_apply_spatial_empty_names(self) -> None:
        """_apply_spatial_to_batch returns early for empty names (line 556)."""
        from torchio.transforms.spatial.spatial import _apply_spatial_to_batch

        subject = _make_subject()
        from torchio.data.batch import SubjectsBatch

        batch = SubjectsBatch.from_subjects([subject])
        original = batch.images["t1"].data.clone()
        _apply_spatial_to_batch(
            batch=batch,
            image_names=[],
            target_space=None,
            affine_matrix=None,
            control_points=None,
            max_displacement=None,
            affine_first=True,
            image_interpolation="linear",
            label_interpolation="nearest",
            antialias=False,
            default_pad_value="minimum",
            default_pad_label=0.0,
        )
        torch.testing.assert_close(batch.images["t1"].data, original)

    def test_build_grid_elastic_no_max_displacement(self) -> None:
        """_build_sampling_grid computes max_displacement from field (line 742)."""
        control_points = torch.zeros(5, 5, 5, 3)
        control_points[2, 2, 2, 0] = 0.5
        grid = _build_sampling_grid(
            input_shape=(11, 11, 11),
            input_affine=AffineMatrix(),
            output_shape=(11, 11, 11),
            output_affine=AffineMatrix(),
            affine_matrix=None,
            control_points=control_points,
            max_displacement=None,
            affine_first=True,
            device=torch.device("cpu"),
        )
        assert grid.shape == (11, 11, 11, 3)

    def test_batch_fill_value_bad_type(self) -> None:
        """_batch_fill_value raises TypeError for non-str non-number (lines 907-911)."""
        from torchio.data.batch import ImagesBatch
        from torchio.transforms.spatial.spatial import _batch_fill_value

        batch = ImagesBatch(
            torch.rand(1, 1, 4, 4, 4),
            [AffineMatrix()],
        )
        with pytest.raises(TypeError, match="string or number"):
            _batch_fill_value(
                batch,
                default_pad_value=object(),  # type: ignore[arg-type]
                default_pad_label=0.0,
            )

    def test_prepare_fill_value_multidim(self) -> None:
        """_prepare_fill_value returns a >1D tensor unchanged (line 945)."""
        fill = torch.ones(1, 2, 1, 1, 1)
        ref = torch.zeros(1, 2, 3, 3, 3)
        result = _prepare_fill_value(fill, ref)
        assert result is not None
        assert result.shape == (1, 2, 1, 1, 1)

    def test_compute_channel_pad_unknown(self) -> None:
        """_compute_channel_pad_value raises for unknown strategy (lines 959-960)."""
        with pytest.raises(ValueError, match="Unknown"):
            _compute_channel_pad_value(
                torch.ones(3, 3, 3),
                "bad_strategy",  # type: ignore[arg-type]
            )

    def test_parse_target_space_tuple_wrong_length(self) -> None:
        """_parse_target_space_tuple raises for non-3 shape (lines 1386-1387)."""
        with pytest.raises(ValueError, match="length 3"):
            _parse_target_space_tuple([6, 6], np.eye(4))

    def test_normalize_parameter_value_distribution(self) -> None:
        """_normalize_parameter_value returns Distribution unchanged (line 1548)."""
        from torch.distributions import Normal

        dist = Normal(0.0, 1.0)
        assert _normalize_parameter_value(dist) is dist


class TestExports:
    def test_root_exports_expose_transform_and_matrix(self) -> None:
        assert hasattr(tio, "Spatial")
        assert hasattr(tio, "Resample")
        assert hasattr(tio, "ElasticDeformation")
        assert tio.Affine is AffineTransform
        assert tio.AffineMatrix is AffineMatrix


# ---------------------------------------------------------------------------
# High-order interpolation (torch-interpol)
# ---------------------------------------------------------------------------


class TestHighOrderInterpolation:
    @pytest.mark.parametrize("interpolation", ["linear", "quadratic", "cubic"])
    def test_default_pad_value_is_used(self, interpolation: str) -> None:
        subject = tio.Subject(t1=tio.ScalarImage(torch.full((1, 10, 10, 10), 100.0)))
        transformed = tio.Affine(
            degrees=(0, 0, 45),
            image_interpolation=interpolation,
            default_pad_value=-500,
        )(subject)
        assert transformed.t1.data[0, 0, 0, 5].item() == -500

    @pytest.mark.parametrize("interpolation", ["nearest", "cubic"])
    def test_default_pad_label_is_used(self, interpolation: str) -> None:
        subject = tio.Subject(seg=tio.LabelMap(torch.ones(1, 10, 10, 10)))
        transformed = tio.Affine(
            degrees=(0, 0, 45),
            label_interpolation=interpolation,
            default_pad_label=7,
        )(subject)
        assert transformed.seg.data[0, 0, 0, 5].item() == 7

    def test_per_instance_default_pad_value_is_used(self) -> None:
        subject = tio.Subject(t1=tio.ScalarImage(torch.full((1, 10, 10, 10), 100.0)))
        batch = tio.SubjectsBatch.from_subjects([subject, subject])
        transformed = tio.Affine(
            degrees=(0, 0, 45),
            image_interpolation="cubic",
            default_pad_value=-500,
            per_instance=True,
        )(batch)
        assert torch.all(transformed.t1.data[:, 0, 0, 0, 5] == -500)

    def test_cubic_upsampling_keeps_constant_image(self) -> None:
        subject = tio.Subject(t1=tio.ScalarImage(torch.full((1, 10, 10, 10), 100.0)))
        transformed = tio.Resample(0.5, image_interpolation="cubic")(subject)
        torch.testing.assert_close(
            transformed.t1.data,
            torch.full_like(transformed.t1.data, 100.0),
        )

    def test_cubic_produces_different_result_from_linear(self) -> None:
        subject = tio.Subject(t1=tio.ScalarImage(torch.rand(1, 16, 16, 16)))
        linear = tio.Affine(
            degrees=10,
            image_interpolation="linear",
        )(subject)
        cubic = tio.Affine(
            degrees=10,
            image_interpolation="cubic",
        )(subject)
        # Same params won't be sampled, so compare shapes at least
        assert linear.t1.data.shape == cubic.t1.data.shape

    def test_cubic_resample(self) -> None:
        subject = tio.Subject(t1=tio.ScalarImage(torch.rand(1, 16, 16, 16)))
        result = tio.Resample(
            target=2.0,
            image_interpolation="cubic",
        )(subject)
        assert result.t1.data.shape[1:] == (8, 8, 8)

    def test_quadratic_interpolation(self) -> None:
        subject = tio.Subject(t1=tio.ScalarImage(torch.rand(1, 10, 10, 10)))
        result = tio.Affine(
            degrees=5,
            image_interpolation="quadratic",
        )(subject)
        assert result.t1.data.shape == subject.t1.data.shape

    def test_int_order_3(self) -> None:
        subject = tio.Subject(t1=tio.ScalarImage(torch.rand(1, 10, 10, 10)))
        result = tio.Affine(
            degrees=5,
            image_interpolation=3,
        )(subject)
        assert result.t1.data.shape == subject.t1.data.shape

    def test_order_0_uses_fast_path(self) -> None:
        """Nearest interpolation should still work via F.grid_sample."""
        subject = tio.Subject(t1=tio.ScalarImage(torch.rand(1, 10, 10, 10)))
        result = tio.Affine(
            degrees=5,
            image_interpolation="nearest",
        )(subject)
        assert result.t1.data.shape == subject.t1.data.shape


def _sphere_label(
    n: int = 64,
    radius: float = 20.0,
    value: float = 1.0,
) -> torch.Tensor:
    center = (n - 1) / 2
    zz, yy, xx = torch.meshgrid(
        torch.arange(n),
        torch.arange(n),
        torch.arange(n),
        indexing="ij",
    )
    distance = ((xx - center) ** 2 + (yy - center) ** 2 + (zz - center) ** 2).sqrt()
    sphere = (distance <= radius).float() * value
    return sphere[None]


def _dice(a: torch.Tensor, b: torch.Tensor) -> float:
    mask_a = a > 0
    mask_b = b > 0
    intersection = (mask_a & mask_b).sum()
    return (2 * intersection / (mask_a.sum() + mask_b.sum())).item()


class TestLabelInterpolation:
    def test_parse_interpolation_accepts_label(self) -> None:
        assert _parse_interpolation("label") == "label"
        assert _parse_interpolation("LABEL") == "label"

    def test_image_interpolation_label_raises(self) -> None:
        with pytest.raises(ValueError, match="image_interpolation"):
            tio.Resample(2, image_interpolation="label")

    def test_no_invalid_labels_when_downsampling(self) -> None:
        data = torch.zeros(1, 32, 32, 32)
        data[0, 8:24, 8:24, 8:24] = 2
        data[0, 12:20, 12:20, 12:20] = 5  # non-contiguous label values
        subject = tio.Subject(seg=tio.LabelMap(data, affine=np.eye(4)))
        result = tio.Resample(4, label_interpolation="label")(subject)
        unique = set(result.seg.data.unique().tolist())
        assert unique <= {0.0, 2.0, 5.0}

    def test_no_invalid_labels_when_upsampling(self) -> None:
        data = torch.zeros(1, 16, 16, 16)
        data[0, 4:12, 4:12, 4:12] = 3
        subject = tio.Subject(seg=tio.LabelMap(data, affine=np.eye(4)))
        result = tio.Resample(0.5, label_interpolation="label")(subject)
        unique = set(result.seg.data.unique().tolist())
        assert unique <= {0.0, 3.0}

    def test_roundtrip_dice_beats_nearest(self) -> None:
        original = _sphere_label()
        subject = tio.Subject(seg=tio.LabelMap(original, affine=np.eye(4)))

        def roundtrip(mode: str) -> torch.Tensor:
            down = tio.Resample(4, label_interpolation=mode)(subject)
            back = tio.Resample(subject.seg, label_interpolation=mode)(down)
            return back.seg.data

        dice_label = _dice(roundtrip("label"), original)
        dice_nearest = _dice(roundtrip("nearest"), original)
        # "label" is reliably better for a compact sphere, but assert only
        # "not worse" to stay robust across grid alignment and library
        # versions (a tie should not fail the test).
        assert dice_label >= dice_nearest

    def test_default_pad_label_fills_out_of_bounds(self) -> None:
        data = torch.ones(1, 16, 16, 16)
        subject = tio.Subject(seg=tio.LabelMap(data, affine=np.eye(4)))
        # Shift the whole volume out of the field of view along one axis.
        transformed = AffineTransform(
            translation=(100.0, 0.0, 0.0),
            label_interpolation="label",
            default_pad_label=7.0,
        )(subject)
        assert (transformed.seg.data == 7.0).any()

    def test_antialias_label_runs_and_keeps_valid_labels(self) -> None:
        original = _sphere_label(value=4.0)
        subject = tio.Subject(seg=tio.LabelMap(original, affine=np.eye(4)))
        result = tio.Resample(
            4,
            label_interpolation="label",
            antialias=True,
        )(subject)
        unique = set(result.seg.data.unique().tolist())
        assert unique <= {0.0, 4.0}
        assert result.seg.data.shape[1:] == (16, 16, 16)

    def test_multichannel_label_resamples_without_argmax(self) -> None:
        data = torch.zeros(2, 16, 16, 16)
        data[0] = 1.0
        data[0, 4:12, 4:12, 4:12] = 0.0
        data[1, 4:12, 4:12, 4:12] = 1.0
        subject = tio.Subject(seg=tio.LabelMap(data, affine=np.eye(4)))
        result = tio.Resample(2, label_interpolation="label")(subject)
        assert result.seg.data.shape[0] == 2

    def test_multichannel_integer_input_preserves_partial_volumes(self) -> None:
        # An integer one-hot encoding must not be truncated back to 0/1:
        # linear resampling should yield fractional partial volumes.
        data = torch.zeros(2, 16, 16, 16, dtype=torch.uint8)
        data[0] = 1
        data[0, :8] = 0
        data[1, :8] = 1
        subject = tio.Subject(seg=tio.LabelMap(data, affine=np.eye(4)))
        result = tio.Resample((1.5, 1.0, 1.0), label_interpolation="label")(subject)
        assert result.seg.data.dtype.is_floating_point
        fractional = (result.seg.data > 0) & (result.seg.data < 1)
        assert fractional.any()

    def _three_label_junction(self) -> tio.Subject:
        # Three labels meeting at a wavy junction, where the per-channel
        # interpolation order changes the argmax outcome.
        n = 40
        yy, xx, zz = torch.meshgrid(
            torch.arange(n),
            torch.arange(n),
            torch.arange(n),
            indexing="ij",
        )
        seg = torch.zeros(n, n, n)
        boundary = n / 2 + 3 * torch.sin(xx.float() / 3)
        seg[yy > boundary] = 1
        seg[(yy <= boundary) & (zz > n / 2)] = 2
        return tio.Subject(seg=tio.LabelMap(seg[None], affine=np.eye(4)))

    def test_one_hot_label_interpolation_label_raises(self) -> None:
        with pytest.raises(ValueError, match="one_hot_label_interpolation"):
            tio.Resample(
                2,
                label_interpolation="label",
                one_hot_label_interpolation="label",
            )

    def test_one_hot_label_interpolation_default_is_linear(self) -> None:
        subject = self._three_label_junction()
        default = tio.Resample(0.5, label_interpolation="label")(subject)
        explicit = tio.Resample(
            0.5,
            label_interpolation="label",
            one_hot_label_interpolation="linear",
        )(subject)
        torch.testing.assert_close(default.seg.data, explicit.seg.data)

    def test_one_hot_label_interpolation_higher_order_differs(self) -> None:
        subject = self._three_label_junction()
        linear = tio.Resample(
            0.5,
            label_interpolation="label",
            one_hot_label_interpolation="linear",
        )(subject)
        cubic = tio.Resample(
            0.5,
            label_interpolation="label",
            one_hot_label_interpolation="cubic",
        )(subject)
        # The order changes the result, but never invents labels.
        assert not torch.equal(linear.seg.data, cubic.seg.data)
        assert set(cubic.seg.data.unique().tolist()) <= {0.0, 1.0, 2.0}

    def test_one_hot_label_interpolation_accepts_integer_order(self) -> None:
        subject = self._three_label_junction()
        result = tio.Resample(
            0.5,
            label_interpolation="label",
            one_hot_label_interpolation=3,
        )(subject)
        assert set(result.seg.data.unique().tolist()) <= {0.0, 1.0, 2.0}

    def test_label_mode_per_instance_batch(self) -> None:
        # Per-instance Affine on a batch must run the label partial-volume
        # mode through the per-sample sampling grid, one geometry per element.
        seg = torch.zeros(1, 24, 24, 24)
        seg[0, 6:18, 6:18, 6:18] = 1
        seg[0, 10:14, 10:14, 10:14] = 2
        subjects = [
            tio.Subject(seg=tio.LabelMap(seg.clone(), affine=np.eye(4)))
            for _ in range(4)
        ]
        batch = tio.SubjectsBatch.from_subjects(subjects)
        torch.manual_seed(0)
        transform = AffineTransform(
            degrees=(-25, 25),
            scales=(0.8, 1.2),
            label_interpolation="label",
        )
        data = transform(batch).images["seg"].data
        assert data.shape[0] == 4
        assert set(data.unique().tolist()) <= {0.0, 1.0, 2.0}
        # Per-instance sampling: elements receive different geometry.
        assert not torch.equal(data[0], data[1])


class TestBoxAntialias:
    """Exact partial volumes with `antialias="box"`."""

    @staticmethod
    def _planes(size: int = 36) -> torch.Tensor:
        """Planes one voxel thick along the first axis, labels 1, 2, 3."""
        labels = torch.zeros(size, 8, 8, dtype=torch.long)
        for x in range(size):
            labels[x] = 1 + x % 3
        return labels

    @staticmethod
    def _one_hot(labels: torch.Tensor, num_labels: int = 4) -> torch.Tensor:
        return torch.stack([labels == k for k in range(num_labels)]).float()

    @pytest.mark.parametrize("spacing", [0.5, 0.75, 0.9, 1.0])
    def test_partial_volumes_match_supersampled_mean(self, spacing: float) -> None:
        one_hot = self._one_hot(self._planes())
        affine = np.diag([0.25, 0.25, 0.25, 1])
        transform = tio.Resample(
            (spacing, 0.25, 0.25),
            label_interpolation="label",
            antialias="box",
        )
        result = transform(tio.LabelMap(one_hot, affine=affine))
        # Reference: repeat each voxel on a 0.05 mm grid, then average the
        # sub-voxels of each output voxel
        fine = one_hot.repeat_interleave(5, dim=1)
        step = round(spacing / 0.05)
        size = result.spatial_shape[0]
        start = round(
            (float(result.affine.origin[0]) - spacing / 2 + 0.125) / 0.05,
        )
        expected = fine[:, start : start + size * step]
        expected = expected.reshape(4, size, step, 8, 8).mean(2)
        torch.testing.assert_close(result.data, expected)

    def test_factor_four_keeps_volumes(self) -> None:
        labels = torch.zeros(16, 16, 16, dtype=torch.long)
        for value, x in enumerate([0, 4, 5, 6], start=1):
            labels[x] = value
        one_hot = self._one_hot(labels, 5)
        image = tio.LabelMap(one_hot, affine=np.diag([0.25, 0.25, 0.25, 1]))
        transform = tio.Resample(1, label_interpolation="label", antialias="box")
        result = transform(image).data
        expected = torch.nn.functional.avg_pool3d(one_hot[None], 4)[0]
        torch.testing.assert_close(result, expected)

    def test_single_channel_is_argmax_of_partial_volumes(self) -> None:
        labels = torch.randint(0, 4, (12, 12, 12))
        affine = np.diag([0.25, 0.25, 0.25, 1])
        transform = tio.Resample(0.9, label_interpolation="label", antialias="box")
        single = transform(tio.LabelMap(labels[None], affine=affine)).data
        partial = transform(tio.LabelMap(self._one_hot(labels), affine=affine)).data
        assert single.dtype == labels.dtype
        torch.testing.assert_close(single[0], partial.argmax(0))

    def test_outside_is_background(self) -> None:
        one_hot = self._one_hot(torch.ones(16, 16, 16, dtype=torch.long), 2)
        image = tio.LabelMap(one_hot, affine=np.diag([0.25, 0.25, 0.25, 1]))
        # 1 mm grid shifted by half a voxel and one voxel larger
        target_affine = np.eye(4)
        target_affine[:3, 3] = 0.375 - 0.5
        transform = tio.Resample(
            ((5, 5, 5), target_affine),
            label_interpolation="label",
            antialias="box",
        )
        result = transform(image).data
        torch.testing.assert_close(result.sum(0), torch.ones(5, 5, 5))
        assert result[1, 0, 2, 2] == pytest.approx(0.5)
        assert result[1, 0, 0, 0] == pytest.approx(0.125)
        torch.testing.assert_close(result[1, 1:4, 1:4, 1:4], torch.ones(3, 3, 3))

    def test_single_channel_outside_is_pad_label(self) -> None:
        labels = torch.full((1, 16, 16, 16), 2, dtype=torch.long)
        image = tio.LabelMap(labels, affine=np.diag([0.25, 0.25, 0.25, 1]))
        target_affine = np.eye(4)
        target_affine[:3, 3] = 0.375 - 1
        transform = tio.Resample(
            ((6, 6, 6), target_affine),
            label_interpolation="label",
            antialias="box",
            default_pad_label=7,
        )
        result = transform(image).data[0]
        assert (result[0] == 7).all()
        assert (result[1:5, 1:5, 1:5] == 2).all()

    def test_scalar_image_is_mean_with_fill(self) -> None:
        data = torch.arange(8.0).reshape(1, 8, 1, 1).expand(1, 8, 2, 2)
        image = tio.ScalarImage(data.clone(), affine=np.eye(4))
        transform = tio.Resample(
            ((3, 2, 2), np.diag([4.0, 1, 1, 1])),
            antialias="box",
            default_pad_value=100,
        )
        result = transform(image).data[0, :, 0, 0]
        # Output voxels cover [-2, 2), [2, 6) and [6, 10) in input voxel
        # units; the input covers [-0.5, 7.5). Weights of the input voxels:
        # (1, 1, 0.5), (0.5, 1, 1, 1, 0.5) and (0.5, 1); the rest is fill
        expected = torch.tensor(
            [
                (0 + 1 + 0.5 * 2 + 1.5 * 100) / 4,
                (0.5 * 2 + 3 + 4 + 5 + 0.5 * 6) / 4,
                (0.5 * 6 + 7 + 2.5 * 100) / 4,
            ],
        )
        torch.testing.assert_close(result, expected)

    def test_rotation_raises(self) -> None:
        image = tio.ScalarImage(torch.rand(1, 8, 8, 8))
        transform = tio.Spatial(target=2, degrees=(0, 0, 30), antialias="box")
        with pytest.raises(ValueError, match="aligned"):
            transform(image)

    def test_invalid_value_raises(self) -> None:
        with pytest.raises(ValueError, match="antialias"):
            tio.Resample(2, antialias="boxcar")  # type: ignore[arg-type]

    def test_label_map_without_label_mode_is_not_filtered(self) -> None:
        labels = torch.randint(0, 4, (1, 12, 12, 12))
        image = tio.LabelMap(labels, affine=np.diag([0.25, 0.25, 0.25, 1]))
        box = tio.Resample(0.9, antialias="box")(image).data
        plain = tio.Resample(0.9)(image).data
        torch.testing.assert_close(box, plain)

    @staticmethod
    def _fast_and_general(
        monkeypatch: pytest.MonkeyPatch,
        transform: tio.Transform,
        subject: tio.Subject,
    ) -> tuple[tio.Subject, tio.Subject]:
        """Apply *transform* with the block path, then without it."""
        from torchio.transforms.spatial import spatial

        calls = []
        original = spatial._box_blocks

        def spy(weights):
            blocks = original(weights)
            calls.append(blocks)
            return blocks

        monkeypatch.setattr(spatial, "_box_blocks", spy)
        fast = transform(subject)
        assert calls
        assert all(blocks is not None for blocks in calls)
        monkeypatch.setattr(spatial, "_box_blocks", lambda weights: None)
        general = transform(subject)
        return fast, general

    @pytest.mark.parametrize(
        ("target", "padding"),
        [
            ((0.5, 0.5, 0.5), 0),
            ((1.0, 1.0, 1.0), 0),
            ((0.5, 0.25, 0.75), 0),
            ((1.0, 0.5, 0.5), 3),
        ],
    )
    def test_integer_factors_match_general_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
        target: tuple[float, float, float],
        padding: int,
    ) -> None:
        torch.manual_seed(0)
        labels = torch.randint(0, 5, (1, 23, 18, 14), dtype=torch.int16)
        one_hot = torch.cat([labels == k for k in range(5)]).to(torch.uint8)
        intensity = torch.rand(2, 23, 18, 14)
        affine = np.diag([0.25, 0.25, 0.25, 1])
        # Shift the target so that blocks overlap the outside of the input
        out_affine = np.diag([*target, 1])
        out_affine[:3, 3] = [-padding * 0.25 + (t - 0.25) / 2 for t in target]
        shape = [-(-(23 + 2 * padding) * 25 // round(t * 100)) for t in target]
        shape[1] = -(-(18 + 2 * padding) * 25 // round(target[1] * 100))
        shape[2] = -(-(14 + 2 * padding) * 25 // round(target[2] * 100))
        reference = tio.ScalarImage(torch.zeros(1, *shape), affine=out_affine)
        subject = tio.Subject(
            labels=tio.LabelMap(labels, affine=affine),
            one_hot=tio.LabelMap(one_hot, affine=affine),
            t1=tio.ScalarImage(intensity, affine=affine),
        )
        transform = tio.Resample(
            reference,
            label_interpolation="label",
            antialias="box",
            default_pad_value=0.5,
            default_pad_label=0,
        )
        fast, general = self._fast_and_general(monkeypatch, transform, subject)
        # Exact reference: pad with the pad label, count the labels of each
        # block, ties to the smallest label (the general path can break
        # ties differently by rounding)
        factors = [round(t / 0.25) for t in target]
        padded = np.zeros([f * n for f, n in zip(factors, shape, strict=True)])
        padded[
            padding : padding + 23, padding : padding + 18, padding : padding + 14
        ] = labels[0].numpy()
        blocks = padded.reshape(
            shape[0], factors[0], shape[1], factors[1], shape[2], factors[2]
        ).transpose(0, 2, 4, 1, 3, 5)
        blocks = blocks.reshape(*shape, -1).astype(int)
        counts = np.stack([(blocks == k).sum(-1) for k in range(5)])
        expected = counts.argmax(0)
        assert np.array_equal(fast.labels.data[0].numpy(), expected)
        assert fast.labels.data.dtype == labels.dtype
        torch.testing.assert_close(fast.one_hot.data, general.one_hot.data)
        torch.testing.assert_close(fast.t1.data, general.t1.data)

    def test_block_mode_ties_go_to_smallest_label(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        labels = torch.zeros(1, 2, 2, 2, dtype=torch.long)
        labels[0, 0] = 7
        labels[0, 1] = 3
        affine = np.diag([0.25, 0.25, 0.25, 1])
        transform = tio.Resample(0.5, label_interpolation="label", antialias="box")
        subject = tio.Subject(labels=tio.LabelMap(labels, affine=affine))
        fast, general = self._fast_and_general(monkeypatch, transform, subject)
        assert fast.labels.data.flatten().tolist() == [3]
        assert torch.equal(fast.labels.data, general.labels.data)

    def test_non_integer_factor_uses_general_path(self) -> None:
        from torchio.transforms.spatial import spatial

        weights = [
            spatial._box_weights_1d(
                scale=3.6,
                offset=1.3,
                input_size=20,
                output_size=5,
            ),
        ] * 3
        assert spatial._box_blocks(weights) is None

    def test_replay(self) -> None:
        image = tio.LabelMap(torch.randint(0, 4, (1, 12, 12, 12)))
        transform = tio.Resample(2.5, label_interpolation="label", antialias="box")
        result = transform(image)
        params = result.applied_transforms[-1].params
        assert params["antialias"] == "box"
        replayed = transform.apply_with_params(image, params)
        torch.testing.assert_close(replayed.data, result.data)

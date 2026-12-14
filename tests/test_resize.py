"""Tests for Resize transform."""

from __future__ import annotations

import torch

import torchio as tio


def _make_subject(with_label: bool = True) -> tio.Subject:
    data = torch.rand(1, 10, 10, 10) * 100
    kwargs: dict = {"t1": tio.ScalarImage(data)}
    if with_label:
        seg = torch.zeros(1, 10, 10, 10, dtype=torch.float32)
        seg[0, 2:5, 2:5, 2:5] = 1
        seg[0, 6:9, 6:9, 6:9] = 2
        kwargs["seg"] = tio.LabelMap(seg)
    return tio.Subject(**kwargs)


class TestResize:
    def test_resize_to_target(self) -> None:
        subject = _make_subject(with_label=False)
        result = tio.Resize(5)(subject)
        assert result.t1.data.shape[1:] == (5, 5, 5)

    def test_resize_anisotropic(self) -> None:
        subject = _make_subject(with_label=False)
        result = tio.Resize((8, 6, 4))(subject)
        assert result.t1.data.shape[1:] == (8, 6, 4)

    def test_resize_preserves_dtype(self) -> None:
        subject = _make_subject()
        result = tio.Resize(5)(subject)
        assert result.t1.data.dtype == subject.t1.data.dtype

    def test_resize_labels_nearest(self) -> None:
        subject = _make_subject()
        result = tio.Resize(5)(subject)
        unique = result.seg.data.unique().tolist()
        for v in unique:
            assert v == int(v)

    def test_resize_with_labels(self) -> None:
        subject = _make_subject()
        result = tio.Resize(5)(subject)
        assert result.seg.data.shape[1:] == (5, 5, 5)

    def test_values_match_new_voxel_centers(self) -> None:
        # Values equal the world coordinate along the first axis
        affine = tio.AffineMatrix.from_spacing((2.0, 1.0, 1.0))
        ramp = (2 * torch.arange(10.0)).reshape(1, 10, 1, 1).expand(1, 10, 4, 4)
        subject = tio.Subject(t1=tio.ScalarImage(ramp.clone(), affine=affine))
        result = tio.Resize((5, 4, 4))(subject)
        new_affine = result.t1.affine.numpy()
        centers = new_affine[0, 0] * torch.arange(5.0) + new_affine[0, 3]
        torch.testing.assert_close(result.t1.data[0, :, 0, 0], centers.float())

    def test_matches_resample_to_same_grid(self) -> None:
        subject = _make_subject(with_label=False)
        resized = tio.Resize((5, 4, 20))(subject)
        target = (resized.t1.spatial_shape, resized.t1.affine.numpy())
        resampled = tio.Resample(target)(subject)
        inner = (slice(None), slice(None), slice(None), slice(1, -1))
        torch.testing.assert_close(
            resized.t1.data[inner],
            resampled.t1.data[inner],
            rtol=1e-5,
            atol=1e-3,
        )

    def test_labels_take_nearest_source_voxel(self) -> None:
        labels = torch.arange(10.0).reshape(1, 10, 1, 1).expand(1, 10, 2, 2)
        subject = tio.Subject(seg=tio.LabelMap(labels.clone()))
        result = tio.Resize((4, 2, 2))(subject)
        assert result.seg.data[0, :, 0, 0].tolist() == [1, 3, 6, 8]

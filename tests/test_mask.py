"""Tests for Mask transform."""

from __future__ import annotations

import pytest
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


class TestMask:
    def test_mask_with_label_key(self) -> None:
        subject = _make_subject()
        result = tio.Mask(masking_method="seg")(subject)
        outside = subject.seg.data == 0
        assert (result.t1.data[outside.expand_as(result.t1.data)] == 0).all()

    def test_mask_with_callable(self) -> None:
        subject = _make_subject(with_label=False)
        result = tio.Mask(masking_method=lambda x: x > 50)(subject)
        assert result.t1.data.shape == subject.t1.data.shape

    def test_mask_with_labels(self) -> None:
        subject = _make_subject()
        result = tio.Mask(masking_method="seg", labels=[1])(subject)
        assert result.t1.data.shape == subject.t1.data.shape

    def test_mask_key_not_found(self) -> None:
        subject = _make_subject(with_label=False)
        with pytest.raises(KeyError, match="brain"):
            tio.Mask(masking_method="brain")(subject)

    def test_outside_value(self) -> None:
        subject = _make_subject()
        result = tio.Mask(masking_method="seg", outside_value=-1)(subject)
        outside = subject.seg.data == 0
        assert (result.t1.data[outside.expand_as(result.t1.data)] == -1).all()


class TestMaskBatch:
    @staticmethod
    def _batch() -> tio.SubjectsBatch:
        subjects = []
        for index in range(2):
            seg = torch.zeros(1, 4, 4, 4)
            seg[:, index] = 1  # each element has its own mask
            subjects.append(
                tio.Subject(
                    t1=tio.ScalarImage(torch.ones(1, 4, 4, 4)),
                    seg=tio.LabelMap(seg),
                ),
            )
        return tio.SubjectsBatch.from_subjects(subjects)

    def test_label_mask_per_element(self) -> None:
        batch = self._batch()
        result = tio.Mask(masking_method="seg")(batch)
        expected = batch.seg.data.float()
        torch.testing.assert_close(result.t1.data, expected)

    def test_callable_mask_per_element(self) -> None:
        batch = self._batch()
        batch.t1.data[1, :, 0] = 0
        result = tio.Mask(masking_method=lambda x: x > 0, outside_value=-1)(batch)
        assert (result.t1.data[0] == 1).all()
        assert (result.t1.data[1, :, 0] == -1).all()

"""Tests for Subject.__setitem__, add_image and remove_image."""

import pytest
import torch

import torchio as tio


def _subject() -> tio.Subject:
    return tio.Subject(t1=tio.ScalarImage(torch.zeros(1, 4, 4, 4)), age=40)


def test_setitem_image() -> None:
    subject = _subject()
    subject["seg"] = tio.LabelMap(torch.ones(1, 4, 4, 4))
    assert "seg" in subject
    assert isinstance(subject.seg, tio.LabelMap)
    assert set(subject.images) == {"t1", "seg"}


def test_setitem_metadata() -> None:
    subject = _subject()
    subject["groups"] = [{"a": 1}]
    assert subject.metadata["groups"] == [{"a": 1}]
    assert "groups" in subject


def test_setitem_replaces_across_stores() -> None:
    subject = _subject()
    subject["age"] = tio.LabelMap(torch.ones(1, 4, 4, 4))
    assert "age" not in subject.metadata
    assert isinstance(subject["age"], tio.LabelMap)


def test_setitem_underscore_name_reachable_by_key() -> None:
    subject = _subject()
    subject["__healthy"] = tio.LabelMap(torch.ones(1, 4, 4, 4))
    assert isinstance(subject["__healthy"], tio.LabelMap)


def test_setitem_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        _subject()[0] = 1  # type: ignore[index]


def test_add_and_remove_image() -> None:
    subject = _subject()
    subject.add_image(tio.LabelMap(torch.ones(1, 4, 4, 4)), "seg")
    assert "seg" in subject
    subject.remove_image("seg")
    assert "seg" not in subject
    with pytest.raises(KeyError):
        subject.remove_image("seg")
    with pytest.raises(TypeError):
        subject.add_image(1, "x")  # type: ignore[arg-type]


def test_setitem_survives_batching() -> None:
    subject = _subject()
    subject["seg"] = tio.LabelMap(torch.ones(1, 4, 4, 4))
    out = tio.Noise(std=0.1)(subject)
    assert isinstance(out["seg"], tio.LabelMap)
    assert out.metadata["age"] == 40


def test_getitem_contains_and_get_read_metadata() -> None:
    subject = _subject()
    subject["age"] = 45
    assert subject["age"] == 45
    assert "age" in subject
    assert subject.get("age") == 45
    assert subject.get("t1") is subject.t1
    assert subject.get("missing") is None
    assert subject.get("missing", 3) == 3
    assert "missing" not in subject
    with pytest.raises(KeyError):
        subject["missing"]

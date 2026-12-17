"""Tests for LabelsToImage transform."""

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


class TestLabelsToImage:
    def test_generates_image(self) -> None:
        subject = _make_subject()
        result = tio.LabelsToImage(label_key="seg")(subject)
        assert "image_from_labels" in result
        assert result.image_from_labels.data.shape[1:] == (10, 10, 10)

    def test_custom_key(self) -> None:
        subject = _make_subject()
        result = tio.LabelsToImage(label_key="seg", image_key="synth")(subject)
        assert "synth" in result

    def test_auto_detect_label(self) -> None:
        subject = _make_subject()
        result = tio.LabelsToImage()(subject)
        assert "image_from_labels" in result

    def test_auto_detect_respects_include(self) -> None:
        subject = _make_subject()
        empty = tio.LabelMap(torch.zeros_like(subject.seg.data))
        subject = tio.Subject(empty=empty, t1=subject.t1, seg=subject.seg)
        result = tio.LabelsToImage(
            include=["seg"],
            ignore_background=True,
        )(subject)
        foreground = subject.seg.data[0] > 0
        assert result.image_from_labels.data[0, foreground].abs().min() > 0

    def test_ignore_background(self) -> None:
        subject = _make_subject()
        result = tio.LabelsToImage(
            label_key="seg",
            ignore_background=True,
        )(subject)
        bg_mask = subject.seg.data == 0
        bg_values = result.image_from_labels.data[0, bg_mask[0]]
        assert bg_values.abs().max() < 1e-5

    def test_no_label_raises(self) -> None:
        subject = _make_subject(with_label=False)
        with pytest.raises(KeyError, match="No LabelMap"):
            tio.LabelsToImage()(subject)

    def test_missing_key_raises(self) -> None:
        subject = _make_subject()
        with pytest.raises(KeyError, match="nope"):
            tio.LabelsToImage(label_key="nope")(subject)


class TestLabelsToImagePerInstance:
    def _batch(self, batch_size: int = 5) -> tio.SubjectsBatch:
        seg = torch.zeros(1, 10, 10, 10, dtype=torch.float32)
        seg[0, 2:5, 2:5, 2:5] = 1
        seg[0, 6:9, 6:9, 6:9] = 2
        subjects = [
            tio.Subject(seg=tio.LabelMap(seg.clone())) for _ in range(batch_size)
        ]
        return tio.SubjectsBatch.from_subjects(subjects)

    def test_per_instance_means_differ_across_batch(self) -> None:
        torch.manual_seed(0)
        batch = self._batch()
        transform = tio.LabelsToImage(label_key="seg", default_mean=(0.2, 0.9))
        result = transform(batch)
        params = [history[-1].params for history in result.histories]
        assert all("_batched_keys" not in item for item in params)
        means_for_label_1 = [item["means"][1] for item in params]
        assert len(set(means_for_label_1)) > 1
        assert result.image_from_labels.data.shape[0] == batch.batch_size

    def test_per_instance_false_shares_params(self) -> None:
        torch.manual_seed(0)
        batch = self._batch()
        transform = tio.LabelsToImage(
            label_key="seg",
            default_mean=(0.2, 0.9),
            per_instance=False,
        )
        result = transform(batch)
        params = result.applied_transforms[-1].params
        assert isinstance(params["means"], dict)

    def test_single_subject_keeps_scalar_params(self) -> None:
        subject = _make_subject()
        result = tio.LabelsToImage(label_key="seg", default_mean=(0.2, 0.9))(subject)
        assert isinstance(result.applied_transforms[-1].params["means"], dict)


class TestLabelsToImagePerElementVectorized:
    def test_each_element_uses_its_own_label_stats(self) -> None:
        # The vectorized per-element generation must give each batch element
        # its own per-label mean (no cross-element contamination), even though
        # the random draw order differs from the old per-element loop.
        size = 16
        label = torch.zeros(1, size, size, size)
        label[0, : size // 2] = 1
        label[0, size // 2 :] = 2
        batch = tio.SubjectsBatch.from_subjects(
            [tio.Subject(seg=tio.LabelMap(label.clone())) for _ in range(3)]
        )
        transform = tio.LabelsToImage(
            label_key="seg",
            image_key="img",
            default_mean=(0.0, 100.0),
            default_std=(0.0, 0.05),
        )
        torch.manual_seed(1)
        result = transform(batch)
        image = result.img.data
        for index in range(batch.batch_size):
            params = result.history(index)[-1].params
            region_one = image[index, 0, : size // 2]
            region_two = image[index, 0, size // 2 :]
            assert region_one.mean().item() == pytest.approx(
                params["means"][1], abs=0.5
            )
            assert region_two.mean().item() == pytest.approx(
                params["means"][2], abs=0.5
            )
        # Independent per-element sampling: means vary across the batch.
        label_one_means = {
            round(result.history(i)[-1].params["means"][1], 3) for i in range(3)
        }
        assert len(label_one_means) > 1


class TestLabelsToImageBatchLabels:
    @staticmethod
    def _subjects() -> list[tio.Subject]:
        first = torch.zeros(1, 6, 6, 6)
        first[:, :3] = 1
        second = first.clone()
        second[:, 4:] = 2  # label absent from the first subject
        return [tio.Subject(seg=tio.LabelMap(data)) for data in (first, second)]

    @pytest.mark.parametrize("per_instance", [True, False])
    def test_labels_absent_from_first_sample_get_tissue(
        self,
        per_instance: bool,
    ) -> None:
        subjects = self._subjects()
        batch = tio.SubjectsBatch.from_subjects(subjects)
        transform = tio.LabelsToImage(
            label_key="seg",
            default_mean=(0.5, 0.5),
            default_std=(0.0, 0.0),
            per_instance=per_instance,
        )
        result = transform(batch).image_from_labels.data
        region = subjects[1].seg.data[0] == 2
        torch.testing.assert_close(
            result[1, 0][region],
            torch.full_like(result[1, 0][region], 0.5),
        )

    def test_replay_is_exact(self) -> None:
        subject = self._subjects()[1]
        transform = tio.LabelsToImage(label_key="seg")
        result = transform(subject)
        params = result.applied_transforms[-1].params
        replayed = transform.apply_with_params(subject, params)
        torch.testing.assert_close(
            replayed.image_from_labels.data,
            result.image_from_labels.data,
        )

    def test_replay_after_unbatch_is_exact(self) -> None:
        subjects = self._subjects()
        transform = tio.LabelsToImage(label_key="seg")
        batch = tio.SubjectsBatch.from_subjects(subjects)
        for subject, result in zip(subjects, transform(batch).unbatch(), strict=True):
            params = result.applied_transforms[-1].params
            replayed = transform.apply_with_params(subject, params)
            torch.testing.assert_close(
                replayed.image_from_labels.data,
                result.image_from_labels.data,
            )


class TestLabelsToImagePartialVolumes:
    """Label maps with several channels hold partial volumes."""

    @staticmethod
    def _run(transform: tio.Transform, data: torch.Tensor) -> tio.Subject:
        return transform(tio.Subject(seg=tio.LabelMap(data)))

    @staticmethod
    def _labels() -> torch.Tensor:
        labels = torch.zeros(1, 6, 5, 4, dtype=torch.long)
        labels[0, 2:] = 1
        labels[0, 4:, 3:] = 2
        return labels

    def test_one_hot_matches_label_map(self) -> None:
        labels = self._labels()
        one_hot = torch.cat([labels == k for k in range(3)]).float()
        transform = tio.LabelsToImage(
            mean=[0.1, 0.5, 0.9],
            std=[0.0, 0.0, 0.0],
        )
        image = self._run(transform, labels).image_from_labels.data
        pv_image = self._run(transform, one_hot).image_from_labels.data
        torch.testing.assert_close(pv_image, image)

    def test_image_is_weighted_sum_of_means(self) -> None:
        fractions = torch.zeros(3, 2, 2, 2)
        fractions[0] = 0.25
        fractions[1] = 0.75
        fractions[2, 1] = 0.5
        transform = tio.LabelsToImage(mean=[0.2, 0.6, 1.0], std=[0.0, 0.0, 0.0])
        image = self._run(transform, fractions).image_from_labels.data
        expected = 0.25 * 0.2 + 0.75 * 0.6 + fractions[2] * 1.0
        torch.testing.assert_close(image[0], expected)

    def test_integer_counts_are_normalized(self) -> None:
        torch.manual_seed(0)
        counts = torch.randint(0, 9, (3, 4, 4, 4), dtype=torch.uint8)
        counts[0] += 1  # no voxel without weight
        fractions = counts.float() / counts.sum(dim=0, keepdim=True)
        transform = tio.LabelsToImage(std=(0.05, 0.1))
        result = self._run(transform, counts)
        params = result.applied_transforms[-1].params
        replay = transform.apply_with_params(
            tio.Subject(seg=tio.LabelMap(fractions)),
            params,
        )
        torch.testing.assert_close(
            replay.image_from_labels.data,
            result.image_from_labels.data,
        )

    def test_noise_variance_follows_weights(self) -> None:
        # Voxel = w (mu_0 + s eps_0) + (1 - w)(mu_1 + s eps_1)
        fractions = torch.zeros(2, 40, 40, 40)
        fractions[0] = 0.5
        fractions[1] = 0.5
        transform = tio.LabelsToImage(mean=[0.0, 0.0], std=[1.0, 1.0])
        image = self._run(transform, fractions).image_from_labels.data
        assert image.std().item() == pytest.approx(0.5**0.5, rel=0.05)

    def test_only_labels_with_weight_get_parameters(self) -> None:
        fractions = torch.zeros(4, 2, 2, 2)
        fractions[1] = 1
        result = self._run(tio.LabelsToImage(), fractions)
        params = result.applied_transforms[-1].params
        assert sorted(params["means"]) == [1]

    def test_ignore_background_channel(self) -> None:
        fractions = torch.zeros(2, 2, 2, 2)
        fractions[0] = 1
        transform = tio.LabelsToImage(ignore_background=True)
        image = self._run(transform, fractions).image_from_labels.data
        assert torch.count_nonzero(image) == 0

    def test_subvoxels_match_averaged_fine_image(self) -> None:
        # Fine labels: 2 x 2 x 2 blocks with 4 voxels of each label, plus
        # pure blocks of label 1 in the second half
        fine = torch.zeros(1, 64, 32, 32, dtype=torch.long)
        fine[0, :32, :, 1::2] = 1
        fine[0, 32:] = 1
        means, stds = [0.2, 0.6], [1.0, 2.0]
        fine_image = self._run(
            tio.LabelsToImage(mean=means, std=stds),
            fine,
        ).image_from_labels.data[0]
        averaged = fine_image.reshape(32, 2, 16, 2, 16, 2).mean(dim=(1, 3, 5))
        counts = torch.stack(
            [
                (fine[0] == k).reshape(32, 2, 16, 2, 16, 2).sum(dim=(1, 3, 5))
                for k in range(2)
            ],
        ).to(torch.uint8)
        transform = tio.LabelsToImage(mean=means, std=stds, subvoxels=8)
        coarse = self._run(transform, counts).image_from_labels.data[0]
        for region in (slice(0, 16), slice(16, 32)):
            torch.testing.assert_close(
                coarse[region].mean(),
                averaged[region].mean(),
                atol=0.02,
                rtol=0,
            )
            assert coarse[region].std().item() == pytest.approx(
                averaged[region].std().item(),
                rel=0.05,
            )
        # Mixed blocks: (4 * 1 + 4 * 4) / 64; pure blocks of label 1: 4 / 8
        assert coarse[:16].var().item() == pytest.approx(20 / 64, rel=0.05)
        assert coarse[16:].var().item() == pytest.approx(4 / 8, rel=0.05)

    def test_subvoxels_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="subvoxels"):
            tio.LabelsToImage(subvoxels=0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_counts_are_normalized_without_float_copy(self) -> None:
        from torchio.transforms.intensity.labels_to_image import _generate_element

        channels, shape = 64, (64, 64, 64)
        labels = torch.randint(0, channels, shape, device="cuda")
        counts = torch.zeros(channels, *shape, dtype=torch.uint8, device="cuda")
        counts.scatter_(0, labels[None], 8)
        del labels
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        means = dict.fromkeys(range(channels), 0.5)
        _generate_element(counts, means, dict.fromkeys(range(channels), 0.1), 0)
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated() - before
        # A float32 copy of the counts would need 4 times their size
        assert extra < counts.numel()

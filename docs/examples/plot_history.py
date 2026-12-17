"""
Trace applied transforms
========================

Sometimes we would like to see which transform was applied to a certain batch
during training. Each transformed subject keeps the list of applied transforms
and their parameters in ``applied_transforms``; a
:class:`torchio.SubjectsLoader` collates the subjects into a
:class:`torchio.SubjectsBatch`, and ``unbatch()`` gives back each subject with
its own history. The transforms history can be saved during training to check
what was applied.
"""

import pprint

import matplotlib.pyplot as plt
import torch

import torchio as tio

torch.manual_seed(0)

batch_size = 4
subject = tio.datasets.FPG()
subject.remove_image("seg")

transform = tio.Compose(
    (
        tio.Reorient("RAS"),
        tio.Gamma(log_gamma=(-0.3, 0.3), p=0.75),
        tio.Blur(std=(0, 2), p=0.5),
        tio.Flip(axes=0, flip_probability=0.5),
        tio.RescaleIntensity(out_min=-1, out_max=1),
    )
)


class TransformedSubjects(torch.utils.data.Dataset):
    """Apply the transform each time a subject is read."""

    def __init__(self, subjects, transform):
        self.subjects = subjects
        self.transform = transform

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, index):
        return self.transform(self.subjects[index])


dataset = TransformedSubjects(4 * [subject], transform)

transformed = dataset[0]
print("Applied transforms:")
pprint.pprint(transformed.applied_transforms)
print("\nComposed transform to invert applied transforms when possible:")
print(transformed.get_inverse_transform(ignore_intensity=False))

loader = tio.SubjectsLoader(dataset, batch_size=batch_size)
batch = next(iter(loader))
subjects = batch.unbatch()
print("\nTransforms applied to subjects in batch:")
pprint.pprint([s.applied_transforms for s in subjects])

for transformed_subject in subjects:
    transformed_subject.t1.plot(show=False)
    title = ", ".join(t.name for t in transformed_subject.applied_transforms)
    plt.suptitle(title)
    plt.tight_layout()

plt.show()

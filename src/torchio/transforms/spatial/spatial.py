"""Unified spatial transforms.

Combines resampling, affine motion, and elastic deformation into a single
`grid_sample` call.  The public API consists of four classes:

- [`Spatial`][torchio.Spatial]: the unified transform.
- [`Resample`][torchio.Resample]: resampling-only convenience wrapper.
- [`Affine`][torchio.Affine]: affine-only convenience wrapper.
- [`ElasticDeformation`][torchio.ElasticDeformation]: elastic-only convenience wrapper.

The module-level helpers handle coordinate math, grid construction,
serialization for history replay, and parameter parsing/validation.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Number
from pathlib import Path
from typing import Any
from typing import Literal
from typing import TypeAlias
from typing import TypeGuard
from typing import cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as functional
from einops import einsum
from einops import rearrange
from torch import Tensor
from torch.distributions import Distribution

from ...data.affine import AffineMatrix
from ...data.batch import ImagesBatch
from ...data.batch import SubjectsBatch
from ...data.image import Image
from ...data.image import ScalarImage
from ...types import TypeSpacing
from ...types import TypeThreeInts
from ..parameter_range import Choice
from ..parameter_range import _ParameterRange
from ..transform import SpatialTransform


@dataclass
class _PerSampleGrids:
    """Per-element spatial parameters for per-instance augmentation.

    Each list has one entry per batch element. A `None` affine matrix
    and `None` control-point field produce an identity grid for that
    element (used for elements gated out by per-element probability).

    Attributes:
        affine_matrices: Per-element world-space affine matrices.
        control_points: Per-element elastic control-point fields.
        max_displacements: Per-element maximum displacements.
    """

    affine_matrices: list[np.ndarray | None]
    control_points: list[Tensor | None]
    max_displacements: list[tuple[float, float, float] | None]


TypeParameterValue: TypeAlias = (
    int
    | float
    | tuple[int | float]
    | tuple[int | float, int | float]
    | tuple[int | float, int | float, int | float]
    | tuple[
        int | float,
        int | float,
        int | float,
        int | float,
        int | float,
        int | float,
    ]
    | tuple  # per-axis mixed specs like (0, Choice([...]), (-10, 10))
    | Choice
    | Distribution
)
TypeTarget: TypeAlias = (
    int
    | float
    | TypeSpacing
    | tuple[float, float]  # uniform spacing range, per axis
    | tuple[float, float, float, float, float, float]  # per-axis spacing ranges
    | Choice
    | Distribution
    | str
    | Path
    | Image
    | tuple[Sequence[int], AffineMatrix | Tensor | npt.ArrayLike]
    | None
)
#: The spacing forms of `target` that resolve to a (possibly random) spacing.
TypeSpacingSpec: TypeAlias = (
    int | float | tuple | list | np.ndarray | Choice | Distribution
)
TypeControlPoints: TypeAlias = Tensor | npt.ArrayLike
TypeTargetSpace: TypeAlias = tuple[TypeThreeInts, AffineMatrix]
TypeImageInterpolation: TypeAlias = Literal[
    "nearest",
    "linear",
    "quadratic",
    "cubic",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
]
#: Label maps additionally accept the partial-volume-aware `"label"` mode.
TypeLabelInterpolation: TypeAlias = TypeImageInterpolation | Literal["label"]
#: Broad alias accepting any interpolation mode, including `"label"`. Used by
#: internal helpers that handle both image and label interpolation.
TypeInterpolation: TypeAlias = TypeLabelInterpolation
TypeCenter: TypeAlias = Literal["image", "origin"]
TypeAntialias: TypeAlias = bool | Literal["gaussian", "box"]
TypePadValue: TypeAlias = Literal["minimum", "mean", "otsu"]
TypeElasticModel: TypeAlias = Literal["bspline", "trilinear"]

#: Partial-volume label interpolation mode. Only valid for label maps: the map
#: is one-hot encoded, each channel is resampled linearly, and the per-voxel
#: argmax recovers the discrete labels (see `_resample_label_partial_volume`).
LABEL_INTERPOLATION = "label"
BOX_ANTIALIAS = "box"
#: Elastic field models: cubic B-spline of the control points on the grid of
#: ITK's BSplineTransformInitializer (as in TorchIO 1), or trilinear
#: interpolation of control points placed from the first to the last voxel.
BSPLINE_ELASTIC_MODEL = "bspline"
TRILINEAR_ELASTIC_MODEL = "trilinear"

_SUPPORTED_INTERPOLATIONS = (
    "nearest",
    "linear",
    "quadratic",
    "cubic",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    LABEL_INTERPOLATION,
)
_INTERPOLATION_TO_ORDER: dict[str, int] = {
    "nearest": 0,
    "linear": 1,
    "quadratic": 2,
    "cubic": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
}
_TORCH_INTERPOLATION_MODE = {
    "nearest": "nearest",
    "linear": "bilinear",
}
_SUPPORTED_PAD_VALUES = ("minimum", "mean", "otsu")
#: Number of values (output voxels times batch size and channels) resampled
#: at once. The output is computed in slabs of planes along its first axis,
#: so the sampling grid and the temporaries of the interpolation never cover
#: the whole volume. Each output voxel only depends on its own coordinates,
#: so the result does not depend on this value.
_SLAB_ELEMENTS = 2**22
#: Number of elements of the one-hot volume encoded at once by the `"label"`
#: interpolation (a map with many labels is encoded a group at a time).
_ONE_HOT_ELEMENTS = 2**27


class Spatial(SpatialTransform):
    r"""Apply resampling, affine motion, and elastic deformation together.

    This transform can:

    1. resample to a new space,
    2. apply a global affine mapping, and
    3. apply a dense elastic field,

    using a single sampling grid.

    The convenience wrappers [`Resample`][torchio.Resample],
    [`Affine`][torchio.Affine], and
    [`ElasticDeformation`][torchio.ElasticDeformation] expose subsets
    of these parameters with sensible defaults.

    Args:
        target: Output space.  Can be one of:

            - A scalar or 3-tuple of floats: output voxel spacing in mm.
              E.g., `1` for 1 mm isotropic, `(0.5, 0.5, 2.0)` for
              anisotropic.
            - A random spacing spec, sampled once per call at apply time: a
              2-tuple `(lo, hi)` (uniform, per axis), a 6-tuple
              `(lo1, hi1, lo2, hi2, lo3, hi3)` (per-axis ranges), a `Choice`,
              or a `torch.distributions.Distribution`. E.g.,
              `target=(1, 2)` or `target=(2, 4, 2, 4, 3, 6)`.
            - A `str`: either a path to an image file, or the name of
              an image in the subject (e.g., `"t1"`).
            - An [`Image`][torchio.Image] instance.
            - A `(spatial_shape, affine)` pair.
            - `None` (default): the output grid matches the input grid.
        scales: Scale factors $(s_1, s_2, s_3)$ for each axis.
            If a single value $x$ is given, all axes use $x$.
            If two values $(a, b)$ are given,
            $s_i \sim \mathcal{U}(a, b)$.
            If six values $(a_1, b_1, a_2, b_2, a_3, b_3)$ are given,
            $s_i \sim \mathcal{U}(a_i, b_i)$ independently.
            A `torch.distributions.Distribution` may also be passed.
            For example, `scales=0.5` halves the apparent object
            size (zoom out), and `scales=2` doubles it (zoom in).
        degrees: Euler rotation angles $(\theta_1, \theta_2, \theta_3)$
            in degrees, following the same value/range/distribution
            convention as *scales*.
        translation: Translation $(t_1, t_2, t_3)$ in mm, following
            the same convention.  The direction depends on the image
            orientation: in RAS+, `translation=(10, 0, 0)` shifts
            10 mm to the right.
        isotropic: If `True`, sample a single scale factor and
            reuse it for all three axes.  *scales* must then be a
            scalar or 2-value range.
        center: Pivot point for rotation and scaling.
            `"image"` (default) uses the image center;
            `"origin"` uses the world-coordinate origin.
        control_points: Optional pre-computed coarse displacement
            field with shape `(n_i, n_j, n_k, 3)` in mm.  If given,
            *num_control_points*, *max_displacement*, and
            *locked_borders* are ignored.
        num_control_points: Number of control points along each
            dimension of the coarse grid.  Can be a single `int`
            (isotropic) or a 3-tuple.  Minimum is 4.  Smaller values
            produce smoother deformations.
        max_displacement: Maximum displacement at each control point,
            in mm.  Follows the same value/range/distribution
            convention as *scales*.  Zero (default) disables elastic
            deformation.
        locked_borders: Number of outer control-point layers whose
            displacement is forced to zero.  `0` keeps all
            displacements; `1` zeros the outermost layer; `2`
            (default) zeros the two outermost layers.
        affine_first: If `True` (default), apply the affine mapping
            before the elastic field.  If `False`, apply the elastic
            field first.  The difference is significant for large
            transforms.
        elastic_model: How the control points define the dense
            displacement field. `"bspline"` (default) is the cubic
            B-spline of ITK's `BSplineTransform`, as in TorchIO 1 and
            SimpleITK: the $n$ control points along an axis of $N$
            voxels form a grid with $n - 3$ intervals that covers the
            image and extends one interval beyond it on each side, and
            the field is smooth (twice continuously differentiable).
            `"trilinear"` interpolates control points placed from the
            first to the last voxel center: the field passes through the
            control points but its derivatives jump between grid
            cells, so the same control points give a larger and less
            regular deformation.
        image_interpolation: Interpolation for
            [`ScalarImage`][torchio.ScalarImage] instances.  `"linear"`
            (default) or `"nearest"` use a fast path; higher-order
            B-spline modes `"quadratic"`, `"cubic"`, `"fourth"`,
            `"fifth"`, `"sixth"`, and `"seventh"` are also supported, as
            are the equivalent integer orders `0`-`7`.
        label_interpolation: Interpolation for
            [`LabelMap`][torchio.LabelMap] instances.  Accepts the same
            values as *image_interpolation* (`"nearest"` is the default),
            plus the special `"label"` mode.  The `"label"` mode performs
            partial-volume-aware resampling: the label map is one-hot
            encoded, each channel is resampled with linear interpolation,
            and the per-voxel argmax recovers the discrete labels.
            Compared with `"nearest"`, this reduces staircase artifacts
            and yields more accurate label volumes, which is especially
            useful when downsampling.  For single-channel label maps it
            never invents intermediate label values that were absent from
            the input (the only new value that can appear is
            `default_pad_label`, used for out-of-bounds voxels).  A
            multi-channel (already one-hot or probabilistic) label map is
            instead resampled per channel, so its output can contain
            fractional partial volumes.

            The `"label"` mode is more memory- and compute-intensive
            because it processes one channel per label, so memory scales
            with the number of distinct labels.  For maps with many labels
            (e.g. hundreds of brain structures) prefer processing patch by
            patch with [`GridSampler`][torchio.GridSampler] and
            [`PatchAggregator`][torchio.PatchAggregator] to bound memory.
        one_hot_label_interpolation: Interpolation used for the one-hot
            channels of the `"label"` mode.  Accepts the same values as
            *image_interpolation* (`"nearest"`, `"linear"`, or the
            higher-order B-spline modes / integer orders 0-7), but **not**
            `"label"`.  Defaults to `"linear"`.  Higher-order modes give
            smoother label boundaries, which is particularly useful when
            upsampling.  Ignored unless `label_interpolation="label"`.
        antialias: Filter applied when downsampling. `False` (default)
            samples the input at the output voxel centers only, so with a
            factor larger than 2 some input voxels are ignored. `True` or
            `"gaussian"` applies Gaussian smoothing before downsampling,
            with the standard deviations of
            [Cardoso et al., MICCAI 2015](https://link.springer.com/chapter/10.1007/978-3-319-24571-3_81).
            `"box"` computes each output voxel as the mean of the input
            over its footprint, weighting each input voxel by the fraction
            of the output voxel it overlaps. It is exact for any factor,
            integer or not, so with `label_interpolation="label"` the
            output channels are the exact partial volumes of each label.
            Axes that are not downsampled are interpolated linearly.
            `"box"` requires the output axes to be aligned with the input
            axes (no rotation, shear or elastic deformation), as with
            [`Resample`][torchio.Resample] to a spacing. Output voxels
            partly outside the input get the fill value (or the
            background, see *default_pad_label*) for the missing part.
            When each output voxel covers a block of whole input voxels
            (integer factors, voxel edges aligned), the blocks are
            averaged directly and the label of a single-channel label map
            is the most frequent one in the block, which is faster and
            gives the same result as block pooling. In every mode, label
            maps are filtered only when `label_interpolation="label"`;
            otherwise they are left untouched.
        default_pad_value: Fill rule for out-of-bounds intensity
            voxels.  `"minimum"` (default), `"mean"`, `"otsu"`,
            or a numeric value. A voxel is out of bounds if its source
            is more than half a voxel beyond the first or last voxel
            center of the input along any axis, as in SimpleITK.
            Sources within that half voxel use the edge values.
        default_pad_label: Numeric fill value for out-of-bounds label
            voxels.
        **kwargs: See [`Transform`][torchio.Transform].

    Note:
        The randomizable parameters (`scales`, `degrees`, `translation`,
        `max_displacement`, and the spacing form of `target`) follow a common
        value/range/distribution convention: a scalar is deterministic, a
        2-tuple $(a, b)$ samples uniformly, a 3-tuple sets per-axis values, a
        6-tuple sets per-axis ranges, and a `Choice` or
        `torch.distributions.Distribution` samples from a discrete set or a
        distribution. Structural parameters (`center`, interpolation, padding)
        are not randomizable.

    Examples:
        >>> import torch
        >>> import torchio as tio
        >>> subject = tio.Subject(t1=tio.ScalarImage(torch.rand(1, 32, 32, 32)))
        >>> # Resample to 1 mm isotropic with a random rotation
        >>> transform = tio.Spatial(
        ...     target=1,
        ...     degrees=(-10, 10),
        ...     translation=(-5, 5),
        ... )
        >>> # Elastic deformation only
        >>> transform = tio.Spatial(
        ...     max_displacement=7.5,
        ...     num_control_points=7,
        ... )
        >>> transformed = transform(subject)
    """

    def __init__(
        self,
        *,
        target: TypeTarget = None,
        scales: TypeParameterValue = 1.0,
        degrees: TypeParameterValue = 0.0,
        translation: TypeParameterValue = 0.0,
        isotropic: bool = False,
        center: TypeCenter = "image",
        control_points: TypeControlPoints | None = None,
        num_control_points: int | TypeThreeInts = 7,
        max_displacement: TypeParameterValue = 0.0,
        locked_borders: int = 2,
        affine_first: bool = True,
        elastic_model: TypeElasticModel = BSPLINE_ELASTIC_MODEL,
        image_interpolation: TypeImageInterpolation | int = "linear",
        label_interpolation: TypeLabelInterpolation | int = "nearest",
        one_hot_label_interpolation: TypeImageInterpolation | int = "linear",
        antialias: TypeAntialias = False,
        default_pad_value: TypePadValue | float = "minimum",
        default_pad_label: int | float = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.target = target
        _validate_isotropic(scales, isotropic)
        self.scales = _to_positive_range(scales)
        self.degrees = _to_parameter_range(degrees)
        self.translation = _to_parameter_range(translation)
        self.isotropic = isotropic
        self.center = _parse_center(center)
        self.control_points = (
            _parse_control_points(control_points)
            if control_points is not None
            else None
        )
        self.num_control_points = _parse_num_control_points(num_control_points)
        self.max_displacement = _to_nonnegative_parameter_range(max_displacement)
        self.locked_borders = _parse_locked_borders(locked_borders)
        if self.locked_borders == 2 and 4 in self.num_control_points:
            msg = (
                "locked_borders=2 with 4 control points along any axis yields an"
                " identity elastic field"
            )
            raise ValueError(msg)
        self.affine_first = affine_first
        self.elastic_model = _parse_elastic_model(elastic_model)
        parsed_image_interpolation = _parse_interpolation(image_interpolation)
        if parsed_image_interpolation == LABEL_INTERPOLATION:
            msg = (
                f'image_interpolation cannot be "{LABEL_INTERPOLATION}"; that mode'
                " is only valid for label_interpolation"
            )
            raise ValueError(msg)
        self.image_interpolation = parsed_image_interpolation
        self.label_interpolation = _parse_interpolation(label_interpolation)
        self.one_hot_label_interpolation = _parse_one_hot_label_interpolation(
            one_hot_label_interpolation,
        )
        self.antialias = _parse_antialias(antialias)
        self.default_pad_value = _parse_default_pad_value(default_pad_value)
        if not isinstance(default_pad_label, Number):
            msg = f"default_pad_label must be numeric, got {type(default_pad_label)}"
            raise TypeError(msg)
        self.default_pad_label = float(default_pad_label)

    @property
    def supports_per_instance_params(self) -> bool:
        return True

    @property
    def supports_per_instance_p(self) -> bool:
        # Per-element gating requires a shape-preserving transform so the
        # gated-out element is a true no-op. A resampling target changes
        # the grid, so keep batch-wide gating in that case.
        return self.target is None

    def _sample_one(
        self,
        shape: TypeThreeInts,
        affine: AffineMatrix,
    ) -> tuple[
        np.ndarray | None,
        Tensor | None,
        tuple[float, float, float] | None,
        bool,
    ]:
        """Sample one set of affine and elastic parameters.

        Args:
            shape: Spatial shape used to build the affine and to suppress
                out-of-plane components for 2D inputs.
            affine: Affine of the reference image.

        Returns:
            A tuple `(forward_affine, control_points, max_displacement,
            has_geometry)` where `has_geometry` is `True` when either an
            affine or an elastic component is present.
        """
        sampled_scales = _sample_scales(self.scales, self.isotropic)
        sampled_degrees = self.degrees.sample()
        sampled_translation = self.translation.sample()
        has_affine = _has_affine_component(
            sampled_scales,
            sampled_degrees,
            sampled_translation,
        )
        control_points, max_displacement = _resolve_control_points(
            self.control_points,
            self.num_control_points,
            self.max_displacement,
            self.locked_borders,
        )
        has_elastic = control_points is not None
        forward_affine = None
        if has_affine:
            forward_affine = _build_forward_affine(
                scales=sampled_scales,
                degrees=sampled_degrees,
                translation=sampled_translation,
                center=self.center,
                shape=shape,
                affine=affine,
            )
        return (
            forward_affine,
            control_points,
            max_displacement,
            (has_affine or has_elastic),
        )

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Sample random parameters and resolve the output space.

        Scales, degrees, translation, and control-point displacements are
        sampled per batch element when per-instance augmentation is
        active (the default for batches), and once otherwise.

        Returns:
            Dict of serializable parameters for `apply_transform` and
            history replay.
        """
        images = self._get_images(batch)
        if not images:
            return {"selected_images": []}

        _, first_batch = next(iter(images.items()))
        first_shape = _get_spatial_shape(first_batch)
        first_affine = first_batch.affines[0]

        params: dict[str, Any] = {
            "selected_images": list(images.keys()),
            "original": _serialize_space((first_shape, first_affine)),
            "affine_first": self.affine_first,
            "elastic_model": self.elastic_model,
            "image_interpolation": self.image_interpolation,
            "label_interpolation": self.label_interpolation,
            "one_hot_label_interpolation": self.one_hot_label_interpolation,
            "antialias": self.antialias,
            "default_pad_value": self.default_pad_value,
            "default_pad_label": self.default_pad_label,
        }

        n = self._resolve_n(batch)
        if n is None:
            forward_affine, control_points, max_displacement, has_geometry = (
                self._sample_one(first_shape, first_affine)
            )
            if has_geometry:
                _check_shared_space(images, first_shape, first_affine)
            # Resolve the (possibly random) target after sampling the
            # geometry so the RNG stream matches the batch-shared path.
            target_space = _resolve_target_space(
                self.target,
                batch,
                first_shape,
                first_affine,
            )
            params["target"] = _serialize_space(target_space)
            params["affine_matrix"] = _serialize_matrix(forward_affine)
            params["control_points"] = _serialize_control_points(control_points)
            params["max_displacement"] = (
                list(max_displacement) if max_displacement else None
            )
            return params

        keep = self._keep_mask(batch, n)
        affine_list, control_points_list, displacement_list, any_geometry = (
            self._sample_per_element_geometry(n, first_shape, first_affine, keep)
        )
        if any_geometry:
            _check_shared_space(images, first_shape, first_affine)
        target_space = _resolve_target_space(
            self.target,
            batch,
            first_shape,
            first_affine,
        )
        params["target"] = _serialize_space(target_space)
        params["affine_matrix"] = affine_list
        params["control_points"] = control_points_list
        params["max_displacement"] = displacement_list
        self._tag_batched(
            params,
            batch,
            n,
            keep,
            ["affine_matrix", "control_points", "max_displacement"],
        )
        return params

    def _sample_per_element_geometry(
        self,
        n: int,
        first_shape: TypeThreeInts,
        first_affine: AffineMatrix,
        keep: Tensor | None,
    ) -> tuple[list[Any], list[Any], list[Any], bool]:
        """Sample serializable geometry for each batch element.

        Gated-out elements (``keep[index]`` is false) contribute ``None``
        placeholders so the per-element lists stay aligned with the batch.

        Args:
            n: Number of batch elements.
            first_shape: Spatial shape of the first image.
            first_affine: Affine of the first image.
            keep: Per-element keep mask, or ``None`` to keep all elements.

        Returns:
            The affine, control-point and max-displacement lists plus a
            flag indicating whether any element produced a geometry
            transform.
        """
        affine_list: list[Any] = []
        control_points_list: list[Any] = []
        displacement_list: list[Any] = []
        any_geometry = False
        for index in range(n):
            kept = keep is None or bool(keep[index])
            if not kept:
                affine_list.append(None)
                control_points_list.append(None)
                displacement_list.append(None)
                continue
            forward_affine, control_points, max_displacement, has_geometry = (
                self._sample_one(first_shape, first_affine)
            )
            any_geometry = any_geometry or has_geometry
            affine_list.append(_serialize_matrix(forward_affine))
            control_points_list.append(_serialize_control_points(control_points))
            displacement_list.append(
                list(max_displacement) if max_displacement else None
            )
        return affine_list, control_points_list, displacement_list, any_geometry

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Apply the spatial mapping to every selected image in *batch*.

        One sampling grid is built per batch element when per-instance
        parameters are present, and a single shared grid otherwise.
        """
        selected_images = params.get("selected_images", [])
        if not selected_images:
            return batch

        target_space = _deserialize_space(params["target"])

        affine_matrix, control_points, max_displacement, per_sample = (
            _resolve_spatial_params(params)
        )
        is_noop = (
            target_space is None
            and affine_matrix is None
            and control_points is None
            and max_displacement is None
            and per_sample is None
        )
        if is_noop:
            # A true no-op (no resampling and no geometry, e.g. every
            # element gated out) must leave the data and the per-sample
            # affines untouched instead of rebuilding an identity grid.
            return batch
        _apply_spatial_to_batch(
            batch=batch,
            image_names=selected_images,
            target_space=target_space,
            affine_matrix=affine_matrix,
            control_points=control_points,
            max_displacement=max_displacement,
            affine_first=params["affine_first"],
            # Parameters recorded before the B-spline model used trilinear
            elastic_model=params.get("elastic_model", TRILINEAR_ELASTIC_MODEL),
            image_interpolation=params["image_interpolation"],
            label_interpolation=params["label_interpolation"],
            one_hot_label_interpolation=params.get(
                "one_hot_label_interpolation",
                "linear",
            ),
            antialias=params.get("antialias", False),
            default_pad_value=params["default_pad_value"],
            default_pad_label=float(params["default_pad_label"]),
            per_sample=per_sample,
        )
        return batch

    @property
    def invertible(self) -> bool:
        """Whether this transform can be inverted."""
        return True

    def inverse(self, params: dict[str, Any]) -> _SpatialInverse:
        """Build the inverse transform from recorded parameters.

        The affine component is inverted exactly.  The elastic component
        is approximated by negating the sampled displacement field.  The
        `affine_first` flag is flipped so that the inverse operations
        run in the opposite order. Per-instance parameters are inverted
        element by element.

        Args:
            params: The parameter dict produced by `make_params`.

        Returns:
            A `_SpatialInverse` that resamples back to the original grid.
        """
        original_space = _deserialize_space(params["original"])
        if original_space is None:
            msg = "Spatial inverse needs the original output space"
            raise RuntimeError(msg)

        common: dict[str, Any] = {
            "target": original_space,
            "affine_first": not params["affine_first"],
            "elastic_model": params.get("elastic_model", TRILINEAR_ELASTIC_MODEL),
            "image_interpolation": params["image_interpolation"],
            "label_interpolation": params["label_interpolation"],
            "one_hot_label_interpolation": params.get(
                "one_hot_label_interpolation",
                "linear",
            ),
            "default_pad_value": params["default_pad_value"],
            "default_pad_label": float(params["default_pad_label"]),
            "copy": False,
            # Invert only the images the forward pass actually transformed,
            # so excluded images (e.g. label maps) are not resampled.
            "include": params["selected_images"],
        }

        batched_keys = params.get("_batched_keys") or []
        if "affine_matrix" in batched_keys:
            per_sample = _invert_per_sample(params)
            return _SpatialInverse(
                affine_matrix=None,
                control_points=None,
                per_sample=per_sample,
                **common,
            )

        affine_matrix = _deserialize_matrix(params["affine_matrix"])
        inverse_affine = None
        if affine_matrix is not None:
            inverse_affine = np.linalg.inv(affine_matrix)
        control_points = _deserialize_control_points(params["control_points"])
        inverse_control_points = None
        if control_points is not None:
            inverse_control_points = -control_points
        return _SpatialInverse(
            affine_matrix=inverse_affine,
            control_points=inverse_control_points,
            **common,
        )


class _SpatialInverse(SpatialTransform):
    """Concrete inverse of [`Spatial`][torchio.Spatial], used for history replay.

    Stores the exact inverse affine matrix, the negated elastic field,
    and the original output space so that `apply_inverse_transform`
    can restore the geometry of images transformed by [`Spatial`][torchio.Spatial].
    """

    def __init__(
        self,
        *,
        target: TypeTargetSpace,
        affine_matrix: npt.ArrayLike | None,
        control_points: TypeControlPoints | None,
        affine_first: bool,
        elastic_model: TypeElasticModel = BSPLINE_ELASTIC_MODEL,
        image_interpolation: TypeImageInterpolation,
        label_interpolation: TypeLabelInterpolation,
        one_hot_label_interpolation: TypeImageInterpolation = "linear",
        default_pad_value: TypePadValue | float,
        default_pad_label: float,
        per_sample: _PerSampleGrids | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.target = target
        self.affine_matrix = (
            np.asarray(affine_matrix, dtype=np.float64).copy()
            if affine_matrix is not None
            else None
        )
        self.control_points = (
            _parse_control_points(control_points)
            if control_points is not None
            else None
        )
        self.per_sample = per_sample
        self.affine_first = affine_first
        self.elastic_model = _parse_elastic_model(elastic_model)
        self.image_interpolation = cast(
            TypeImageInterpolation,
            _parse_interpolation(image_interpolation),
        )
        self.label_interpolation = _parse_interpolation(label_interpolation)
        self.one_hot_label_interpolation = _parse_one_hot_label_interpolation(
            one_hot_label_interpolation,
        )
        self.default_pad_value = _parse_default_pad_value(default_pad_value)
        self.default_pad_label = float(default_pad_label)

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Return empty params; all state is stored in instance attributes."""
        return {}

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Resample back to the recorded original space."""
        max_displacement = None
        if self.per_sample is None and self.control_points is not None:
            max_displacement = _max_abs_displacement(self.control_points)
        _apply_spatial_to_batch(
            batch=batch,
            image_names=list(self._get_images(batch)),
            target_space=self.target,
            affine_matrix=self.affine_matrix,
            control_points=self.control_points,
            max_displacement=max_displacement,
            affine_first=self.affine_first,
            elastic_model=self.elastic_model,
            image_interpolation=self.image_interpolation,
            label_interpolation=self.label_interpolation,
            one_hot_label_interpolation=self.one_hot_label_interpolation,
            antialias=False,
            default_pad_value=self.default_pad_value,
            default_pad_label=self.default_pad_label,
            per_sample=self.per_sample,
        )
        return batch


class Resample(Spatial):
    r"""Resample images to a different space.

    Convenience wrapper around [`Spatial`][torchio.Spatial] exposing
    only the resampling parameters.

    Args:
        target: Output space (see [`Spatial`][torchio.Spatial]).
            Defaults to 1 mm isotropic.
        image_interpolation: See [`Spatial`][torchio.Spatial].
        label_interpolation: See [`Spatial`][torchio.Spatial].
        one_hot_label_interpolation: See [`Spatial`][torchio.Spatial].
        antialias: See [`Spatial`][torchio.Spatial].
        **kwargs: See [`Transform`][torchio.Transform].

    Warning:
        `antialias="box"` (exact partial volumes) only supports output
        grids whose axes are aligned with the input axes: resampling to
        a spacing, or to a reference image with the same orientation.
        An oblique image is fine as long as the output keeps its
        orientation. A target grid rotated with respect to the input,
        e.g. a reference image with another orientation, raises a
        `ValueError`; there is no exact partial volume path for it yet.
        The other modes accept any target but are not exact when
        downsampling.

    Examples:
        >>> import torchio as tio
        >>> transform = tio.Resample(2)               # 2 mm isotropic
        >>> transform = tio.Resample("t1")            # match "t1" space
        >>> transform = tio.Resample((1, 1, 3))       # anisotropic
        >>> # Partial-volume-aware label resampling
        >>> transform = tio.Resample(
        ...     2,
        ...     label_interpolation="label",
        ...     antialias=True,
        ... )
        >>> # Exact partial volumes, for any downsampling factor
        >>> transform = tio.Resample(
        ...     0.9,
        ...     label_interpolation="label",
        ...     antialias="box",
        ... )
    """

    def __init__(
        self,
        target: TypeTarget = 1,
        image_interpolation: TypeImageInterpolation | int = "linear",
        label_interpolation: TypeLabelInterpolation | int = "nearest",
        one_hot_label_interpolation: TypeImageInterpolation | int = "linear",
        antialias: TypeAntialias = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            target=target,
            image_interpolation=image_interpolation,
            label_interpolation=label_interpolation,
            one_hot_label_interpolation=one_hot_label_interpolation,
            antialias=antialias,
            **kwargs,
        )


class Affine(Spatial):
    r"""Apply a random or fixed affine transform.

    Convenience wrapper around [`Spatial`][torchio.Spatial] exposing
    only the affine parameters.  The affine matrix data structure is
    available as [`AffineMatrix`][torchio.AffineMatrix].

    Args:
        scales: See [`Spatial`][torchio.Spatial].
            Default: `1.0` (no scaling).
        degrees: See [`Spatial`][torchio.Spatial].
            Default: `0.0` (no rotation).
        translation: See [`Spatial`][torchio.Spatial].
        isotropic: See [`Spatial`][torchio.Spatial].
        center: See [`Spatial`][torchio.Spatial].
        default_pad_value: See [`Spatial`][torchio.Spatial].
        default_pad_label: See [`Spatial`][torchio.Spatial].
        image_interpolation: See [`Spatial`][torchio.Spatial].
        label_interpolation: See [`Spatial`][torchio.Spatial].
        one_hot_label_interpolation: See [`Spatial`][torchio.Spatial].
        **kwargs: See [`Transform`][torchio.Transform].

    Examples:
        >>> import torchio as tio
        >>> transform = tio.Affine(degrees=(-15, 15))
        >>> transform = tio.Affine(scales=1.0, degrees=(0, 0, 90))
    """

    def __init__(
        self,
        *,
        scales: TypeParameterValue = 1.0,
        degrees: TypeParameterValue = 0.0,
        translation: TypeParameterValue = 0.0,
        isotropic: bool = False,
        center: TypeCenter = "image",
        default_pad_value: TypePadValue | float = "minimum",
        default_pad_label: int | float = 0,
        image_interpolation: TypeImageInterpolation | int = "linear",
        label_interpolation: TypeLabelInterpolation | int = "nearest",
        one_hot_label_interpolation: TypeImageInterpolation | int = "linear",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            scales=scales,
            degrees=degrees,
            translation=translation,
            isotropic=isotropic,
            center=center,
            default_pad_value=default_pad_value,
            default_pad_label=default_pad_label,
            image_interpolation=image_interpolation,
            label_interpolation=label_interpolation,
            one_hot_label_interpolation=one_hot_label_interpolation,
            **kwargs,
        )
        self._warn_if_noop(
            is_noop=(
                self.scales.is_constant(1.0)
                and self.degrees.is_constant(0.0)
                and self.translation.is_constant(0.0)
            ),
            hint="degrees=(-15, 15)",
        )


class ElasticDeformation(Spatial):
    r"""Apply a dense random elastic deformation.

    Convenience wrapper around [`Spatial`][torchio.Spatial] exposing
    only the elastic parameters.

    A random displacement is assigned to a coarse grid of control
    points and interpolated to the image resolution with a cubic
    B-spline (default) or trilinearly, see *elastic_model*.

    Args:
        control_points: See [`Spatial`][torchio.Spatial].
        num_control_points: See [`Spatial`][torchio.Spatial].
        max_displacement: See [`Spatial`][torchio.Spatial].
            Default: `7.5` mm.
        locked_borders: See [`Spatial`][torchio.Spatial].
        elastic_model: See [`Spatial`][torchio.Spatial].
        image_interpolation: See [`Spatial`][torchio.Spatial].
        label_interpolation: See [`Spatial`][torchio.Spatial].
        one_hot_label_interpolation: See [`Spatial`][torchio.Spatial].
        **kwargs: See [`Transform`][torchio.Transform].

    Examples:
        >>> import torchio as tio
        >>> transform = tio.ElasticDeformation()
        >>> transform = tio.ElasticDeformation(
        ...     max_displacement=10,
        ...     num_control_points=5,
        ... )
    """

    def __init__(
        self,
        *,
        control_points: TypeControlPoints | None = None,
        num_control_points: int | TypeThreeInts = 7,
        max_displacement: TypeParameterValue = 7.5,
        locked_borders: int = 2,
        elastic_model: TypeElasticModel = BSPLINE_ELASTIC_MODEL,
        image_interpolation: TypeImageInterpolation | int = "linear",
        label_interpolation: TypeLabelInterpolation | int = "nearest",
        one_hot_label_interpolation: TypeImageInterpolation | int = "linear",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            control_points=control_points,
            num_control_points=num_control_points,
            max_displacement=max_displacement,
            locked_borders=locked_borders,
            elastic_model=elastic_model,
            image_interpolation=image_interpolation,
            label_interpolation=label_interpolation,
            one_hot_label_interpolation=one_hot_label_interpolation,
            **kwargs,
        )


def _invert_per_sample(params: dict[str, Any]) -> _PerSampleGrids:
    """Build per-element inverse grid inputs from per-instance params.

    Affine matrices are inverted exactly and elastic fields are negated,
    matching the batch-shared inverse. Identity (`None`) elements stay
    identity.

    Args:
        params: The per-instance parameter dict from `make_params`.

    Returns:
        A `_PerSampleGrids` with inverted per-element parameters.
    """
    inverse_affines: list[np.ndarray | None] = []
    inverse_control_points: list[Tensor | None] = []
    inverse_displacements: list[tuple[float, float, float] | None] = []
    for matrix, field in zip(
        params["affine_matrix"],
        params["control_points"],
        strict=True,
    ):
        affine = _deserialize_matrix(matrix)
        inverse_affines.append(np.linalg.inv(affine) if affine is not None else None)
        control_points = _deserialize_control_points(field)
        if control_points is not None:
            control_points = -control_points
            inverse_displacements.append(_max_abs_displacement(control_points))
        else:
            inverse_displacements.append(None)
        inverse_control_points.append(control_points)
    return _PerSampleGrids(
        inverse_affines,
        inverse_control_points,
        inverse_displacements,
    )


def _resolve_spatial_params(
    params: dict[str, Any],
) -> tuple[
    np.ndarray | None,
    Tensor | None,
    tuple[float, float, float] | None,
    _PerSampleGrids | None,
]:
    """Deserialize spatial params into shared or per-sample grid inputs.

    Returns:
        A tuple `(affine_matrix, control_points, max_displacement,
        per_sample)`. For batch-shared params the first three are
        populated and `per_sample` is `None`. For per-instance params
        with at least one geometric element, only `per_sample` is
        populated. Per-instance params with no geometry collapse to the
        shared no-op path (all `None`).
    """
    batched_keys = params.get("_batched_keys") or []
    if "affine_matrix" not in batched_keys:
        affine_matrix = _deserialize_matrix(params["affine_matrix"])
        control_points = _deserialize_control_points(params["control_points"])
        max_displacement = _deserialize_max_displacement(params["max_displacement"])
        return affine_matrix, control_points, max_displacement, None

    affine_matrices = [_deserialize_matrix(m) for m in params["affine_matrix"]]
    control_points_list = [
        _deserialize_control_points(c) for c in params["control_points"]
    ]
    displacements = [
        _deserialize_max_displacement(d) for d in params["max_displacement"]
    ]
    has_geometry = any(m is not None for m in affine_matrices) or any(
        c is not None for c in control_points_list
    )
    if not has_geometry:
        return None, None, None, None
    return (
        None,
        None,
        None,
        _PerSampleGrids(
            affine_matrices,
            control_points_list,
            displacements,
        ),
    )


def _build_grid_per_sample_checked(
    *,
    per_sample: _PerSampleGrids,
    first_img_batch: ImagesBatch,
    input_shape: TypeThreeInts,
    input_affine: AffineMatrix,
    output_shape: TypeThreeInts,
    output_affine: AffineMatrix,
    affine_first: bool,
    elastic_model: TypeElasticModel = BSPLINE_ELASTIC_MODEL,
) -> _PerSampleSamplingGrid:
    """Build per-element sampling grids after validating the batch size.

    Args:
        per_sample: The per-element geometry recorded at sampling time.
        first_img_batch: First selected image batch (provides device and
            batch size).
        input_shape: Spatial shape of the input grid.
        input_affine: Affine of the input grid.
        output_shape: Spatial shape of the output grid.
        output_affine: Affine of the output grid.
        affine_first: Whether the affine is applied before the elastic
            displacement.

    Returns:
        The per-element sampling grids, computed slab by slab.

    Raises:
        RuntimeError: If the number of recorded elements does not match
            the batch size.
    """
    if len(per_sample.affine_matrices) != first_img_batch.batch_size:
        msg = (
            "Per-instance spatial parameters were recorded for"
            f" {len(per_sample.affine_matrices)} elements but the batch"
            f" has {first_img_batch.batch_size}"
        )
        raise RuntimeError(msg)
    # Each element uses the shared single-grid builder with its own affine
    # matrix and elastic field, so the per-instance path inherits the exact
    # geometry of the batch-shared path. A `None` affine and `None` field
    # yield an identity grid (used for gated-out elements).
    grids = [
        _SamplingGrid(
            input_shape=input_shape,
            input_affine=input_affine,
            output_shape=output_shape,
            output_affine=output_affine,
            affine_matrix=per_sample.affine_matrices[index],
            control_points=per_sample.control_points[index],
            max_displacement=per_sample.max_displacements[index],
            affine_first=affine_first,
            elastic_model=elastic_model,
            device=first_img_batch.data.device,
        )
        for index in range(len(per_sample.affine_matrices))
    ]
    return _PerSampleSamplingGrid(grids)


def _passthrough_indices(per_sample: _PerSampleGrids) -> list[int]:
    """Indices of batch elements with no geometry (identity / gated out).

    Args:
        per_sample: The per-element geometry recorded at sampling time.

    Returns:
        Indices whose affine and control points are both ``None``, i.e.
        elements that should pass through a no-target resample unchanged.
    """
    return [
        index
        for index, affine in enumerate(per_sample.affine_matrices)
        if affine is None and per_sample.control_points[index] is None
    ]


def _restore_spatial_output_affines(
    img_batch: ImagesBatch,
    *,
    original_data: Tensor,
    original_affines: list[AffineMatrix],
    output_affine: AffineMatrix,
    passthrough: list[int],
) -> None:
    """Set the output affines and restore no-op (passthrough) elements.

    Every resampled element adopts *output_affine*. Passthrough elements
    (no geometry, no target) instead keep their original data and affine
    so that per-element gating is an exact no-op for them, undoing the
    tiny perturbation introduced by the float32 identity resample.

    Args:
        img_batch: The image batch whose data/affines are updated in place.
        original_data: The input data, before resampling.
        original_affines: The input affines, before resampling.
        output_affine: The affine shared by every resampled element.
        passthrough: Indices of elements to restore exactly.
    """
    new_affines = [output_affine.clone() for _ in img_batch.affines]
    if passthrough:
        data = img_batch.data
        for index in passthrough:
            data[index] = original_data[index]
            new_affines[index] = original_affines[index]
        img_batch.data = data
    img_batch.affines[:] = new_affines


def _apply_spatial_to_batch(
    *,
    batch: SubjectsBatch,
    image_names: list[str],
    target_space: TypeTargetSpace | None,
    affine_matrix: np.ndarray | None,
    control_points: Tensor | None,
    max_displacement: tuple[float, float, float] | None,
    affine_first: bool,
    elastic_model: TypeElasticModel = BSPLINE_ELASTIC_MODEL,
    image_interpolation: TypeImageInterpolation,
    label_interpolation: TypeLabelInterpolation,
    one_hot_label_interpolation: TypeImageInterpolation = "linear",
    antialias: TypeAntialias,
    default_pad_value: TypePadValue | float,
    default_pad_label: float,
    per_sample: _PerSampleGrids | None = None,
) -> None:
    """Apply the spatial mapping to all selected images in *batch*.

    One sampling grid is built for each distinct input space (shape and
    affine) among the selected images, so that images on different grids
    are all mapped to the same output space. The grid is shared by every
    sample in the batch. When *per_sample* is given, one grid is built
    per batch element so each element is augmented independently. Only
    the interpolation mode and fill value change per image type.

    Raises:
        RuntimeError: If the samples of the batch have different affines
            for the same image.
    """
    if not image_names:
        return

    first_img_batch = batch.images[image_names[0]]
    first_shape = _get_spatial_shape(first_img_batch)
    first_affine = first_img_batch.affines[0]
    output_shape = target_space[0] if target_space is not None else first_shape
    output_affine = target_space[1] if target_space is not None else first_affine

    # Elements with no geometry and no target resampling must be exact
    # no-ops, but the batched per-sample resample computes through an
    # identity grid in float32, so restore those rows afterwards.
    passthrough = (
        _passthrough_indices(per_sample)
        if per_sample is not None and target_space is None
        else []
    )

    groups = _group_by_input_space(batch, image_names)
    box = antialias == BOX_ANTIALIAS
    gaussian = antialias is True or antialias == "gaussian"

    for input_shape, input_affine, group_names in groups:
        names = group_names
        if box:
            weights = _box_weights_for_space(
                input_shape=input_shape,
                input_affine=input_affine,
                output_shape=output_shape,
                output_affine=output_affine,
                affine_matrix=affine_matrix,
                control_points=control_points,
                per_sample=per_sample,
            )
            # Scalar images and "label"-mode label maps use the box filter;
            # other label maps are sampled on the grid below, unfiltered
            names = []
            for name in group_names:
                img_batch = batch.images[name]
                interpolation = _interpolation_for_batch(
                    img_batch,
                    image_interpolation=image_interpolation,
                    label_interpolation=label_interpolation,
                )
                if img_batch.is_label and interpolation != LABEL_INTERPOLATION:
                    names.append(name)
                    continue
                _resample_image_batch_box(
                    img_batch,
                    weights=weights,
                    output_affine=output_affine,
                    default_pad_value=default_pad_value,
                    default_pad_label=default_pad_label,
                )
            if not names:
                continue
        img_batch = batch.images[names[0]]
        grid: _GridSlabs
        if per_sample is None:
            grid = _SamplingGrid(
                input_shape=input_shape,
                input_affine=input_affine,
                output_shape=output_shape,
                output_affine=output_affine,
                affine_matrix=affine_matrix,
                control_points=control_points,
                max_displacement=max_displacement,
                affine_first=affine_first,
                elastic_model=elastic_model,
                device=img_batch.data.device,
            )
        else:
            grid = _build_grid_per_sample_checked(
                per_sample=per_sample,
                first_img_batch=img_batch,
                input_shape=input_shape,
                input_affine=input_affine,
                output_shape=output_shape,
                output_affine=output_affine,
                affine_first=affine_first,
                elastic_model=elastic_model,
            )
        for name in names:
            _resample_image_batch(
                batch.images[name],
                grid=grid,
                input_affine=input_affine,
                output_affine=output_affine,
                image_interpolation=image_interpolation,
                label_interpolation=label_interpolation,
                one_hot_label_interpolation=one_hot_label_interpolation,
                antialias=gaussian,
                default_pad_value=default_pad_value,
                default_pad_label=default_pad_label,
                passthrough=passthrough,
            )


def _parse_antialias(antialias: TypeAntialias) -> TypeAntialias:
    """Validate the *antialias* argument of [`Spatial`][torchio.Spatial]."""
    if isinstance(antialias, bool) or antialias in ("gaussian", BOX_ANTIALIAS):
        return antialias
    msg = f'antialias must be a bool, "gaussian" or "box", got {antialias!r}'
    raise ValueError(msg)


def _box_weights_for_space(
    *,
    input_shape: TypeThreeInts,
    input_affine: AffineMatrix,
    output_shape: TypeThreeInts,
    output_affine: AffineMatrix,
    affine_matrix: np.ndarray | None,
    control_points: Tensor | None,
    per_sample: _PerSampleGrids | None,
) -> list[np.ndarray]:
    """Compute the per-axis weights of the box filter.

    Returns:
        One `(n_out, n_in)` weight matrix per axis.

    Raises:
        ValueError: If the output axes are not aligned with the input axes
            or the transform includes a deformation.
    """
    msg = (
        'antialias="box" requires the output axes to be aligned with the'
        " input axes, without rotation, shear or elastic deformation"
    )
    if control_points is not None or per_sample is not None:
        raise ValueError(msg)
    transform_inv = (
        np.eye(4)
        if affine_matrix is None
        else np.linalg.inv(np.asarray(affine_matrix, dtype=np.float64))
    )
    matrix = np.linalg.inv(input_affine.numpy()) @ transform_inv
    matrix = matrix @ output_affine.numpy()
    linear = matrix[:3, :3]
    scales = np.diag(linear)
    off_diagonal = linear - np.diag(scales)
    if np.abs(off_diagonal).max() > 1e-6 * np.abs(scales).max():
        raise ValueError(msg)
    return [
        _box_weights_1d(
            scale=float(scales[axis]),
            offset=float(matrix[axis, 3]),
            input_size=input_shape[axis],
            output_size=output_shape[axis],
        )
        for axis in range(3)
    ]


def _box_weights_1d(
    *,
    scale: float,
    offset: float,
    input_size: int,
    output_size: int,
) -> np.ndarray:
    """Compute the weights mapping the input to the output along one axis.

    The center of output voxel `o` is at input voxel coordinate
    `scale * o + offset`. When the output voxel is larger than the input
    voxel (`|scale| > 1`), the weight of input voxel `i` is the fraction of
    the output voxel covered by `[i - 0.5, i + 0.5]`. Otherwise, the
    weights are those of linear interpolation, using the edge voxel for
    sources within half a voxel of the input. Rows of output voxels
    partly or fully outside the input sum to less than one.

    Args:
        scale: Output voxel size in input voxels (negative if flipped).
        offset: Input coordinate of the center of the first output voxel.
        input_size: Number of input voxels.
        output_size: Number of output voxels.

    Returns:
        `(output_size, input_size)` weight matrix.
    """
    centers = scale * np.arange(output_size) + offset
    width = abs(scale)
    weights = np.zeros((output_size, input_size), dtype=np.float64)
    if width > 1:
        low = (centers - width / 2)[:, np.newaxis]
        high = (centers + width / 2)[:, np.newaxis]
        edges = np.arange(input_size)[np.newaxis]
        overlap = np.minimum(high, edges + 0.5) - np.maximum(low, edges - 0.5)
        return np.clip(overlap, 0, None) / width
    inside = (centers >= -0.5) & (centers < input_size - 0.5)
    rows = np.flatnonzero(inside)
    sources = np.clip(centers[rows], 0, input_size - 1)
    lower = np.minimum(np.floor(sources).astype(int), max(input_size - 2, 0))
    upper = np.minimum(lower + 1, input_size - 1)
    fraction = sources - lower
    np.add.at(weights, (rows, lower), 1 - fraction)
    np.add.at(weights, (rows, upper), fraction)
    return weights


def _apply_box_weights(
    data: Tensor,
    weights: list[Tensor],
    to_float: Callable[[Tensor], Tensor] | None = None,
) -> Tensor:
    """Apply per-axis weight matrices to a `(B, C, I, J, K)` tensor.

    The output is computed on slabs along the first spatial axis: each
    slab of output planes reads only the input planes it overlaps, so
    memory holds the input, the output and one slab.

    Args:
        data: `(B, C, I, J, K)` tensor.
        weights: One `(n_out, n_in)` matrix per axis.
        to_float: Function converting a slab to floating point, e.g. the
            mask of a label. Defaults to `Tensor.float`.

    Returns:
        `(B, C, I', J', K')` filtered tensor.
    """
    if to_float is None:
        to_float = Tensor.float
    weights_i, weights_j, weights_k = weights
    batch_size, channels, size_i, size_j, size_k = data.shape
    output = torch.empty(
        batch_size,
        channels,
        weights_i.shape[0],
        weights_j.shape[0],
        weights_k.shape[0],
        dtype=weights_i.dtype,
        device=data.device,
    )
    plane_size = batch_size * channels * size_j * size_k
    input_planes = max(1, _BOX_SLAB_ELEMENTS // plane_size)
    planes_per_output = max(1.0, size_i / max(1, weights_i.shape[0]))
    step = max(1, int(input_planes / planes_per_output))
    columns = torch.arange(size_i, device=data.device)
    for start in range(0, weights_i.shape[0], step):
        rows = weights_i[start : start + step]
        used = columns[(rows != 0).any(dim=0)]
        if used.numel() == 0:
            output[:, :, start : start + step] = 0
            continue
        first, last = int(used[0]), int(used[-1]) + 1
        slab = to_float(data[:, :, first:last])
        # A matrix product on the last axis avoids a permuted copy
        slab = slab @ weights_k.T
        slab = einsum(slab, weights_j, "b c i j k, o j -> b c i o k")
        output[:, :, start : start + step] = einsum(
            slab,
            rows[:, first:last],
            "b c i j k, o i -> b c o j k",
        )
    return output


_BOX_SLAB_ELEMENTS = 2**25


def _resample_image_batch_box(
    img_batch: ImagesBatch,
    *,
    weights: list[np.ndarray],
    output_affine: AffineMatrix,
    default_pad_value: TypePadValue | float,
    default_pad_label: float,
) -> None:
    """Resample a scalar image or a `"label"`-mode label map with the box filter."""
    data = img_batch.data
    device = data.device
    weight_tensors = [
        torch.as_tensor(w, dtype=torch.float32, device=device) for w in weights
    ]
    # Fraction of each output voxel that lies inside the input
    sum_i, sum_j, sum_k = (w.sum(dim=1) for w in weight_tensors)
    coverage = einsum(sum_i, sum_j, sum_k, "i, j, k -> i j k")
    missing = rearrange(1 - coverage, "i j k -> 1 1 i j k")
    blocks = _box_blocks(weights)
    output_shape = (weights[0].shape[0], weights[1].shape[0], weights[2].shape[0])
    if img_batch.is_label:
        if data.shape[1] > 1:
            if blocks is None:
                resampled = _apply_box_weights(data, weight_tensors)
            else:
                resampled = _pool_blocks(data, blocks, output_shape)
            channel = int(default_pad_label)
            if channel == default_pad_label and 0 <= channel < data.shape[1]:
                resampled[:, channel : channel + 1] += missing
            if data.dtype.is_floating_point:
                resampled = resampled.to(data.dtype)
        else:
            resampled = _box_label_argmax(
                data,
                weight_tensors,
                blocks=blocks,
                output_shape=output_shape,
                missing=missing,
                default_pad_label=default_pad_label,
            )
    else:
        fill_value = _batch_fill_value(
            img_batch,
            default_pad_value=default_pad_value,
            default_pad_label=default_pad_label,
        )
        if blocks is None:
            filtered = _apply_box_weights(data, weight_tensors)
        else:
            filtered = _pool_blocks(data, blocks, output_shape)
        fill = _prepare_fill_value(fill_value, filtered)
        resampled = filtered if fill is None else filtered + missing * fill
    img_batch.data = resampled
    img_batch.affines[:] = [output_affine.clone() for _ in img_batch.affines]


def _box_blocks(weights: list[np.ndarray]) -> list[tuple[int, int]] | None:
    """Detect box weights that average blocks of whole input voxels.

    This is the case of an integer downsampling factor (or a factor of 1)
    on a grid whose voxel edges fall on input voxel edges: output voxel
    `o` along an axis averages input voxels `factor * o + start` to
    `factor * o + start + factor - 1`, some of which may be outside the
    input.

    Args:
        weights: One `(n_out, n_in)` weight matrix per axis.

    Returns:
        One `(factor, start)` pair per axis, or `None` if any axis is not
        an exact block average.
    """
    blocks = []
    for matrix in weights:
        n_out, n_in = matrix.shape
        peak = matrix.max()
        if peak <= 0:
            return None
        factor = round(1 / peak)
        if factor < 1 or abs(peak * factor - 1) > 1e-9:
            return None
        # Offset of the blocks, read on a row fully inside the input
        full_rows = np.flatnonzero((matrix > 0).sum(axis=1) == factor)
        if full_rows.size == 0:
            return None
        row = int(full_rows[0])
        start = int(np.flatnonzero(matrix[row])[0]) - factor * row
        expected = np.zeros_like(matrix)
        for row in range(n_out):
            low = max(0, factor * row + start)
            high = min(n_in, factor * row + start + factor)
            if low < high:
                expected[row, low:high] = 1 / factor
        if not np.allclose(matrix, expected, rtol=0, atol=1e-9):
            return None
        blocks.append((factor, start))
    return blocks


def _block_slab(
    data: Tensor,
    blocks: list[tuple[int, int]],
    rows: tuple[int, int],
    output_shape: TypeThreeInts,
    *,
    fill: float | int,
    convert: Callable[[Tensor], Tensor],
) -> Tensor:
    """Gather the input blocks of a slab of output planes.

    Args:
        data: `(B, C, I, J, K)` input tensor.
        blocks: Per-axis `(factor, start)` pairs.
        rows: First and last (excluded) output planes along the first
            axis.
        output_shape: Spatial shape of the output.
        fill: Value of the voxels of the blocks outside the input.
        convert: Function converting the gathered input voxels.

    Returns:
        `(B, C, n, f_i, J', f_j, K', f_k)` tensor, with `n` output planes.
    """
    batch_size, channels = data.shape[:2]
    sizes = [rows[1] - rows[0], output_shape[1], output_shape[2]]
    firsts = [rows[0], 0, 0]
    targets = []
    sources = []
    for axis, ((factor, start), size, first) in enumerate(
        zip(blocks, sizes, firsts, strict=True),
    ):
        low = start + factor * first
        high = low + factor * size
        source_low = max(low, 0)
        source_high = min(high, data.shape[2 + axis])
        if source_low >= source_high:
            source_low = source_high = 0
        targets.append(slice(source_low - low, source_high - low))
        sources.append(slice(source_low, source_high))
    gathered = convert(data[:, :, sources[0], sources[1], sources[2]])
    shape = [factor * size for (factor, _), size in zip(blocks, sizes, strict=True)]
    slab = torch.full(
        (batch_size, channels, *shape),
        fill,
        dtype=gathered.dtype,
        device=data.device,
    )
    slab[:, :, targets[0], targets[1], targets[2]] = gathered
    (fi, _), (fj, _), (fk, _) = blocks
    return slab.view(
        batch_size,
        channels,
        sizes[0],
        fi,
        sizes[1],
        fj,
        sizes[2],
        fk,
    )


def _block_rows_step(
    blocks: list[tuple[int, int]],
    output_shape: TypeThreeInts,
    elements_per_voxel: int,
) -> int:
    """Number of output planes per slab for the block paths."""
    voxels = blocks[0][0] * output_shape[1] * blocks[1][0] * output_shape[2]
    voxels *= blocks[2][0]
    return max(1, _BOX_SLAB_ELEMENTS // max(1, voxels * elements_per_voxel))


def _pool_blocks(
    data: Tensor,
    blocks: list[tuple[int, int]],
    output_shape: TypeThreeInts,
) -> Tensor:
    """Average blocks of input voxels (box filter with integer factors).

    Voxels of the blocks outside the input count as zero, as in
    `_apply_box_weights`.

    Args:
        data: `(B, C, I, J, K)` tensor.
        blocks: Per-axis `(factor, start)` pairs from `_box_blocks`.
        output_shape: Spatial shape of the output.

    Returns:
        `(B, C, I', J', K')` float32 tensor.
    """
    batch_size, channels = data.shape[:2]
    output = torch.empty(
        batch_size,
        channels,
        *output_shape,
        dtype=torch.float32,
        device=data.device,
    )
    volume = blocks[0][0] * blocks[1][0] * blocks[2][0]
    step = _block_rows_step(blocks, output_shape, batch_size * channels)
    for start in range(0, output_shape[0], step):
        stop = min(start + step, output_shape[0])
        slab = _block_slab(
            data,
            blocks,
            (start, stop),
            output_shape,
            fill=0,
            convert=Tensor.float,
        )
        output[:, :, start:stop] = slab.sum(dim=(3, 5, 7)) / volume
    return output


def _block_label_mode(
    data: Tensor,
    blocks: list[tuple[int, int]],
    *,
    labels: Tensor,
    pad: Tensor,
    output_shape: TypeThreeInts,
) -> Tensor:
    """Most frequent label of each block of input voxels.

    Voxels of the blocks outside the input count for *pad*. Ties go to
    the smallest label.

    Args:
        data: `(B, 1, I, J, K)` label tensor.
        blocks: Per-axis `(factor, start)` pairs from `_box_blocks`.
        labels: Sorted labels of *data*, including *pad*.
        pad: Label of the outside of the input.
        output_shape: Spatial shape of the output.

    Returns:
        `(B, 1, I', J', K')` label tensor with the input dtype.
    """
    batch_size = data.shape[0]
    num_labels = len(labels)
    volume = blocks[0][0] * blocks[1][0] * blocks[2][0]
    sorted_labels = labels.to(torch.float64)
    pad_index = int(torch.searchsorted(sorted_labels, pad.to(torch.float64)))
    output = torch.empty(batch_size, 1, *output_shape, dtype=data.dtype)
    output = output.to(data.device)
    plane = output_shape[1] * output_shape[2]
    rows_per_slab = max(
        1,
        _BOX_SLAB_ELEMENTS // max(1, batch_size * plane * max(num_labels, volume)),
    )

    def to_index(values: Tensor) -> Tensor:
        return torch.searchsorted(sorted_labels, values.to(torch.float64))

    count_dtype = torch.int16 if volume < 2**15 else torch.int32
    for start in range(0, output_shape[0], rows_per_slab):
        stop = min(start + rows_per_slab, output_shape[0])
        slab = _block_slab(
            data,
            blocks,
            (start, stop),
            output_shape,
            fill=pad_index,
            convert=to_index,
        )
        # (B, 1, n, fi, J', fj, K', fk) -> (voxels, block)
        slab = rearrange(slab, "b 1 n x j y k z -> (b n j k) (x y z)")
        counts = torch.zeros(
            slab.shape[0],
            num_labels,
            dtype=count_dtype,
            device=data.device,
        )
        ones = torch.ones(1, 1, dtype=count_dtype, device=data.device)
        counts.scatter_add_(1, slab, ones.expand_as(slab))
        # argmax returns the first maximum, i.e. the smallest label
        best = labels[counts.argmax(dim=1)]
        output[:, :, start:stop] = rearrange(
            best,
            "(b n j k) -> b 1 n j k",
            b=batch_size,
            n=stop - start,
            j=output_shape[1],
        )
    return output


def _unique_by_slabs(data: Tensor, extra: Tensor) -> Tensor:
    """Return the sorted unique values of *data* and *extra*.

    The values are collected on slabs along the last axis, since
    `torch.unique` on a large volume needs several times its memory.
    """
    size_k = data.shape[-1]
    slab_size = max(1, _BOX_SLAB_ELEMENTS // max(1, data[..., :1].numel()))
    values = [extra]
    for start in range(0, size_k, slab_size):
        values.append(torch.unique(data[..., start : start + slab_size]))
    return torch.unique(torch.cat(values))


def _box_label_argmax(
    data: Tensor,
    weights: list[Tensor],
    *,
    blocks: list[tuple[int, int]] | None = None,
    output_shape: TypeThreeInts | None = None,
    missing: Tensor,
    default_pad_label: float,
) -> Tensor:
    """Assign each output voxel the label with the largest partial volume.

    The labels are processed one at a time, keeping the running maximum,
    so memory does not grow with the number of labels. The part of an
    output voxel outside the input counts for *default_pad_label*. Ties
    go to the smallest label. With *blocks* (integer factors), the labels
    of each block are counted in one pass instead.

    Args:
        data: `(B, 1, I, J, K)` label batch.
        weights: Per-axis box weights.
        blocks: Per-axis `(factor, start)` of the output blocks, from
            `_box_blocks`, or `None`.
        output_shape: Spatial shape of the output, needed with *blocks*.
        missing: `(1, 1, I', J', K')` fraction of each output voxel outside
            the input.
        default_pad_label: Label of the outside of the input.

    Returns:
        `(B, 1, I', J', K')` label batch with the input dtype.
    """
    pad = torch.tensor(default_pad_label, dtype=data.dtype, device=data.device)
    labels = _unique_by_slabs(data, extra=pad.reshape(1))
    if blocks is not None and output_shape is not None:
        return _block_label_mode(
            data,
            blocks,
            labels=labels,
            pad=pad,
            output_shape=output_shape,
        )
    best_volume = None
    best_label = None
    for label in labels:
        volume = _apply_box_weights(
            data,
            weights,
            to_float=lambda slab, label=label: (slab == label).float(),
        )
        if label == pad:
            volume = volume + missing
        if best_volume is None or best_label is None:
            best_volume = volume
            best_label = torch.full_like(volume, float(label), dtype=data.dtype)
            continue
        better = volume > best_volume
        best_volume = torch.where(better, volume, best_volume)
        best_label = torch.where(better, label, best_label)
    assert best_label is not None
    return best_label


def _group_by_input_space(
    batch: SubjectsBatch,
    image_names: list[str],
) -> list[tuple[TypeThreeInts, AffineMatrix, list[str]]]:
    """Group the selected images by input shape and affine.

    Args:
        batch: The batch being transformed.
        image_names: Names of the selected images.

    Returns:
        One `(shape, affine, names)` tuple per distinct input space, in
        the order of the first image of each group.

    Raises:
        RuntimeError: If the samples of the batch have different affines
            for the same image, since a single grid is used for all of
            them.
    """
    groups: dict[tuple, tuple[TypeThreeInts, AffineMatrix, list[str]]] = {}
    for name in image_names:
        img_batch = batch.images[name]
        affine = img_batch.affines[0]
        for other in img_batch.affines[1:]:
            if not torch.allclose(other.data, affine.data, rtol=1e-6, atol=1e-6):
                msg = (
                    "The samples of the batch have different affines for image"
                    f' "{name}". Spatial transforms use one grid for the whole'
                    " batch: apply them to each subject separately"
                )
                raise RuntimeError(msg)
        shape = _get_spatial_shape(img_batch)
        key = (shape, tuple(affine.data.flatten().tolist()))
        if key not in groups:
            groups[key] = (shape, affine, [])
        groups[key][2].append(name)
    return list(groups.values())


def _resample_image_batch(
    img_batch: ImagesBatch,
    *,
    grid: _GridSlabs,
    input_affine: AffineMatrix,
    output_affine: AffineMatrix,
    image_interpolation: TypeImageInterpolation,
    label_interpolation: TypeLabelInterpolation,
    one_hot_label_interpolation: TypeImageInterpolation = "linear",
    antialias: bool,
    default_pad_value: TypePadValue | float,
    default_pad_label: float,
    passthrough: list[int],
) -> None:
    """Resample a single image batch and restore no-op elements.

    Args:
        img_batch: The image batch to resample in place.
        grid: The shared or per-sample sampling grid.
        input_affine: Affine of the input volume.
        output_affine: Affine shared by every resampled element.
        image_interpolation: Interpolation mode for scalar images.
        label_interpolation: Interpolation mode for label maps.
        one_hot_label_interpolation: Per-channel interpolation used by the
            ``"label"`` partial-volume mode.
        antialias: Whether to blur scalar images before downsampling.
        default_pad_value: Fill value for out-of-bounds scalar samples.
        default_pad_label: Fill value for out-of-bounds label samples.
        passthrough: Indices of no-op elements to restore exactly.
    """
    original_data = img_batch.data
    original_affines = list(img_batch.affines)
    is_label = img_batch.is_label
    interpolation = _interpolation_for_batch(
        img_batch,
        image_interpolation=image_interpolation,
        label_interpolation=label_interpolation,
    )
    if is_label and interpolation == LABEL_INTERPOLATION:
        img_batch.data = _resample_label_partial_volume(
            img_batch.data,
            grid,
            input_affine=input_affine,
            output_affine=output_affine,
            antialias=antialias,
            one_hot_label_interpolation=one_hot_label_interpolation,
            default_pad_label=float(default_pad_label),
        )
    else:
        fill_value = _batch_fill_value(
            img_batch,
            default_pad_value=default_pad_value,
            default_pad_label=default_pad_label,
        )
        data = img_batch.data
        # Antialias: blur ScalarImages before downsampling.
        if antialias and not is_label:
            data = _antialias_batch(data, input_affine, output_affine)
        img_batch.data = _sample(
            data,
            grid,
            interpolation=interpolation,
            fill_value=fill_value,
        )
    _restore_spatial_output_affines(
        img_batch,
        original_data=original_data,
        original_affines=original_affines,
        output_affine=output_affine,
        passthrough=passthrough,
    )


def _resample_label_partial_volume(
    data: Tensor,
    grid: _GridSlabs,
    *,
    input_affine: AffineMatrix,
    output_affine: AffineMatrix,
    antialias: TypeAntialias,
    one_hot_label_interpolation: TypeImageInterpolation = "linear",
    default_pad_label: float,
) -> Tensor:
    r"""Resample a discrete label map in a partial-volume-aware way.

    Nearest-neighbor resampling of a label map produces staircase artifacts
    and can drop thin structures, especially when downsampling. This helper
    instead:

    1. one-hot encodes the label map using the unique label values present
       (robust to non-contiguous labels such as $\{0, 2, 5\}$),
    2. optionally Gaussian-smooths each channel before downsampling when
       *antialias* is `True` (using the same `_antialias_sigmas` as the
       intensity antialiasing path, from Cardoso et al., MICCAI 2015),
    3. resamples every channel with *one_hot_label_interpolation*
       (`"linear"` by default; higher-order B-spline modes give smoother
       boundaries, which is useful when upsampling), and
    4. takes the per-voxel argmax to recover the discrete labels.

    This single-channel pipeline (`C == 1`) fills out-of-bounds voxels with
    *default_pad_label*. Without antialiasing, a map with many labels is
    one-hot encoded a group of labels at a time (see `_ONE_HOT_ELEMENTS`),
    keeping the running maximum, so the one-hot volume of all the labels
    is never stored; the result is the same.

    Multi-channel inputs (`C > 1`, an already one-hot or probabilistic map)
    take a different path: their channels are resampled with
    *one_hot_label_interpolation* **without** re-encoding or an argmax, and
    the partial-volume result is returned as floating point so the
    interpolated fractions are not truncated. Out-of-bounds voxels get `1`
    in the channel whose index is *default_pad_label* (the background, `0`
    by default) and `0` in the others, so the channels still sum to one.

    Args:
        data: `(B, C, I, J, K)` label batch. When `C == 1` the full one-hot
            pipeline is used. When `C > 1` the channels are resampled
            without re-encoding (see above).
        grid: Shared or per-sample sampling grid, in input voxel
            coordinates.
        input_affine: Affine of the input grid.
        output_affine: Affine of the output grid.
        antialias: Whether to Gaussian-smooth the one-hot channels before
            downsampling.
        one_hot_label_interpolation: Interpolation used to resample the
            one-hot channels (`"nearest"`, `"linear"`, or a higher-order
            B-spline mode). Defaults to `"linear"`.
        default_pad_label: Value assigned to out-of-bounds voxels for
            single-channel (`C == 1`) inputs. For multi-channel inputs, the
            index of the channel set to `1` out of bounds; if it is not a
            valid channel index, every channel is `0` out of bounds.

    Returns:
        Resampled `(B, 1, I_out, J_out, K_out)` label batch with the input
        dtype when `C == 1`. When `C > 1`, a `(B, C, ...)` partial-volume
        batch is returned: the input dtype is preserved for floating-point
        inputs, otherwise the output is `float32` to avoid truncating the
        interpolated values.
    """
    if data.shape[1] > 1:
        return _resample_multichannel_label(
            data,
            grid,
            input_affine=input_affine,
            output_affine=output_affine,
            antialias=antialias,
            one_hot_label_interpolation=one_hot_label_interpolation,
            default_pad_label=default_pad_label,
        )

    labels = _unique_by_slabs(data, data.new_empty(0))
    values = rearrange(data[:, 0], "b i j k -> b 1 i j k")
    group_size = len(labels)
    if not antialias:
        # The Gaussian filter of the antialiasing is applied to all the
        # channels at once, as its convolution is not guaranteed to give
        # the same values for another number of channels
        group_size = max(1, _ONE_HOT_ELEMENTS // max(1, values.numel()))
    if group_size >= len(labels):
        targets = rearrange(labels, "n -> 1 n 1 1 1")
        one_hot = (values == targets).float()
        if antialias:
            one_hot = _antialias_batch(one_hot, input_affine, output_affine)

        def to_labels(sampled: Tensor, voxel_grid: Tensor) -> Tensor:
            del voxel_grid
            winners = sampled.argmax(dim=1)
            resampled = labels[winners]
            # In-bounds voxels keep partition of unity (channels sum to ~1).
            # The sampler fills voxels whose source is more than half a
            # voxel outside the input with 0, so their channels sum to 0 and
            # they are set to default_pad_label, as for intensity images.
            in_bounds = sampled.sum(dim=1) > 0.5
            resampled = torch.where(
                in_bounds,
                resampled,
                torch.full_like(resampled, default_pad_label),
            )
            return rearrange(resampled, "b i j k -> b 1 i j k")

        return _sample(
            one_hot,
            grid,
            interpolation=one_hot_label_interpolation,
            fill_value=0.0,
            channels=1,
            dtype=data.dtype,
            finish_slab=to_labels,
        )
    return _resample_label_by_groups(
        values,
        labels,
        grid,
        group_size=group_size,
        one_hot_label_interpolation=one_hot_label_interpolation,
        default_pad_label=default_pad_label,
    )


def _resample_label_by_groups(
    values: Tensor,
    labels: Tensor,
    grid: _GridSlabs,
    *,
    group_size: int,
    one_hot_label_interpolation: TypeImageInterpolation,
    default_pad_label: float,
) -> Tensor:
    """Partial-volume label resampling, one group of labels at a time.

    Gives the result of `_resample_label_partial_volume` on a single
    one-hot volume: the winner of each voxel is the first label with the
    largest resampled fraction (the argmax of all the channels, since a
    later group must be strictly larger to win), and a voxel is inside the
    input if its fractions sum to more than 0.5. The sums are accumulated
    over the groups, but they are either 0 (outside, every channel is
    filled with 0) or close to 1 (inside), so the test is unchanged.

    Args:
        values: `(B, 1, I, J, K)` label batch.
        labels: Sorted unique labels of *values*.
        grid: Shared or per-sample sampling grid.
        group_size: Number of labels encoded at once.
        one_hot_label_interpolation: Interpolation of the one-hot channels.
        default_pad_label: Value of the out-of-bounds voxels.

    Returns:
        Resampled `(B, 1, I_out, J_out, K_out)` label batch.
    """
    batch_size = values.shape[0]
    output_shape = grid.output_shape
    device = values.device
    best = torch.empty((batch_size, *output_shape), device=device)
    index_dtype = (
        torch.int16 if len(labels) <= torch.iinfo(torch.int16).max else torch.int32
    )
    winner = torch.empty(
        (batch_size, *output_shape),
        dtype=index_dtype,
        device=device,
    )
    total = torch.empty((batch_size, *output_shape), device=device)
    for first in range(0, len(labels), group_size):
        group = labels[first : first + group_size]
        one_hot = (values == rearrange(group, "n -> 1 n 1 1 1")).float()

        def update(
            sampled: Tensor,
            voxel_grid: Tensor,
            start: int,
            stop: int,
            first: int = first,
        ) -> None:
            del voxel_grid
            index = sampled.argmax(dim=1, keepdim=True)
            value = sampled.gather(1, index)[:, 0]
            index = index[:, 0].to(index_dtype) + first
            sums = sampled.sum(dim=1)
            if first == 0:
                best[:, start:stop] = value
                winner[:, start:stop] = index
                total[:, start:stop] = sums
                return
            better = value > best[:, start:stop]
            best[:, start:stop] = torch.where(better, value, best[:, start:stop])
            winner[:, start:stop] = torch.where(
                better,
                index,
                winner[:, start:stop],
            )
            total[:, start:stop] += sums

        _for_each_slab(
            one_hot,
            grid,
            interpolation=one_hot_label_interpolation,
            fill_value=0.0,
            callback=update,
        )
        del one_hot
    out = torch.empty(
        (batch_size, 1, *output_shape),
        dtype=values.dtype,
        device=device,
    )
    for start, stop in _slab_bounds(output_shape, batch_size):
        resampled = labels[winner[:, start:stop].long()]
        in_bounds = total[:, start:stop] > 0.5
        resampled = torch.where(
            in_bounds,
            resampled,
            torch.full_like(resampled, default_pad_label),
        )
        out[:, 0, start:stop] = resampled
    return out


def _resample_multichannel_label(
    data: Tensor,
    grid: _GridSlabs,
    *,
    input_affine: AffineMatrix,
    output_affine: AffineMatrix,
    antialias: TypeAntialias,
    one_hot_label_interpolation: TypeImageInterpolation,
    default_pad_label: float,
) -> Tensor:
    """Resample the channels of a one-hot or probabilistic label map.

    Out-of-bounds voxels are zero in every channel except the background
    channel *default_pad_label*, set to one (if it is a channel index).
    See `_resample_label_partial_volume`.
    """
    smoothed = data.float()
    if antialias:
        smoothed = _antialias_batch(smoothed, input_affine, output_affine)
    channel = int(default_pad_label)
    has_background = channel == default_pad_label and 0 <= channel < data.shape[1]
    input_shape = grid.input_shape

    def add_background(sampled: Tensor, voxel_grid: Tensor) -> Tensor:
        if not has_background:
            return sampled
        # Resampling a constant volume gives 1 inside and 0 out of bounds
        inside = _in_bounds(voxel_grid, input_shape).float()
        sampled[:, channel : channel + 1] += 1 - inside
        return sampled

    dtype = data.dtype if data.dtype.is_floating_point else torch.float32
    return _sample(
        smoothed,
        grid,
        interpolation=one_hot_label_interpolation,
        fill_value=0.0,
        dtype=dtype,
        finish_slab=add_background,
    )


def _resolve_target_space(
    target: TypeTarget,
    batch: SubjectsBatch,
    first_shape: TypeThreeInts,
    first_affine: AffineMatrix,
) -> TypeTargetSpace | None:
    """Convert the user-facing *target* specification to `(shape, affine)`.

    Accepts scalars (isotropic spacing), 3-tuples (per-axis spacing), image
    names in the subject, file paths, `Image` instances, or explicit
    `(shape, affine)` pairs.  Returns `None` when the output grid should
    match the input grid.
    """
    if target is None:
        return None
    if isinstance(target, Image):
        return target.spatial_shape, target.affine.clone()
    if isinstance(target, (str, Path)):
        return _target_from_string_or_path(target, batch, first_shape, first_affine)
    if _is_target_space_tuple(target):
        shape, affine = target
        return _parse_target_space_tuple(shape, affine)
    # Remaining cases: int, float, tuple of numbers, list, ndarray, or a
    # random spacing spec (range, Choice, or Distribution).
    if not isinstance(
        target, (int, float, tuple, list, np.ndarray, Choice, Distribution)
    ):
        msg = f'Target not understood: "{target}"'
        raise ValueError(msg)
    spacing = _resolve_target_spacing(target)
    return _compute_new_shape_affine(first_shape, first_affine, spacing)


def _target_from_string_or_path(
    target: str | Path,
    batch: SubjectsBatch,
    first_shape: TypeThreeInts,
    first_affine: AffineMatrix,
) -> TypeTargetSpace:
    """Resolve a string or Path target (file, image name, or spacing)."""
    path = Path(target)
    if path.is_file():
        image = ScalarImage(path)
        return image.spatial_shape, image.affine.clone()
    if isinstance(target, str) and target in batch.images:
        reference = batch.images[target]
        return _get_spatial_shape(reference), reference.affines[0].clone()
    msg = (
        f'Unknown target "{target}". Pass a file path, an image name in the'
        " subject, an Image, or a spacing specification"
    )
    raise ValueError(msg)


def _resolve_target_spacing(
    value: TypeSpacingSpec,
) -> TypeSpacing:
    """Resolve a (possibly random) spacing spec to a positive 3-tuple.

    Scalars and 3-number sequences are deterministic. Ranges (a 2-tuple
    `(lo, hi)` or a 6-tuple of per-axis ranges), a `Choice`, or a
    `torch.distributions.Distribution` are sampled once, here, at apply time,
    using the same convention as the other spatial parameters. NumPy arrays are
    treated as deterministic 3-element spacings.

    Args:
        value: A scalar, sequence, range, `Choice`, or `Distribution`.

    Returns:
        A strictly-positive `(sx, sy, sz)` spacing tuple.
    """
    if isinstance(value, np.ndarray):
        return _parse_spacing(tuple(float(v) for v in value.flat))
    if isinstance(value, (int, float)):
        return _parse_spacing(float(value))
    spec = tuple(value) if isinstance(value, list) else value
    sampled = _ParameterRange(spec).sample()
    return _parse_spacing(sampled)


_SHAPE_RELATIVE_TOLERANCE = 1e-6


def _compute_new_shape_affine(
    shape: TypeThreeInts,
    affine: AffineMatrix,
    spacing: TypeSpacing,
) -> TypeTargetSpace:
    """Compute the output shape and affine for a target voxel spacing.

    The output grid is centered on the same physical center as the input
    grid.  Axes with a single voxel (size 1) are left unchanged.
    """
    old_spacing = np.asarray(affine.spacing, dtype=np.float64)
    new_spacing = np.asarray(spacing, dtype=np.float64)
    old_shape = np.asarray(shape, dtype=np.float64)

    # The relative tolerance keeps rounding errors of the affine (e.g. a
    # spacing of 0.2499999961 instead of 0.25) from losing a voxel
    ratio = old_shape * old_spacing / new_spacing
    new_shape = np.floor(ratio * (1 + _SHAPE_RELATIVE_TOLERANCE))
    new_shape[old_shape == 1] = 1

    # Keep the physical center of the volume fixed when changing spacing.
    rotation = affine.direction.cpu().numpy()
    old_origin = np.asarray(affine.origin, dtype=np.float64)
    old_center = old_origin + rotation @ (((old_shape - 1) / 2) * old_spacing)
    new_origin = old_center - rotation @ (((new_shape - 1) / 2) * new_spacing)

    new_affine = np.eye(4, dtype=np.float64)
    new_affine[:3, :3] = rotation * new_spacing
    new_affine[:3, 3] = new_origin
    return (
        (int(new_shape[0]), int(new_shape[1]), int(new_shape[2])),
        AffineMatrix(new_affine),
    )


class _GridSlabs:
    """Sampling grid in input voxel coordinates, computed slab by slab.

    The slab `[start, stop)` holds the source coordinates of the output
    voxels whose first index is in that range. Every coordinate is computed
    from its own output index by elementwise operations, so a slab is,
    bit for bit, the corresponding part of the whole grid, which is never
    stored. The last slab is cached, so a grid that fits in one slab is
    computed once for all the images.

    Attributes:
        input_shape: Spatial shape of the input volume.
        output_shape: Spatial shape of the output volume.
        batched: Whether the slabs have a leading batch dimension (one grid
            per batch element).
    """

    batched = False

    def __init__(
        self,
        input_shape: TypeThreeInts,
        output_shape: TypeThreeInts,
    ) -> None:
        self.input_shape = input_shape
        self.output_shape = output_shape
        self._cache: tuple[tuple[int, int], Tensor] | None = None

    def slab(self, start: int, stop: int) -> Tensor:
        """Return the grid of the output planes `start` to `stop - 1`."""
        if self._cache is not None and self._cache[0] == (start, stop):
            return self._cache[1]
        grid = self._compute(start, stop)
        self._cache = ((start, stop), grid)
        return grid

    def full(self) -> Tensor:
        """Return the whole grid (for tests and small volumes)."""
        return self.slab(0, self.output_shape[0])

    def _compute(self, start: int, stop: int) -> Tensor:
        raise NotImplementedError


class _SamplingGrid(_GridSlabs):
    """Grid shared by all the batch elements. See `_build_sampling_grid`."""

    def __init__(
        self,
        *,
        input_shape: TypeThreeInts,
        input_affine: AffineMatrix,
        output_shape: TypeThreeInts,
        output_affine: AffineMatrix,
        affine_matrix: np.ndarray | None,
        control_points: Tensor | None,
        max_displacement: tuple[float, float, float] | None,
        affine_first: bool,
        elastic_model: TypeElasticModel = BSPLINE_ELASTIC_MODEL,
        device: torch.device,
    ) -> None:
        super().__init__(input_shape, output_shape)
        self.device = device
        self.affine_first = affine_first
        self.elastic_model = elastic_model
        self.mapping = _output_to_input_voxel_matrix(
            input_affine=input_affine,
            output_affine=output_affine,
            affine_matrix=affine_matrix,
            device=device,
        )
        self.control_points: Tensor | None = None
        if control_points is None:
            return
        output_spacing = np.asarray(output_affine.spacing, dtype=np.float64)
        if max_displacement is None:
            max_displacement = _max_abs_displacement(control_points)
        _check_folding(
            control_points.cpu().numpy(),
            max_displacement,
            output_shape,
            output_spacing,
            elastic_model=elastic_model,
        )
        self.control_points = control_points.to(device=device, dtype=torch.float32)
        # Convert mm displacements to voxel offsets using the spacing.
        self.output_spacing = torch.as_tensor(
            output_affine.spacing,
            dtype=torch.float32,
            device=device,
        )
        if affine_first and elastic_model == BSPLINE_ELASTIC_MODEL:
            self.field_planes = _bspline_planes(self.control_points, output_shape)
        elif affine_first:
            self.field_planes = _displacement_planes(
                self.control_points,
                output_shape,
            )
        else:
            self.affine_in_output = _output_to_input_voxel_matrix(
                input_affine=output_affine,
                output_affine=output_affine,
                affine_matrix=affine_matrix,
                device=device,
            )
            self.output_to_input = _output_to_input_voxel_matrix(
                input_affine=input_affine,
                output_affine=output_affine,
                affine_matrix=None,
                device=device,
            )

    def _compute(self, start: int, stop: int) -> Tensor:
        # Coordinates are handled one axis at a time, broadcast instead of
        # stored, and only stacked into (I, J, K, 3) at the end
        x, y, z = _output_voxel_axes(self.output_shape, self.device, start, stop)
        if self.control_points is None:
            return torch.stack(_map_voxel_axes(x, y, z, self.mapping), dim=-1)

        if self.affine_first:
            # The grid pulls values from the input, so the operation applied
            # first to the image is applied last to the output coordinates:
            # displace the output coordinates, then map them with the
            # inverse affine to the input.
            field = self._field_slab(start, stop)
            spacing = self.output_spacing
            x = x + field[0] / spacing[0]
            y = y + field[1] / spacing[1]
            z = z + field[2] / spacing[2]
            return torch.stack(_map_voxel_axes(x, y, z, self.mapping), dim=-1)

        # Elastic first: apply the inverse affine within the output grid,
        # displace the result with the field read at that location, then
        # resample to the input grid.
        mapped = torch.stack(
            _map_voxel_axes(x, y, z, self.affine_in_output),
            dim=-1,
        )
        displacement = _displacement_at(
            self.control_points,
            mapped,
            self.output_shape,
            elastic_model=self.elastic_model,
        )
        deformed = mapped + displacement / self.output_spacing
        return _apply_voxel_mapping(deformed, self.output_to_input)

    def _field_slab(self, start: int, stop: int) -> Tensor:
        """Displacement in mm of the output planes `start` to `stop - 1`.

        This is the only place where the dense elastic field is computed:
        another field model only needs to return the same `(3, planes, J,
        K)` values for any slab, identical to those of the whole field.
        """
        if self.elastic_model == BSPLINE_ELASTIC_MODEL:
            return _bspline_slab(self.field_planes, self.output_shape[0], start, stop)
        return _displacement_slab(
            self.field_planes,
            self.output_shape[0],
            start,
            stop,
        )


class _PerSampleSamplingGrid(_GridSlabs):
    """One grid per batch element; slabs are `(B, planes, J, K, 3)`."""

    batched = True

    def __init__(self, grids: list[_SamplingGrid]) -> None:
        super().__init__(grids[0].input_shape, grids[0].output_shape)
        self.grids = grids

    def _compute(self, start: int, stop: int) -> Tensor:
        return torch.stack([grid._compute(start, stop) for grid in self.grids])


def _build_sampling_grid(
    *,
    input_shape: TypeThreeInts,
    input_affine: AffineMatrix,
    output_shape: TypeThreeInts,
    output_affine: AffineMatrix,
    affine_matrix: np.ndarray | None,
    control_points: Tensor | None,
    max_displacement: tuple[float, float, float] | None,
    affine_first: bool,
    elastic_model: TypeElasticModel = BSPLINE_ELASTIC_MODEL,
    device: torch.device,
) -> Tensor:
    """Build a sampling grid in **input voxel coordinates**.

    The grid maps each output voxel to its source location in the input
    volume.  The mapping is:

    .. code-block:: text

        output voxel  →  world  →  (optional inverse affine)  →  input voxel

    When elastic control points are provided, the displacement field
    (in mm, defined over the output grid) is converted to voxel offsets
    and added to the output coordinates.  The `affine_first` flag
    controls whether the affine mapping or the elastic displacement is
    applied first to the image. Since the grid pulls values from the
    input, the operation applied first to the image is applied last to
    the coordinates: with `affine_first=True`, a voxel at $x$ is
    sampled at $T^{-1}(x + d(x))$; with `affine_first=False`, it is
    sampled at $y + d(y)$, where $y = T^{-1}(x)$.

    The transforms do not store this grid: they compute it in slabs with
    `_SamplingGrid`, which this function calls for the whole volume.

    Returns:
        Grid tensor with shape `(I_out, J_out, K_out, 3)` in input
        voxel coordinates.
    """
    return _SamplingGrid(
        input_shape=input_shape,
        input_affine=input_affine,
        output_shape=output_shape,
        output_affine=output_affine,
        affine_matrix=affine_matrix,
        control_points=control_points,
        max_displacement=max_displacement,
        affine_first=affine_first,
        elastic_model=elastic_model,
        device=device,
    ).full()


def _sample_displacement_field(
    control_points: Tensor,
    coords: Tensor,
    output_shape: TypeThreeInts,
) -> Tensor:
    """Read the displacement field at arbitrary output voxel coordinates.

    The dense field computed by
    [`_upsample_displacement_field`][] is the trilinear interpolation
    of the control points over the output grid. This function evaluates
    that interpolation at *coords*, using the border value outside the
    grid.

    Args:
        control_points: `(n_i, n_j, n_k, 3)` displacements in mm.
        coords: `(I, J, K, 3)` output voxel coordinates.
        output_shape: Spatial shape of the output grid.

    Returns:
        `(I, J, K, 3)` displacements in mm.
    """
    field = rearrange(control_points, "i j k d -> 1 d k j i")
    grid = _voxel_coordinates_to_grid(coords, output_shape)
    sampled = functional.grid_sample(
        field,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return rearrange(sampled, "1 d k j i -> i j k d")


def _output_to_input_voxel_matrix(
    *,
    input_affine: AffineMatrix,
    output_affine: AffineMatrix,
    affine_matrix: np.ndarray | None,
    device: torch.device,
) -> Tensor:
    """Compute the 4x4 matrix mapping output voxels to input voxels.

    The composition is `A_in^{-1} @ T^{-1} @ A_out` where *T* is the
    optional world-space affine transform.
    """
    input_affine_inv = np.linalg.inv(input_affine.numpy())
    transform_inv = (
        np.eye(4, dtype=np.float64)
        if affine_matrix is None
        else np.linalg.inv(np.asarray(affine_matrix, dtype=np.float64))
    )
    matrix = input_affine_inv @ transform_inv @ output_affine.numpy()
    return torch.as_tensor(matrix, dtype=torch.float32, device=device)


def _output_voxel_axes(
    shape: TypeThreeInts,
    device: torch.device,
    start: int,
    stop: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Output voxel indices along each axis, shaped to broadcast together.

    Returns:
        Float32 indices `start` to `stop - 1` along the first axis, shaped
        `(I, 1, 1)`, and all the indices along the second and third axes,
        shaped `(1, J, 1)` and `(1, 1, K)`.
    """
    i = torch.arange(start, stop, dtype=torch.float32, device=device)
    j = torch.arange(shape[1], dtype=torch.float32, device=device)
    k = torch.arange(shape[2], dtype=torch.float32, device=device)
    return i[:, None, None], j[None, :, None], k[None, None, :]


def _apply_voxel_mapping(
    coords: Tensor,
    matrix: Tensor,
) -> Tensor:
    """Apply a 4x4 homogeneous matrix to an `(..., 3)` coordinate tensor.

    See `_map_voxel_axes`.
    """
    x, y, z = coords.unbind(dim=-1)
    return torch.stack(_map_voxel_axes(x, y, z, matrix), dim=-1)


def _map_voxel_axes(
    x: Tensor,
    y: Tensor,
    z: Tensor,
    matrix: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply a 4x4 homogeneous matrix to coordinates given axis by axis.

    The products are written with fused multiply-adds (`torch.addcmul`)
    in the order of the matrix product `[x, y, z, 1] @ matrix.T` of the
    BLAS library of each device: one chain of fused multiply-adds for
    cuBLAS, two partial sums for MKL on CPU. The coordinates are the
    same as with the matrix product (on CPU, except a few voxels that MKL
    computes in another order at the end of its blocks, which depend on
    its number of threads), but they no longer depend on the number of
    voxels, so the grid can be computed in slabs.

    Args:
        x: First coordinates.
        y: Second coordinates.
        z: Third coordinates (all three broadcast together).
        matrix: `(4, 4)` float32 matrix.

    Returns:
        The three mapped coordinates.
    """
    rows = matrix.to(x.dtype)
    mapped = []
    for row in rows[:3]:
        if x.device.type == "cuda":
            value = torch.addcmul(x * row[0], y, row[1])
            value = torch.addcmul(value, z, row[2]) + row[3]
        else:
            value = torch.addcmul(x * row[0], z, row[2]) + (y * row[1] + row[3])
        mapped.append(value)
    return mapped[0], mapped[1], mapped[2]


def _voxel_coordinates_to_grid(
    coords: Tensor,
    input_shape: TypeThreeInts,
) -> Tensor:
    """Normalize `(I, J, K, 3)` voxel coords to the `[-1, 1]` grid.

    `F.grid_sample` expects coordinates in `[-1, 1]` where `-1`
    maps to the first voxel and `+1` to the last.  The output is
    rearranged to `(1, K, J, I, 3)` to match PyTorch's `(D, H, W)`
    convention.
    """
    grid = _normalize_voxel_coordinates(coords, input_shape)
    # (I, J, K, 3) -> (1, K, J, I, 3) for grid_sample
    return rearrange(grid, "i j k d -> 1 k j i d")


def _voxel_coordinates_to_grid_batched(
    coords: Tensor,
    input_shape: TypeThreeInts,
) -> Tensor:
    """Normalize `(B, I, J, K, 3)` voxel coords to the `[-1, 1]` grid.

    Like [`_voxel_coordinates_to_grid`][] but keeps a leading batch
    dimension, producing `(B, K, J, I, 3)` for `F.grid_sample`.
    """
    grid = _normalize_voxel_coordinates(coords, input_shape)
    return rearrange(grid, "b i j k d -> b k j i d")


def _normalize_voxel_coordinates(
    coords: Tensor,
    input_shape: TypeThreeInts,
) -> Tensor:
    """Map voxel coordinates to `[-1, 1]` (first and last voxel centers)."""
    size_i = max(input_shape[0] - 1, 1)
    size_j = max(input_shape[1] - 1, 1)
    size_k = max(input_shape[2] - 1, 1)
    sizes = torch.tensor(
        [size_i, size_j, size_k],
        dtype=torch.float32,
        device=coords.device,
    )
    return 2.0 * coords / sizes - 1.0


def _slab_bounds(
    output_shape: TypeThreeInts,
    elements_per_voxel: int = 1,
) -> list[tuple[int, int]]:
    """Split the first output axis in slabs of about `_SLAB_ELEMENTS`.

    Args:
        output_shape: Spatial shape of the output.
        elements_per_voxel: Number of values computed for each output
            voxel (batch size times channels).

    Returns:
        The `(start, stop)` plane indices of each slab (at least one
        plane per slab).
    """
    plane = output_shape[1] * output_shape[2] * max(1, elements_per_voxel)
    step = max(1, _SLAB_ELEMENTS // max(1, plane))
    size = output_shape[0]
    return [(start, min(start + step, size)) for start in range(0, size, step)]


def _sample(
    data: Tensor,
    grid: _GridSlabs,
    *,
    interpolation: str,
    fill_value: float | Tensor,
    channels: int | None = None,
    dtype: torch.dtype | None = None,
    finish_slab: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> Tensor:
    """Resample a `(B, C, I, J, K)` batch on *grid*, one slab at a time.

    For interpolation orders 0-1 (nearest, linear), `F.grid_sample` is
    used (nearest-neighbor values are read directly when that gives the
    same result, see `_gather_nearest`). For orders 2+ (quadratic,
    cubic, ...), `interpol.grid_pull` provides high-order B-spline
    interpolation. Samples up to half a voxel outside the input use the
    edge value, as in SimpleITK; farther samples get *fill_value*.

    Args:
        data: `(B, C, I, J, K)` image batch.
        grid: Shared or per-sample sampling grid.
        interpolation: Interpolation mode name.
        fill_value: Scalar or per-channel fill for out-of-bounds samples.
        channels: Number of output channels (default: *C*), when
            *finish_slab* changes it.
        dtype: Output dtype (default: the dtype of *data*).
        finish_slab: Optional function of the sampled slab and its grid,
            returning the values to store.

    Returns:
        Resampled `(B, C, I_out, J_out, K_out)` tensor.
    """
    batch_size, num_channels = data.shape[:2]
    out = torch.empty(
        (
            batch_size,
            num_channels if channels is None else channels,
            *grid.output_shape,
        ),
        dtype=data.dtype if dtype is None else dtype,
        device=data.device,
    )

    def store(sampled: Tensor, voxel_grid: Tensor, start: int, stop: int) -> None:
        if finish_slab is not None:
            sampled = finish_slab(sampled, voxel_grid)
        # Same conversion as `sampled.to(out.dtype)`
        out[:, :, start:stop] = sampled

    _for_each_slab(
        data,
        grid,
        interpolation=interpolation,
        fill_value=fill_value,
        callback=store,
    )
    return out


def _for_each_slab(
    data: Tensor,
    grid: _GridSlabs,
    *,
    interpolation: str,
    fill_value: float | Tensor,
    callback: Callable[..., None],
) -> None:
    """Resample *data* slab by slab and pass each slab to *callback*.

    The slabs are computed exactly as the whole volume would be: the
    input is converted (or prefiltered, for B-splines) once, and each
    output voxel only depends on its own grid coordinate.

    Args:
        data: `(B, C, I, J, K)` image batch.
        grid: Shared or per-sample sampling grid.
        interpolation: Interpolation mode name.
        fill_value: Scalar or per-channel fill for out-of-bounds samples.
        callback: Called with the sampled slab `(B, C, planes, J, K)`
            (float32, or the dtype of *data* for directly read
            nearest-neighbor values), its grid and its `start` and `stop`
            planes.
    """
    batch_size, num_channels = data.shape[:2]
    input_shape = grid.input_shape
    order = _INTERPOLATION_TO_ORDER[interpolation]
    sample_slab: Callable[[Tensor], Tensor]
    if order == 0 and _float32_round_trip_is_exact(data):
        # Read the values instead of converting the volume to float32. The
        # fill value is converted as the float32 result would be.
        if not isinstance(fill_value, Tensor):
            fill_value = torch.tensor(fill_value, dtype=torch.float32)
        values = data.reshape(batch_size, num_channels, -1)

        def sample_slab(voxel_grid: Tensor) -> Tensor:
            return _gather_nearest(values, voxel_grid, input_shape)

    elif order <= 1:
        # (B, C, I, J, K) -> (B, C, K, J, I) for grid_sample
        source = rearrange(data, "b c i j k -> b c k j i").float()
        mode = _TORCH_INTERPOLATION_MODE[interpolation]

        def sample_slab(voxel_grid: Tensor) -> Tensor:
            return _grid_sample_slab(source, voxel_grid, input_shape, mode)

    else:
        coefficients = _spline_coefficients(data, order)

        def sample_slab(voxel_grid: Tensor) -> Tensor:
            return _grid_pull_slab(coefficients, voxel_grid, order)

    output_shape = grid.output_shape
    for start, stop in _slab_bounds(output_shape, batch_size * num_channels):
        voxel_grid = grid.slab(start, stop)
        sampled = sample_slab(voxel_grid)
        sampled = _fill_out_of_bounds(sampled, voxel_grid, input_shape, fill_value)
        callback(sampled, voxel_grid, start, stop)


def _grid_sample_slab(
    source: Tensor,
    voxel_grid: Tensor,
    input_shape: TypeThreeInts,
    mode: str,
) -> Tensor:
    """Resample with `F.grid_sample` (orders 0-1).

    Args:
        source: `(B, C, K, J, I)` float input.
        voxel_grid: `(I', J, K, 3)` shared or `(B, I', J, K, 3)`
            per-sample grid in input voxel coordinates.
        input_shape: Spatial shape of the input volume.
        mode: `F.grid_sample` mode.

    Returns:
        `(B, C, I', J, K)` samples.
    """
    if voxel_grid.ndim == 4:
        grid = _voxel_coordinates_to_grid(voxel_grid, input_shape)
        grid = grid.expand(source.shape[0], -1, -1, -1, -1)
    else:
        grid = _voxel_coordinates_to_grid_batched(voxel_grid, input_shape)
    # Samples up to half a voxel outside the input use the edge value, as
    # in SimpleITK; farther samples are filled by the caller.
    sampled = functional.grid_sample(
        source,
        grid,
        mode=mode,
        padding_mode="border",
        align_corners=True,
    )
    # (B, C, K, J, I) -> (B, C, I, J, K)
    return rearrange(sampled, "b c k j i -> b c i j k")


def _float32_round_trip_is_exact(data: Tensor) -> bool:
    """Whether converting *data* to float32 and back is the identity."""
    exact = (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.float16,
        torch.bfloat16,
        torch.float32,
    )
    if data.dtype in exact:
        return True
    if data.dtype in (torch.int32, torch.int64) and data.numel() > 0:
        low, high = data.aminmax()
        limit = 2**24
        return bool(low >= -limit) and bool(high <= limit)
    return False


def _gather_nearest(
    values: Tensor,
    voxel_grid: Tensor,
    input_shape: TypeThreeInts,
) -> Tensor:
    """Read the nearest-neighbor values of an input on *voxel_grid*.

    Gives the values of `F.grid_sample(mode="nearest",
    padding_mode="border", align_corners=True)` on the grid normalized by
    `_voxel_coordinates_to_grid`, without converting the input to float:
    as in PyTorch, a normalized coordinate $g$ is mapped back to
    $((g + 1) / 2) (n - 1)$, clamped to $[0, n - 1]$ and rounded half to
    even.

    Args:
        values: `(B, C, I * J * K)` flattened input.
        voxel_grid: `(I', J, K, 3)` shared or `(B, I', J, K, 3)`
            per-sample grid in input voxel coordinates.
        input_shape: Spatial shape of the input volume.

    Returns:
        `(B, C, I', J, K)` samples with the dtype of the input.
    """
    normalized = _normalize_voxel_coordinates(voxel_grid, input_shape)
    last = torch.tensor(
        [size - 1 for size in input_shape],
        dtype=torch.float32,
        device=voxel_grid.device,
    )
    position = ((normalized + 1) / 2) * last
    position = torch.minimum(torch.clamp(position, min=0), last)
    index = torch.round(position).long()
    del normalized, position
    size_j, size_k = input_shape[1], input_shape[2]
    flat = (index[..., 0] * size_j + index[..., 1]) * size_k + index[..., 2]
    batch_size, num_channels = values.shape[:2]
    if flat.ndim == 3:
        sampled = values.index_select(2, flat.reshape(-1))
        return sampled.reshape(batch_size, num_channels, *flat.shape)
    sampled = torch.stack(
        [
            element.index_select(1, element_flat.reshape(-1))
            for element, element_flat in zip(values, flat, strict=True)
        ],
    )
    return sampled.reshape(batch_size, num_channels, *flat.shape[1:])


def _spline_coefficients(data: Tensor, order: int) -> Tensor:
    """B-spline coefficients of *data*, as `interpol.grid_pull` prefilters.

    The coefficients use the mirror boundary condition of ITK (`dct1`,
    the edge voxel is not repeated), so the result matches SimpleITK and
    TorchIO 1 up to the image borders. They are computed once for all the
    slabs, in place when the float32 conversion made a copy.
    """
    import interpol

    source = data.float()
    return interpol.spline_coeff_nd(
        source,
        interpolation=order,
        bound="dct1",
        dim=3,
        inplace=source is not data,
    )


def _grid_pull_slab(
    coefficients: Tensor,
    voxel_grid: Tensor,
    order: int,
) -> Tensor:
    """Resample B-spline *coefficients* with `interpol.grid_pull` (orders 2+).

    `interpol.grid_pull` works in voxel coordinates natively and
    supports B-spline orders up to 7.

    Args:
        coefficients: `(B, C, I, J, K)` spline coefficients.
        voxel_grid: `(I', J, K, 3)` shared or `(B, I', J, K, 3)`
            per-sample grid in input voxel coordinates.
        order: B-spline order.

    Returns:
        `(B, C, I', J, K)` samples.
    """
    import interpol

    grid = voxel_grid
    if grid.ndim == 4:
        grid = grid.unsqueeze(0).expand(coefficients.shape[0], -1, -1, -1, -1)
    return interpol.grid_pull(
        coefficients,
        grid,
        interpolation=order,
        bound="dct1",
        extrapolate=True,
        prefilter=False,
    )


def _in_bounds(voxel_grid: Tensor, input_shape: TypeThreeInts) -> Tensor:
    """Mask of the samples taken inside the input, shaped `(B or 1, 1, ...)`.

    A sample is outside the input if its source coordinate is outside
    $[-0.5, n - 0.5)$ along any axis of length $n$, that is, more than
    half a voxel beyond the first or last voxel center. This is the
    convention of SimpleITK, used by TorchIO v1.
    """
    upper = torch.as_tensor(
        input_shape,
        dtype=voxel_grid.dtype,
        device=voxel_grid.device,
    )
    in_bounds = ((voxel_grid >= -0.5) & (voxel_grid < upper - 0.5)).all(dim=-1)
    if in_bounds.ndim == 3:
        return rearrange(in_bounds, "i j k -> 1 1 i j k")
    return rearrange(in_bounds, "b i j k -> b 1 i j k")


def _fill_out_of_bounds(
    sampled: Tensor,
    voxel_grid: Tensor,
    input_shape: TypeThreeInts,
    fill_value: float | Tensor,
) -> Tensor:
    """Set the samples taken outside the input to the fill value.

    See `_in_bounds` for the samples considered outside.

    Args:
        sampled: `(B, C, I_out, J_out, K_out)` resampled tensor.
        voxel_grid: `(I_out, J_out, K_out, 3)` shared or
            `(B, I_out, J_out, K_out, 3)` per-sample grid in input voxel
            coordinates.
        input_shape: Spatial shape of the input volume `(I, J, K)`.
        fill_value: Scalar or per-channel fill for out-of-bounds samples.

    Returns:
        The tensor with out-of-bounds samples replaced by the fill value.
    """
    in_bounds = _in_bounds(voxel_grid, input_shape)
    if in_bounds.all():
        return sampled
    fill_tensor = _prepare_fill_value(fill_value, sampled)
    if fill_tensor is None:
        fill_tensor = torch.zeros((), dtype=sampled.dtype, device=sampled.device)
    return torch.where(in_bounds, sampled, fill_tensor)


def _antialias_batch(
    data: Tensor,
    input_affine: AffineMatrix,
    output_affine: AffineMatrix,
) -> Tensor:
    """Apply Gaussian smoothing before downsampling.

    Only axes whose output spacing is larger than the input spacing
    (i.e., axes being downsampled) are smoothed. The standard deviations
    follow Cardoso et al., `Scale factor point spread function matching
    <https://link.springer.com/chapter/10.1007/978-3-319-24571-3_81>`_,
    MICCAI 2015.

    Args:
        data: `(B, C, I, J, K)` image batch.
        input_affine: Affine of the input grid.
        output_affine: Affine of the output grid.

    Returns:
        Smoothed `(B, C, I, J, K)` tensor.
    """
    input_spacing = np.asarray(input_affine.spacing, dtype=np.float64)
    output_spacing = np.asarray(output_affine.spacing, dtype=np.float64)
    factors = output_spacing / input_spacing
    sigmas = _antialias_sigmas(factors, input_spacing)
    if np.all(sigmas == 0):
        return data
    return _gaussian_smooth_batch(data, sigmas)


def _antialias_sigmas(
    factors: np.ndarray,
    spacing: np.ndarray,
) -> np.ndarray:
    """Compute per-axis Gaussian sigma for antialiasing.

    From Cardoso et al., MICCAI 2015, Eq. at top of p. 678:
    `variance = (k^2 - 1) / (2 * sqrt(2 * ln(2)))^2`

    Args:
        factors: Per-axis downsampling factor (output / input spacing).
        spacing: Input voxel spacing in mm.

    Returns:
        Per-axis sigma in voxels. Zero for axes not being downsampled.
    """
    sigmas = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        k = factors[axis]
        if k <= 1.0:
            continue
        # Cardoso et al. formula: sigma in mm
        variance = (k**2 - 1) * (2 * np.sqrt(2 * np.log(2))) ** (-2)
        sigma_mm = spacing[axis] * np.sqrt(variance)
        # Convert to voxels for the separable convolution
        sigmas[axis] = sigma_mm / spacing[axis]
    return sigmas


def _gaussian_smooth_batch(data: Tensor, sigmas: np.ndarray) -> Tensor:
    """Apply separable Gaussian smoothing along spatial axes of a 5D tensor.

    Args:
        data: `(B, C, I, J, K)` tensor.
        sigmas: Per-axis sigma in voxels. Zero means skip that axis.

    Returns:
        Smoothed `(B, C, I, J, K)` tensor.
    """
    result = data.float()
    b, c = result.shape[:2]
    for axis_idx in range(3):
        sigma = float(sigmas[axis_idx])
        if sigma <= 0:
            continue
        # Kernel radius: 3 sigma, at least 1
        radius = max(int(np.ceil(3 * sigma)), 1)
        kernel_size = 2 * radius + 1
        x = (
            torch.arange(
                kernel_size,
                dtype=torch.float32,
                device=data.device,
            )
            - radius
        )
        kernel_1d = torch.exp(-0.5 * (x / sigma) ** 2)
        kernel_1d = kernel_1d / kernel_1d.sum()

        # Build a 5D depthwise kernel for F.conv3d with groups=C.
        # Shape: (C, 1, kI, kJ, kK) with the kernel along the target axis.
        k_shape = [1, 1, 1]
        k_shape[axis_idx] = kernel_size
        kernel_3d = kernel_1d.reshape(1, 1, *k_shape).expand(c, 1, -1, -1, -1)

        # Replicate-pad along the target spatial axis.
        # F.pad order: (K_before, K_after, J_before, J_after, I_before, I_after)
        pad = [0] * 6
        pad_idx = 2 * (2 - axis_idx)
        pad[pad_idx] = radius
        pad[pad_idx + 1] = radius

        padded = functional.pad(result, pad, mode="replicate")
        # Convolve each (B, C, ...) slice with groups=C so channels are independent.
        result = functional.conv3d(
            rearrange(padded, "b c i j k -> (b c) 1 i j k"),
            kernel_3d[:1],
            padding=0,
        )
        result = rearrange(result, "(b c) 1 i j k -> b c i j k", b=b, c=c)
    return result.to(data.dtype)


def _batch_fill_value(
    img_batch: ImagesBatch,
    *,
    default_pad_value: TypePadValue | float,
    default_pad_label: float,
) -> float | Tensor:
    """Compute the fill value of an image batch.

    Returns:
        A float for a numeric fill or a label map, otherwise a `(B, C)`
        tensor with the fill value of each channel of each sample.
    """
    if img_batch.is_label:
        return float(default_pad_label)

    if isinstance(default_pad_value, Number):
        return float(default_pad_value)

    if not isinstance(default_pad_value, str):
        msg = (
            "default_pad_value must be a string or number, got"
            f" {type(default_pad_value)}"
        )
        raise TypeError(msg)

    # Compute the channel-wise fill value of each sample
    values = [
        [_compute_channel_pad_value(channel, default_pad_value) for channel in element]
        for element in img_batch.data
    ]
    return torch.as_tensor(values, dtype=torch.float32)


def _prepare_fill_value(
    fill_value: float | Tensor,
    reference: Tensor,
) -> Tensor | None:
    """Convert a fill value to a broadcast-compatible tensor.

    Returns `None` when the fill is zero (so the caller can skip the
    masking step, since `grid_sample` already pads with zeros).
    """
    if isinstance(fill_value, Tensor):
        fill_tensor = fill_value.to(device=reference.device, dtype=reference.dtype)
    else:
        if float(fill_value) == 0.0:
            return None
        fill_tensor = torch.as_tensor(
            fill_value,
            device=reference.device,
            dtype=reference.dtype,
        )
    if fill_tensor.ndim == 0:
        return fill_tensor
    if fill_tensor.ndim == 1:
        return rearrange(fill_tensor, "c -> 1 c 1 1 1")
    if fill_tensor.ndim == 2:
        return rearrange(fill_tensor, "b c -> b c 1 1 1")
    return fill_tensor


def _compute_channel_pad_value(
    tensor: Tensor,
    default_pad_value: TypePadValue,
) -> float:
    """Compute a scalar fill value for a single 3D channel tensor."""
    if default_pad_value == "minimum":
        return float(tensor.min().item())
    if default_pad_value == "mean":
        return _border_mean(tensor, filter_otsu=False)
    if default_pad_value == "otsu":
        return _border_mean(tensor, filter_otsu=True)
    msg = f'Unknown default_pad_value "{default_pad_value}"'
    raise ValueError(msg)


def _border_mean(
    tensor: Tensor,
    *,
    filter_otsu: bool,
) -> float:
    """Mean intensity of the six boundary faces of a 3D tensor.

    When *filter_otsu* is `True`, only voxels below the Otsu threshold
    are averaged, giving a background-aware fill value.
    """
    borders = torch.cat(
        [
            tensor[0, :, :].ravel(),
            tensor[-1, :, :].ravel(),
            tensor[:, 0, :].ravel(),
            tensor[:, -1, :].ravel(),
            tensor[:, :, 0].ravel(),
            tensor[:, :, -1].ravel(),
        ]
    ).float()
    if not filter_otsu:
        return float(borders.mean().item())
    threshold = _otsu_threshold(borders)
    values = borders[borders < threshold]
    if values.numel() > 0:
        return float(values.mean().item())
    return float(borders.mean().item())


def _otsu_threshold(values: Tensor) -> float:
    """Compute the Otsu threshold for a 1D tensor of values.

    Sweeps over sorted values, maximizing the between-class variance
    to find the threshold that best separates foreground from background.
    """
    sorted_values, _ = values.sort()
    num_values = sorted_values.numel()
    if num_values == 0:
        return 0.0

    total_sum = float(sorted_values.sum().item())
    best_threshold = float(sorted_values[0].item())
    best_variance = 0.0
    background_sum = 0.0
    background_count = 0

    for background_count, item in enumerate(sorted_values[:-1], start=1):
        value = float(item.item())
        foreground_count = num_values - background_count
        background_sum += value

        mean_background = background_sum / background_count
        mean_foreground = (total_sum - background_sum) / foreground_count
        weight_background = background_count / num_values
        weight_foreground = foreground_count / num_values
        # Between-class variance: maximize this to find the best split.
        between_variance = (
            weight_background
            * weight_foreground
            * (mean_background - mean_foreground) ** 2
        )
        if between_variance > best_variance:
            best_variance = between_variance
            best_threshold = value
    return best_threshold


#: Domain of ITK's BSplineTransformInitializer in voxel units: it starts
#: 0.625 voxel before the first voxel center and is N + 0.25 voxels long.
_BSPLINE_DOMAIN_START = -0.625
_BSPLINE_DOMAIN_MARGIN = 0.25
_BSPLINE_CHUNK_POINTS = 2**20


def _cubic_bspline(t: Tensor) -> Tensor:
    """Centered cubic B-spline basis function."""
    t = t.abs()
    inner = 2 / 3 - t**2 + t**3 / 2
    outer = (2 - t).clamp(min=0) ** 3 / 6
    return torch.where(t < 1, inner, outer)


def _bspline_coordinates(
    positions: Tensor,
    size: int,
    num_points: int,
) -> Tensor:
    """Voxel coordinates -> coordinates on the control point grid.

    Control point $k$ is at voxel coordinate
    $-0.625 + (k - 1) h$ with $h = (N + 0.25) / (n - 3)$, the layout of
    ITK's `BSplineTransformInitializer` with a mesh of $n - 3$ intervals.
    """
    spacing = (size + _BSPLINE_DOMAIN_MARGIN) / (num_points - 3)
    return (positions - _BSPLINE_DOMAIN_START) / spacing + 1


def _bspline_matrix(size: int, num_points: int, device: torch.device) -> Tensor:
    """`(size, num_points)` B-spline weights of each voxel of an axis."""
    voxels = torch.arange(size, dtype=torch.float64, device=device)
    coordinates = _bspline_coordinates(voxels, size, num_points)
    points = torch.arange(num_points, dtype=torch.float64, device=device)
    return _cubic_bspline(coordinates[:, None] - points[None])


def _bspline_planes(control_points: Tensor, output_shape: TypeThreeInts) -> Tensor:
    """Contract the B-spline along the last two axes, `(3, n_i, J, K)`.

    The two small contractions are computed once, in float64; the first
    axis is contracted per slab by `_bspline_slab`.
    """
    device = control_points.device
    weights_j = _bspline_matrix(output_shape[1], control_points.shape[1], device)
    weights_k = _bspline_matrix(output_shape[2], control_points.shape[2], device)
    field = control_points.to(torch.float64)
    field = einsum(field, weights_k, "i j k d, z k -> i j z d")
    field = einsum(field, weights_j, "i j z d, y j -> d i y z")
    return field.to(control_points.dtype).contiguous()


def _bspline_slab(planes: Tensor, size: int, start: int, stop: int) -> Tensor:
    """B-spline field of the output planes `start` to `stop - 1`.

    Each output plane is the weighted sum of its 4 neighboring planes of
    *planes*, always added in the same order, so a slab is bitwise equal
    to the same planes of the whole field.

    Returns:
        `(3, stop - start, J, K)` displacements.
    """
    num_points = planes.shape[1]
    positions = torch.arange(start, stop, dtype=torch.float64, device=planes.device)
    coordinate = _bspline_coordinates(positions, size, num_points)
    first = torch.floor(coordinate).long() - 1
    output = torch.zeros(
        (3, stop - start, *planes.shape[2:]),
        dtype=planes.dtype,
        device=planes.device,
    )
    for tap in range(4):
        index = first + tap
        weight = _cubic_bspline(coordinate - index)
        weight = torch.where((index >= 0) & (index < num_points), weight, 0)
        neighbors = planes[:, index.clamp(0, num_points - 1)]
        output.addcmul_(weight.to(planes.dtype)[None, :, None, None], neighbors)
    return output


def _dense_displacement_field(
    control_points: Tensor,
    output_shape: TypeThreeInts,
    *,
    elastic_model: TypeElasticModel,
) -> Tensor:
    """Displacement in mm at every output voxel, `(I, J, K, 3)`."""
    if elastic_model == TRILINEAR_ELASTIC_MODEL:
        return _upsample_displacement_field(control_points, output_shape)
    planes = _bspline_planes(control_points, output_shape)
    field = _bspline_slab(planes, output_shape[0], 0, output_shape[0])
    return rearrange(field, "d i j k -> i j k d")


def _displacement_at(
    control_points: Tensor,
    coords: Tensor,
    output_shape: TypeThreeInts,
    *,
    elastic_model: TypeElasticModel,
) -> Tensor:
    """Displacement in mm at arbitrary output voxel coordinates.

    Args:
        control_points: `(n_i, n_j, n_k, 3)` displacements in mm.
        coords: `(..., 3)` output voxel coordinates.
        output_shape: Spatial shape of the output grid.
        elastic_model: Field model.

    Returns:
        `(..., 3)` displacements in mm. With the B-spline model, points
        outside the B-spline domain are not displaced, as in ITK.
    """
    if elastic_model == TRILINEAR_ELASTIC_MODEL:
        return _sample_displacement_field(control_points, coords, output_shape)
    flat = coords.reshape(-1, 3)
    output = torch.empty_like(flat)
    for start in range(0, flat.shape[0], _BSPLINE_CHUNK_POINTS):
        chunk = flat[start : start + _BSPLINE_CHUNK_POINTS]
        output[start : start + _BSPLINE_CHUNK_POINTS] = _bspline_at(
            control_points,
            chunk,
            output_shape,
        )
    return output.reshape(coords.shape)


def _bspline_at(
    control_points: Tensor,
    points: Tensor,
    output_shape: TypeThreeInts,
) -> Tensor:
    """B-spline displacement at `(P, 3)` output voxel coordinates."""
    num_points = control_points.shape[:3]
    strides = (num_points[1] * num_points[2], num_points[2], 1)
    flat = control_points.reshape(-1, 3)
    taps = torch.arange(4, device=points.device)
    offsets = []
    weights = []
    inside = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
    for axis in range(3):
        position = points[:, axis].to(torch.float64)
        size = output_shape[axis]
        inside &= (position >= _BSPLINE_DOMAIN_START) & (
            position <= size + _BSPLINE_DOMAIN_START + _BSPLINE_DOMAIN_MARGIN
        )
        coordinate = _bspline_coordinates(position, size, num_points[axis])
        index = torch.floor(coordinate).long()[:, None] - 1 + taps[None]
        weight = _cubic_bspline(coordinate[:, None] - index)
        valid = (index >= 0) & (index < num_points[axis])
        weight = torch.where(valid & inside[:, None], weight, 0)
        offsets.append(index.clamp(0, num_points[axis] - 1) * strides[axis])
        weights.append(weight.to(control_points.dtype))
    displacement = torch.zeros_like(points, dtype=control_points.dtype)
    for a in range(4):
        for b in range(4):
            offset_ab = offsets[0][:, a] + offsets[1][:, b]
            weight_ab = weights[0][:, a] * weights[1][:, b]
            for c in range(4):
                values = flat.index_select(0, offset_ab + offsets[2][:, c])
                weight = weight_ab * weights[2][:, c]
                displacement.addcmul_(weight[:, None], values)
    return displacement


def _upsample_displacement_field(
    control_points: Tensor,
    output_shape: TypeThreeInts,
    *,
    start: int = 0,
    stop: int | None = None,
) -> Tensor:
    """Trilinearly upsample a coarse `(n_i, n_j, n_k, 3)` field.

    The result has shape `(*output_shape, 3)`; this is the
    `"trilinear"` elastic model, see `_bspline_planes` for the B-spline
    one. With *start*
    and *stop*, only the planes `start` to `stop - 1` along the first
    axis are computed. See `_displacement_slab`.
    """
    stop = output_shape[0] if stop is None else stop
    planes = _displacement_planes(control_points, output_shape)
    dense = _displacement_slab(planes, output_shape[0], start, stop)
    # (3, I, J, K) -> (I, J, K, 3)
    return rearrange(dense, "d i j k -> i j k d")


def _displacement_slab(
    planes: Tensor,
    size: int,
    start: int,
    stop: int,
) -> Tensor:
    """Planes `start` to `stop - 1` of the trilinearly upsampled field.

    The field is `F.interpolate(mode="trilinear", align_corners=True)`
    over the output grid, written with the indices, weights and fused
    multiply-adds of the PyTorch kernels (CPU and CUDA), so that any
    slab of planes has the values of the whole field. The kernels
    interpolate along the last two axes first, so each output plane is a
    combination of two of the *planes* given by `_displacement_planes`.

    Args:
        planes: `(3, n_i, J, K)` output of `_displacement_planes`.
        size: Size of the first output axis.
        start: First output plane.
        stop: Output plane after the last one.

    Returns:
        `(3, stop - start, J, K)` displacements.
    """
    first, second, weight_0, weight_1 = _linear_upsampling_weights(
        planes.shape[1],
        size,
        start,
        stop,
        planes.device,
    )
    return _lerp(
        planes[:, first],
        planes[:, second],
        weight_0[:, None, None],
        weight_1[:, None, None],
    )


def _displacement_planes(
    control_points: Tensor,
    output_shape: TypeThreeInts,
) -> Tensor:
    """Upsample each plane of control points to the last two output axes.

    Args:
        control_points: `(n_i, n_j, n_k, 3)` displacements.
        output_shape: Spatial shape of the output grid.

    Returns:
        `(3, n_i, J, K)` bilinear interpolation of each plane, as in
        `F.interpolate(mode="trilinear", align_corners=True)`.
    """
    # (I, J, K, 3) -> (3, I, J, K)
    field = rearrange(control_points, "i j k d -> d i j k").float()
    device = field.device
    j0, j1, wj0, wj1 = _linear_upsampling_weights(
        field.shape[2], output_shape[1], 0, output_shape[1], device
    )
    k0, k1, wk0, wk1 = _linear_upsampling_weights(
        field.shape[3], output_shape[2], 0, output_shape[2], device
    )

    def along_k(rows: Tensor) -> Tensor:
        return _lerp(rows[..., k0], rows[..., k1], wk0, wk1)

    first = along_k(field[:, :, j0])
    second = along_k(field[:, :, j1])
    return _lerp(first, second, wj0[:, None], wj1[:, None])


def _lerp(a: Tensor, b: Tensor, weight_a: Tensor, weight_b: Tensor) -> Tensor:
    """Return `weight_a * a + weight_b * b`, rounded as in PyTorch kernels.

    The upsampling kernels compute `fma(weight_a, a, weight_b * b)`.
    """
    return torch.addcmul(weight_b * b, weight_a, a)


def _linear_upsampling_weights(
    size_in: int,
    size_out: int,
    start: int,
    stop: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Neighbors and weights of linear upsampling with aligned corners.

    As in PyTorch, output index $o$ reads the input at $r = s \, o$ with
    the float32 scale $s = (n_{in} - 1) / (n_{out} - 1)$, between the
    neighbors $\lfloor r \rfloor$ and the next one (if any) with weights
    $1 - \lambda$ and $\lambda = r - \lfloor r \rfloor$.

    Returns:
        The first and second neighbors and their weights, for the output
        indices `start` to `stop - 1`.
    """
    if size_out > 1:
        scale = torch.tensor(size_in - 1, dtype=torch.float32) / (size_out - 1)
    else:
        scale = torch.tensor(0, dtype=torch.float32)
    indices = torch.arange(start, stop, dtype=torch.float32, device=device)
    real = scale.to(device) * indices
    first = torch.clamp(real.floor().long(), max=size_in - 1)
    second = first + (first < size_in - 1).long()
    weight_1 = torch.clamp(real - first.float(), 0, 1)
    weight_0 = 1 - weight_1
    return first, second, weight_0, weight_1


def _check_folding(
    control_points: np.ndarray,
    max_displacement: tuple[float, float, float],
    shape: TypeThreeInts,
    spacing: np.ndarray,
    *,
    elastic_model: TypeElasticModel = TRILINEAR_ELASTIC_MODEL,
) -> None:
    """Warn if the displacement magnitude may cause grid folding.

    Folding occurs when a control point moves past its neighbor,
    inverting the local Jacobian.  The heuristic checks whether the
    maximum displacement exceeds half the spacing of the control
    points. The field is the trilinear interpolation of control points
    placed from the first to the last voxel center, so along an axis
    with $n$ points and $N$ voxels of size $s$ they are
    $(N - 1) s / (n - 1)$ apart. With the B-spline model, the grid has
    $n - 3$ intervals over the image, $N s / (n - 3)$ as in TorchIO 1.
    """
    num_control_points = np.array(control_points.shape[:-1], dtype=np.float64)
    if elastic_model == BSPLINE_ELASTIC_MODEL:
        extent = np.array(shape, dtype=np.float64) * spacing
        grid_spacing = extent / (num_control_points - 3)
    else:
        extent = (np.array(shape, dtype=np.float64) - 1) * spacing
        grid_spacing = extent / (num_control_points - 1)
    conflicts = np.array(max_displacement, dtype=np.float64) > grid_spacing / 2
    if np.any(conflicts):
        (where,) = np.where(conflicts)
        warnings.warn(
            "The maximum displacement is larger than half the coarse-grid"
            f" spacing for dimensions {where.tolist()}, so folding may occur",
            RuntimeWarning,
            stacklevel=3,
        )


def _resolve_control_points(
    control_points: Tensor | None,
    num_control_points: TypeThreeInts,
    max_displacement: _ParameterRange,
    locked_borders: int,
) -> tuple[Tensor | None, tuple[float, float, float] | None]:
    """Return a concrete control-point field and its max displacement.

    If *control_points* is already provided, clone it.  Otherwise sample
    a random field from the displacement range.  Returns `(None, None)`
    when the sampled displacement is zero everywhere.
    """
    if control_points is not None:
        return control_points.clone(), _max_abs_displacement(control_points)

    sampled = max_displacement.sample()
    if all(value == 0.0 for value in sampled):
        return None, None
    field = _sample_control_points(num_control_points, sampled, locked_borders)
    return field, sampled


def _sample_control_points(
    grid_shape: TypeThreeInts,
    max_displacement: tuple[float, float, float],
    locked_borders: int,
) -> Tensor:
    """Sample a random control-point displacement field.

    Each component is drawn uniformly from `[-max, +max]` along each
    axis, then the outermost *locked_borders* layers are zeroed to
    prevent boundary artifacts.
    """
    field = torch.rand(*grid_shape, 3, dtype=torch.float32)
    field -= 0.5
    field *= 2
    for axis in range(3):
        field[..., axis] *= max_displacement[axis]

    # Zero out outermost control-point layers to avoid boundary artifacts.
    for border in range(locked_borders):
        field[border, :] = 0
        field[-1 - border, :] = 0
        field[:, border] = 0
        field[:, -1 - border] = 0
        field[:, :, border] = 0
        field[:, :, -1 - border] = 0
    return field


def _build_forward_affine(
    *,
    scales: tuple[float, float, float],
    degrees: tuple[float, float, float],
    translation: tuple[float, float, float],
    center: TypeCenter,
    shape: TypeThreeInts,
    affine: AffineMatrix,
) -> np.ndarray:
    """Build a 4x4 world-space affine from scale, rotation, translation.

    When *center* is `"image"`, the rotation and scaling pivot around
    the image center.  For 2D slices (last axis size 1), out-of-plane
    components are suppressed.
    """
    scaling = np.asarray(scales, dtype=np.float64)
    rotation = np.asarray(degrees, dtype=np.float64)
    shift = np.asarray(translation, dtype=np.float64)

    # Suppress out-of-plane components for 2D (single-slice) images.
    if shape[-1] == 1:
        scaling[2] = 1.0
        rotation[0] = 0.0
        rotation[1] = 0.0
        shift[2] = 0.0

    center_world = _image_center_world(shape, affine) if center == "image" else None
    return _physical_affine_matrix(
        scales=scaling,
        degrees=rotation,
        translation=shift,
        center_world=center_world,
    )


def _physical_affine_matrix(
    *,
    scales: np.ndarray,
    degrees: np.ndarray,
    translation: np.ndarray,
    center_world: np.ndarray | None,
) -> np.ndarray:
    """Compose rotation, scaling, and translation into a 4x4 matrix.

    If *center_world* is given the transform pivots around that point:
    `T = R @ S` with `t = center - R @ S @ center + translation`.
    """
    rotation = _euler_to_rotation_matrix(degrees)
    scale = np.diag(scales)
    transform = np.eye(4, dtype=np.float64)
    rotation_scale = rotation @ scale
    transform[:3, :3] = rotation_scale
    # Pivot: translate so center is at origin, apply R@S, translate back.
    if center_world is not None:
        transform[:3, 3] = center_world - rotation_scale @ center_world
    transform[:3, 3] += translation
    return transform


def _euler_to_rotation_matrix(degrees: np.ndarray) -> np.ndarray:
    """Convert XYZ Euler angles in degrees to a 3x3 rotation matrix.

    Uses the ZYX extrinsic (= XYZ intrinsic) convention:
    `R = Rz @ Ry @ Rx`.
    """
    radians = np.radians(degrees)
    rx, ry, rz = radians

    cos_x, sin_x = np.cos(rx), np.sin(rx)
    cos_y, sin_y = np.cos(ry), np.sin(ry)
    cos_z, sin_z = np.cos(rz), np.sin(rz)

    rotation_x = np.array(
        [
            [1, 0, 0],
            [0, cos_x, -sin_x],
            [0, sin_x, cos_x],
        ],
        dtype=np.float64,
    )
    rotation_y = np.array(
        [
            [cos_y, 0, sin_y],
            [0, 1, 0],
            [-sin_y, 0, cos_y],
        ],
        dtype=np.float64,
    )
    rotation_z = np.array(
        [
            [cos_z, -sin_z, 0],
            [sin_z, cos_z, 0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    return rotation_z @ rotation_y @ rotation_x


def _image_center_world(
    shape: TypeThreeInts,
    affine: AffineMatrix,
) -> np.ndarray:
    """Return the world-space coordinates of the image center."""
    center_index = (np.asarray(shape, dtype=np.float64) - 1) / 2
    matrix = affine.numpy()
    return matrix[:3, 3] + matrix[:3, :3] @ center_index


def _check_shared_space(
    images: dict[str, ImagesBatch],
    reference_shape: TypeThreeInts,
    reference_affine: AffineMatrix,
) -> None:
    """Raise if any image has a different shape or affine than the first."""
    reference_matrix = reference_affine.data
    for name, img_batch in images.items():
        current_shape = _get_spatial_shape(img_batch)
        if current_shape != reference_shape:
            msg = (
                f'Image "{name}" has shape {current_shape}, expected {reference_shape}'
            )
            raise RuntimeError(msg)
        for affine in img_batch.affines:
            if not torch.allclose(
                affine.data,
                reference_matrix,
                rtol=1e-6,
                atol=1e-6,
            ):
                msg = (
                    "Spatial transforms with affine or elastic components require"
                    " selected images to share the same affine"
                )
                raise RuntimeError(msg)


def _get_spatial_shape(img_batch: ImagesBatch) -> TypeThreeInts:
    """Extract the `(I, J, K)` spatial shape from a batched image."""
    return (
        int(img_batch.data.shape[-3]),
        int(img_batch.data.shape[-2]),
        int(img_batch.data.shape[-1]),
    )


def _interpolation_for_batch(
    img_batch: ImagesBatch,
    *,
    image_interpolation: TypeImageInterpolation,
    label_interpolation: TypeLabelInterpolation,
) -> str:
    """Choose the interpolation mode based on the image class."""
    if img_batch.is_label:
        return label_interpolation
    return image_interpolation


def _serialize_space(space: TypeTargetSpace | None) -> dict[str, Any] | None:
    """Convert a `(shape, AffineMatrix)` pair to a JSON-safe dict."""
    if space is None:
        return None
    shape, affine = space
    return {
        "shape": list(shape),
        "affine": affine.numpy().tolist(),
    }


def _deserialize_space(data: dict[str, Any] | None) -> TypeTargetSpace | None:
    """Reconstruct a `(shape, AffineMatrix)` pair from a dict."""
    if data is None:
        return None
    shape = (
        int(data["shape"][0]),
        int(data["shape"][1]),
        int(data["shape"][2]),
    )
    return shape, AffineMatrix(np.asarray(data["affine"], dtype=np.float64))


def _serialize_matrix(matrix: np.ndarray | None) -> list[list[float]] | None:
    """Convert a numpy matrix to a nested list for JSON serialization."""
    if matrix is None:
        return None
    return matrix.tolist()


def _deserialize_matrix(data: list[list[float]] | None) -> np.ndarray | None:
    """Reconstruct a numpy matrix from a nested list."""
    if data is None:
        return None
    return np.asarray(data, dtype=np.float64)


def _serialize_control_points(control_points: Tensor | None) -> list | None:
    """Convert a control-point tensor to a nested list."""
    if control_points is None:
        return None
    return control_points.cpu().tolist()


def _deserialize_control_points(data: list | None) -> Tensor | None:
    """Reconstruct a control-point tensor from a nested list."""
    if data is None:
        return None
    return torch.as_tensor(data, dtype=torch.float32)


def _deserialize_max_displacement(
    values: list[float] | None,
) -> tuple[float, float, float] | None:
    """Reconstruct a max-displacement 3-tuple from a list."""
    if values is None:
        return None
    return (float(values[0]), float(values[1]), float(values[2]))


def _max_abs_displacement(control_points: Tensor) -> tuple[float, float, float]:
    """Return the per-axis maximum absolute displacement."""
    absolute = control_points.abs()
    return (
        float(absolute[..., 0].max().item()),
        float(absolute[..., 1].max().item()),
        float(absolute[..., 2].max().item()),
    )


def _sample_scales(
    scales: _ParameterRange,
    isotropic: bool,
) -> tuple[float, float, float]:
    """Sample a 3-tuple of scale factors, optionally isotropic."""
    if isotropic:
        value = scales.sample_1d()
        return (value, value, value)
    return scales.sample()


def _has_affine_component(
    scales: tuple[float, float, float],
    degrees: tuple[float, float, float],
    translation: tuple[float, float, float],
) -> bool:
    """Return `True` if any sampled affine parameter is non-identity."""
    return not (
        np.allclose(scales, (1.0, 1.0, 1.0))
        and np.allclose(degrees, (0.0, 0.0, 0.0))
        and np.allclose(translation, (0.0, 0.0, 0.0))
    )


def _parse_target_space_tuple(
    shape: Sequence[int],
    affine: AffineMatrix | Tensor | npt.ArrayLike,
) -> TypeTargetSpace:
    """Validate and convert a `(shape, affine)` target pair."""
    if len(shape) != 3:
        msg = f"Target shape must have length 3, got {len(shape)}"
        raise ValueError(msg)
    target_shape = (int(shape[0]), int(shape[1]), int(shape[2]))
    return target_shape, AffineMatrix(affine)


def _is_spacing_sequence(target: Sequence[Any]) -> bool:
    """Return `True` if *target* looks like a 3-element numeric spacing."""
    return len(target) == 3 and all(isinstance(value, Number) for value in target)


def _is_spacing_tuple(
    target: object,
) -> TypeGuard[tuple[int | float, int | float, int | float]]:
    """Type-guard: *target* is a 3-number tuple."""
    return isinstance(target, tuple) and _is_spacing_sequence(target)


def _is_spacing_list(target: object) -> TypeGuard[list[int | float]]:
    """Type-guard: *target* is a 3-number list."""
    return isinstance(target, list) and _is_spacing_sequence(target)


def _is_target_space_tuple(
    target: object,
) -> TypeGuard[tuple[Sequence[int], AffineMatrix | Tensor | npt.ArrayLike]]:
    """Type-guard: *target* is a 2-element `(shape, affine)` tuple.

    The first element of a target-space tuple is a shape sequence, never a
    plain number, so a 2-tuple of numbers like `(2, 4)` is treated as a
    spacing range rather than a `(shape, affine)` pair.
    """
    return (
        isinstance(target, tuple)
        and len(target) == 2
        and not isinstance(target[0], Number)
    )


def _parse_spacing(
    value: TypeSpacing | Sequence[float] | np.ndarray | float | int,
) -> TypeSpacing:
    """Normalize a spacing specification to a strictly-positive 3-tuple."""
    if isinstance(value, (int, float)):
        spacing = (float(value), float(value), float(value))
    elif isinstance(value, np.ndarray):
        if value.size != 3:
            msg = f"Spacing array must have 3 values, got {value.size}"
            raise ValueError(msg)
        flat = [float(v) for v in value.flat]
        spacing = (flat[0], flat[1], flat[2])
    else:
        if len(value) != 3:
            msg = f"Spacing must have 3 values, got {len(value)}"
            raise ValueError(msg)
        spacing = (float(value[0]), float(value[1]), float(value[2]))
    if any(v <= 0 for v in spacing):
        msg = f"Spacing must be strictly positive, got {spacing}"
        raise ValueError(msg)
    return spacing


def _parse_interpolation(
    interpolation: TypeInterpolation | int,
) -> TypeInterpolation:
    """Validate an interpolation mode (string or integer order).

    Integer orders (0-7) are converted to their string equivalents.
    """
    if isinstance(interpolation, int):
        order_to_name = {v: k for k, v in _INTERPOLATION_TO_ORDER.items()}
        if interpolation not in order_to_name:
            msg = f"Interpolation order {interpolation} is not supported. Must be 0-7."
            raise ValueError(msg)
        return cast(TypeInterpolation, order_to_name[interpolation])
    if not isinstance(interpolation, str):
        msg = f"Interpolation must be a string or int, got {type(interpolation)}"
        raise TypeError(msg)
    lowered = interpolation.lower()
    if lowered not in _SUPPORTED_INTERPOLATIONS:
        msg = (
            f'Interpolation "{lowered}" is not supported. Supported values are'
            f" {_SUPPORTED_INTERPOLATIONS}"
        )
        raise ValueError(msg)
    return lowered


def _parse_one_hot_label_interpolation(
    interpolation: TypeImageInterpolation | int,
) -> TypeImageInterpolation:
    """Validate the per-channel interpolation used by the `"label"` mode.

    Accepts the same modes as image interpolation (`"nearest"`, `"linear"`,
    or B-spline orders `"quadratic"`-`"seventh"` / integer orders 0-7) but
    rejects `"label"`, which would recurse.

    Args:
        interpolation: Interpolation mode (string or integer order).

    Returns:
        The validated interpolation mode as a lowercase string.

    Raises:
        ValueError: If `"label"` is passed.
    """
    parsed = _parse_interpolation(interpolation)
    if parsed == LABEL_INTERPOLATION:
        msg = (
            f'one_hot_label_interpolation cannot be "{LABEL_INTERPOLATION}"; choose'
            ' an interpolation for the one-hot channels (e.g. "linear")'
        )
        raise ValueError(msg)
    return parsed


def _parse_default_pad_value(value: TypePadValue | float) -> TypePadValue | float:
    """Validate a pad-value specification (string keyword or number)."""
    if isinstance(value, Number):
        return float(value)
    if value in _SUPPORTED_PAD_VALUES:
        return value
    msg = 'default_pad_value must be "minimum", "mean", "otsu", or a numeric value'
    raise ValueError(msg)


def _parse_center(center: TypeCenter) -> TypeCenter:
    """Validate the *center* argument."""
    if center not in ("image", "origin"):
        msg = f'center must be "image" or "origin", got "{center}"'
        raise ValueError(msg)
    return center


def _to_positive_range(
    value: TypeParameterValue,
) -> _ParameterRange:
    """Convert to a `_ParameterRange`, rejecting non-positive scales."""
    result = _to_parameter_range(value)
    if result._distribution is None:
        for low, high in result._ranges:
            if low <= 0 or high <= 0:
                msg = f"Scale factors must be strictly positive, got {value}"
                raise ValueError(msg)
    return result


def _validate_isotropic(
    value: TypeParameterValue,
    isotropic: bool,
) -> None:
    """Raise if *isotropic* is `True` but per-axis values were given."""
    if not isotropic or isinstance(value, Distribution):
        return
    if isinstance(value, tuple) and len(value) in (3, 6):
        msg = "If isotropic=True, scales must be a single value or a 2-value range"
        raise ValueError(msg)


def _parse_num_control_points(
    value: int | TypeThreeInts,
) -> TypeThreeInts:
    """Normalize to a 3-tuple and validate each axis has >= 4 points."""
    parsed = (value, value, value) if isinstance(value, int) else value
    for axis, number in enumerate(parsed):
        if not isinstance(number, int) or number < 4:
            msg = (
                "Each num_control_points value must be an integer greater than 3;"
                f" axis {axis} got {number}"
            )
            raise ValueError(msg)
    return parsed


def _parse_elastic_model(value: str) -> TypeElasticModel:
    """Validate the elastic field model."""
    if value not in (BSPLINE_ELASTIC_MODEL, TRILINEAR_ELASTIC_MODEL):
        msg = f'elastic_model must be "bspline" or "trilinear", got {value!r}'
        raise ValueError(msg)
    return value


def _parse_locked_borders(value: int) -> int:
    """Validate that *value* is 0, 1, or 2."""
    if value not in (0, 1, 2):
        msg = f"locked_borders must be 0, 1, or 2, got {value}"
        raise ValueError(msg)
    return value


def _parse_control_points(control_points: TypeControlPoints) -> Tensor:
    """Validate and convert a control-point field to a contiguous float32 tensor."""
    tensor = (
        control_points.clone().detach().to(torch.float32)
        if isinstance(control_points, Tensor)
        else torch.as_tensor(np.asarray(control_points), dtype=torch.float32)
    )
    if tensor.ndim != 4 or tensor.shape[-1] != 3:
        msg = (
            "control_points must have shape (n_i, n_j, n_k, 3), got"
            f" {tuple(tensor.shape)}"
        )
        raise ValueError(msg)
    for axis, size in enumerate(tensor.shape[:-1]):
        if size < 4:
            msg = (
                "Each control-point axis must have at least 4 elements;"
                f" axis {axis} got {size}"
            )
            raise ValueError(msg)
    return tensor.contiguous()


def _normalize_parameter_value(
    value: TypeParameterValue,
) -> float | tuple | Distribution | Choice:
    """Cast ints to floats so `_ParameterRange` always receives floats."""
    if isinstance(value, (Distribution, Choice)):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    # Tuple: may contain mixed specs (Choice, Distribution, sub-tuples)
    # so pass through if any element is non-numeric.
    if isinstance(value, tuple):
        if all(isinstance(v, (int, float)) for v in value):
            return tuple(float(v) for v in value)
        return value
    return value


def _to_parameter_range(value: TypeParameterValue) -> _ParameterRange:
    """Convert a `TypeParameterValue` to a `_ParameterRange`."""
    return _ParameterRange(_normalize_parameter_value(value))


def _to_nonnegative_parameter_range(value: TypeParameterValue) -> _ParameterRange:
    """Like `_to_parameter_range`, but rejects negative values."""
    result = _to_parameter_range(value)
    if result._distribution is None:
        for low, high in result._ranges:
            if low < 0 or high < 0:
                msg = f"Value must be non-negative, got {value}"
                raise ValueError(msg)
    return result

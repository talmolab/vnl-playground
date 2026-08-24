"""Task-level utilities: MuJoCo spec editing (scaling, recoloring) and the
per-episode sampling helpers environments share for randomizing locations.

Randomizable config values use one convention: an *interval*, the mapping
``{"low": ..., "high": ...}``, validated once at construction with
:func:`resolve_interval` and sampled per episode with :func:`sample_interval`.
``low == high`` is the deterministic case and consumes no randomness. A plain scalar in
a config is therefore always a fixed value -- the two are never interchangeable, so a
parameter's shape alone says whether it can vary.

(An older leaf-level *bounds* convention, where a length-2 iterable meant
``[low, high]``, was removed: it made ``(2.0, 2.0)`` ambiguous between a coordinate and
a pair of bounds, which cost every consumer a per-argument rule to disambiguate.)

The fixed-vs-sampled branch is decided on *static* config, so a deterministic value
compiles to a constant under ``jit``/``vmap``.
"""

import warnings
from typing import Any, Optional, Sequence, Tuple

import jax
import jax.numpy as jp
import numpy as np


# --------------------------------------------------------------------- sampling


def is_scalar(x: Any) -> bool:
    """True if ``x`` is a plain Python number (not an iterable/array)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def resolve_interval(
    spec: Any, name: str, extent: Optional[float] = None
) -> Tuple[float, float]:
    """Validate a ``{"low", "high"}`` interval and return it as ``(low, high)`` floats.

    Resolve config intervals once, at construction, so the deterministic-vs-sampled
    branch in :func:`sample_interval` is decided at trace time and the per-episode
    path never touches the ``ConfigDict``.

    Args:
        spec: Mapping with ``low`` / ``high`` scalar keys. ``low == high`` means a
            deterministic value.
        name: Config key name, used in error and warning messages.
        extent: Optional half-extent of the region the interval is meant to stay
            inside. Exceeding it only *warns* -- placing a walker on or just past a
            region edge is usually legal, just rarely what was meant.

    Returns:
        ``(low, high)`` as plain floats.

    Raises:
        ValueError: If ``spec`` is not a low/high mapping, or ``low > high``.
    """
    try:
        low, high = float(spec["low"]), float(spec["high"])
    except (TypeError, KeyError, IndexError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a mapping with 'low' and 'high' scalar keys; "
            f"got {spec!r}."
        ) from exc
    if low > high:
        raise ValueError(f"{name} has low ({low}) > high ({high}).")
    if extent is not None and max(abs(low), abs(high)) > extent:
        warnings.warn(
            f"{name}=[{low}, {high}] can place the walker outside the region "
            f"(half-extent {extent})."
        )
    return low, high


def sample_interval(interval: Tuple[float, float], key: jax.Array) -> jp.ndarray:
    """Draw one coordinate: ``U(low, high)``, or the constant if the two match.

    The equality test is on static config, so a deterministic coordinate compiles
    to a constant and consumes no randomness.

    Args:
        interval: ``(low, high)`` floats, e.g. from :func:`resolve_interval`.
        key: Random key, used only when ``low != high``.

    Returns:
        A scalar array.
    """
    low, high = interval
    if low == high:
        return jp.asarray(low, dtype=jp.float32)
    return jax.random.uniform(key, (), minval=low, maxval=high)


def sample_intervals(
    intervals: Sequence[Tuple[float, float]], key: jax.Array
) -> jp.ndarray:
    """Sample several :func:`sample_interval` coordinates into one stacked vector.

    Each interval gets its own key split off ``key``, so the coordinates are
    independent and a deterministic axis does not shift the stream for the others.

    Args:
        intervals: Sequence of ``(low, high)`` pairs, one per axis.
        key: Random key.

    Returns:
        Float array of shape ``(len(intervals),)``.
    """
    keys = jax.random.split(key, len(intervals))
    return jp.stack(
        [sample_interval(iv, k) for iv, k in zip(intervals, keys)]
    ).astype(jp.float32)


# ------------------------------------------------------------------ spec editing


def _scale_vec(vec: list[float] | np.ndarray, s: float) -> None:
    """Scale a vector in-place by a scalar.

    Args:
        vec (list[float] | np.ndarray): The vector to scale.
        s (float): The scalar multiplier.

    Returns:
        None
    """
    for i in range(len(vec)):
        vec[i] *= s


def _scale_body_tree(body, s: float) -> None:
    """Recursively scale position, size, and fromto attributes on a body and its descendants.

    Args:
        body (Any): The body object to scale.
        s (float): The scalar multiplier.

    Returns:
        None
    """
    if hasattr(body, "pos"):
        _scale_vec(body.pos, s)

    for geom in body.geoms:
        if hasattr(geom, "pos"):
            _scale_vec(geom.pos, s)
        if hasattr(geom, "size"):
            _scale_vec(geom.size, s)
        if hasattr(geom, "fromto"):
            _scale_vec(geom.fromto, s)

    for site in body.sites:
        if hasattr(site, "pos"):
            _scale_vec(site.pos, s)
        if hasattr(site, "size"):
            _scale_vec(site.size, s)

    for joint in body.joints:
        if hasattr(joint, "pos"):
            _scale_vec(joint.pos, s)

    for child in body.bodies:
        _scale_body_tree(child, s)


def _recolour_geom(geom, rgba: list[float]) -> None:
    """Modify the color and collision group of a geometry, preserving original channels when rgba entry is -1."""
    # Capture original color channels
    original_rgba = list(geom.rgba)
    new_rgba = []
    # Build new RGBA, keeping original channel if new value is -1
    for orig_val, new_val in zip(original_rgba, rgba):
        if new_val == -1:
            new_rgba.append(orig_val)
        else:
            new_rgba.append(new_val)
    # If fewer new values provided, preserve any remaining original channels
    if len(original_rgba) > len(rgba):
        new_rgba.extend(original_rgba[len(rgba) :])
    geom.rgba = new_rgba
    geom.group = 2  # separate collision group


def _recolour_tree(body, rgba: list[float]) -> None:
    """Recursively recolor all geometries in a body and its descendants."""
    for geom in body.geoms:
        _recolour_geom(geom, rgba)
    for child in body.bodies:
        _recolour_tree(child, rgba)


def scale_spec(spec, scale, root_body: str = "walker"):
    scaled_spec = spec.copy()

    # Traverse the kinematic tree, scaling all geoms
    def scale_bodies(parent, scale=1.0):
        body = parent.first_body()
        while body:
            if body.pos is not None:
                body.pos = body.pos * scale
            for geom in body.geoms:
                geom.fromto = geom.fromto * scale
                geom.size = geom.size * scale
                if geom.pos is not None:
                    geom.pos = geom.pos * scale
            scale_bodies(body, scale)
            body = parent.next_body(body)

    # if scale_actuators:
    # # scale gear
    for mesh in scaled_spec.meshes:
        mesh.scale = mesh.scale * scale

    for actuator in scaled_spec.actuators:
        # scale the actuator gear by (scale ** 2),
        # this is because muscle force-generating capacity
        # scales with the cross-sectional area of the muscle
        actuator.gear = actuator.gear * scale * scale

    # scale the z-position for all keypoints
    for keypoint in scaled_spec.keys:
        qpos = keypoint.qpos
        qpos[2] = qpos[2] * scale
        keypoint.qpos = qpos

    scale_bodies(scaled_spec.worldbody.first_body(), scale)
    return scaled_spec

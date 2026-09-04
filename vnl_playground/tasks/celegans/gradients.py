"""Thermal-gradient (scalar temperature field) factory for the thermotaxis task.

``info`` must be a pytree of arrays, so a field cannot live there as a Python object.
Instead :meth:`Gradient.make_gradient` packs a shape's parameters into a fixed-length
array at ``reset``, stored alongside an integer ``shape_id``, and
:meth:`Gradient.evaluate` ``lax.switch`` es on that id every step.

A field describes the *plate* -- its temperature range over its extent, plus a source
for radial shapes -- and knows nothing about the setpoint, which belongs to the worm.
The goal is therefore *derived*: the level set ``T = setpoint``, an isotherm line on a
linear plate and a ring on a gaussian one (see :meth:`Gradient.setpoint_xy`).

Nothing here samples. Every parameter arrives as a concrete scalar the environment
already drew, keeping this a pure parameters-to-field mapping; the one exception is
:meth:`Gradient.sample_shape_id`, a discrete choice over this registry, which takes its
key explicitly.
"""

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jp

# Width of the (padded) parameter vector stored in ``info``. Must be >= the number
# of parameters any single gradient type packs.
_PARAM_WIDTH = 6


def _pack(vals: Sequence[Any]) -> jp.ndarray:
    """Pack a list of scalars into a fixed-length ``(_PARAM_WIDTH,)`` param vector."""
    stacked = jp.stack([jp.asarray(v, dtype=jp.float32) for v in vals])
    out = jp.zeros(_PARAM_WIDTH, dtype=jp.float32)
    return out.at[: stacked.shape[0]].set(stacked)


class Gradient:
    """Factory + evaluator for thermal gradient fields.

    ``TYPES`` is the ordered registry of implemented field shapes; a field's index
    into this tuple is its ``shape_id``. Add a new shape by implementing a
    ``_build_<name>`` / ``_eval_<name>`` / ``_setpoint_xy_<name>`` triple and
    appending ``<name>`` to ``TYPES`` (and to the branch lists in :meth:`_build`,
    :meth:`evaluate` and :meth:`setpoint_xy`).
    """

    TYPES: tuple[str, ...] = ("linear", "gaussian")

    # ------------------------------------------------------------------ factory
    @classmethod
    def make_gradient(
        cls,
        shape_id: jp.ndarray,
        *,
        min_temp: jp.ndarray,
        max_temp: jp.ndarray,
        arena_lx: jp.ndarray,
        arena_ly: jp.ndarray,
        grad_rot: jp.ndarray,
        source_x: jp.ndarray,
        source_y: jp.ndarray,
        source_sigma: jp.ndarray,
    ) -> jp.ndarray:
        """Pack one episode's field parameters for the shape ``shape_id``.

        Argument names are exactly the environment's config keys, so the env passes its
        draws through by keyword.

        Args:
            shape_id: int32 index into :attr:`TYPES`, e.g. from :meth:`sample_shape_id`.
            min_temp, max_temp: The plate's temperature range, in degrees. Both shapes
                are pinned to it, so this is the only control on gradient steepness.
            arena_lx, arena_ly: Plate half-extents, in cm.
            grad_rot: Gradient direction in radians off +x; ``linear`` only.
            source_x, source_y: Heat-source location for radial shapes; ``linear`` has
                no source and ignores it.
            source_sigma: Width of the radial falloff, in cm (gaussian only).

        Returns:
            The ``(_PARAM_WIDTH,)`` float parameter vector for this field.
        """
        return cls._build(
            shape_id,
            dict(
                min_temp=min_temp,
                max_temp=max_temp,
                arena_lx=arena_lx,
                arena_ly=arena_ly,
                grad_rot=grad_rot,
                source_x=source_x,
                source_y=source_y,
                source_sigma=source_sigma,
            ),
        )

    @classmethod
    def sample_shape_id(cls, candidates: list[str], key: jax.Array) -> jp.ndarray:
        """Pick one of ``candidates`` (from :meth:`candidate_types`) as an int32 id.

        A single candidate resolves to a constant and consumes no randomness.
        """
        cand_ids = [cls.TYPES.index(t) for t in candidates]
        if len(cand_ids) == 1:
            return jp.asarray(cand_ids[0], dtype=jp.int32)
        local_idx = jax.random.randint(key, (), 0, len(cand_ids))
        return jp.asarray(cand_ids, dtype=jp.int32)[local_idx]

    @classmethod
    def candidate_types(cls, gradient_type: Any) -> list[str]:
        """Resolve ``gradient_type`` to the list of shapes an episode may draw from.

        Accepts ``"linear"``, a comma-separated ``"linear,gaussian"``, ``"random"`` for
        every implemented type, or ``None`` -> ``"linear"``. The comma form keeps the
        config field a ``str``, which is what ConfigDict needs to override it; a real
        list/tuple still works for programmatic callers.
        """
        if gradient_type is None:
            return ["linear"]
        if gradient_type == "random":
            return list(cls.TYPES)
        if isinstance(gradient_type, (list, tuple)):
            candidates = list(gradient_type)
        else:
            candidates = [t.strip() for t in str(gradient_type).split(",") if t.strip()]
        if not candidates:
            raise ValueError("gradient_type resolved to no candidates.")
        for t in candidates:
            if t not in cls.TYPES:
                raise ValueError(f"Unknown gradient_type '{t}'. Available: {cls.TYPES}")
        return candidates

    @classmethod
    def _build(cls, shape_id: jp.ndarray, build_args: dict) -> jp.ndarray:
        """Build the param vector for ``shape_id`` via a switch over all builders."""
        builders = [cls._build_linear, cls._build_gaussian]
        return jax.lax.switch(
            shape_id,
            [(lambda ba, fn=fn: fn(**ba)) for fn in builders],
            build_args,
        )

    @classmethod
    def evaluate(
        cls, shape_id: jp.ndarray, params: jp.ndarray, xy: jp.ndarray
    ) -> jp.ndarray:
        """Evaluate temperature ``T(xy)`` for the field ``(shape_id, params)``."""
        return jax.lax.switch(
            shape_id, [cls._eval_linear, cls._eval_gaussian], params, xy
        )

    @classmethod
    def setpoint_xy(
        cls, shape_id: jp.ndarray, params: jp.ndarray, setpoint: jp.ndarray
    ) -> jp.ndarray:
        """A representative point on the ``T = setpoint`` level set of this field.

        Diagnostic only (rendering marks it): the goal is the whole level set and the
        task scores temperature error. Each shape returns the point nearest its own
        reference -- the plate centre for ``linear``, the source for ``gaussian`` --
        clamped to the nearest achievable one if the setpoint is off the field's range,
        so this never yields NaN.
        """
        return jax.lax.switch(
            shape_id,
            [cls._setpoint_xy_linear, cls._setpoint_xy_gaussian],
            params,
            setpoint,
        )

    # --------------------------------------------------------------- linear field
    @staticmethod
    def _build_linear(
        min_temp,
        max_temp,
        arena_lx,
        arena_ly,
        grad_rot,
        source_x,
        source_y,
        source_sigma,
    ):
        """Pack params for a planar gradient pinned to the plate's temperature range.

        The field is ``t_mid + g . xy`` with ``g`` at ``grad_rot`` radians off +x, so
        the isotherms are straight lines perpendicular to ``g``.

        ``|g|`` is normalized by the rectangle's support function ``Lx|cos| + Ly|sin|``
        (its half-extent measured *along* ``g``) rather than by ``Lx``, so the plate
        still spans exactly ``[min_temp, max_temp]`` at every angle and a rotated draw
        is not also a steepness change. On a square plate |g| still varies with angle --
        only a disc region would remove that.
        """
        del source_x, source_y, source_sigma
        cos_t, sin_t = jp.cos(grad_rot), jp.sin(grad_rot)
        reach = arena_lx * jp.abs(cos_t) + arena_ly * jp.abs(sin_t)
        mag = (max_temp - min_temp) / (2.0 * reach)
        t_mid = 0.5 * (min_temp + max_temp)
        return _pack([t_mid, mag * cos_t, mag * sin_t])

    @staticmethod
    def _eval_linear(params, xy):
        t_mid, gx, gy = params[0], params[1], params[2]
        return t_mid + gx * xy[0] + gy * xy[1]

    @staticmethod
    def _setpoint_xy_linear(params, setpoint):
        """Point on the ``T = setpoint`` isotherm nearest the plate centre.

        The isotherm is perpendicular to ``g``, so that point is
        ``g * (setpoint - t_mid) / |g|^2``.
        """
        t_mid, gx, gy = params[0], params[1], params[2]
        g = jp.stack([gx, gy])
        g2 = jp.maximum(jp.sum(g**2), 1e-12)  # guard a degenerate flat field
        return g * ((setpoint - t_mid) / g2)

    # ------------------------------------------------------------- gaussian field
    @staticmethod
    def _build_gaussian(
        min_temp,
        max_temp,
        arena_lx,
        arena_ly,
        grad_rot,
        source_x,
        source_y,
        source_sigma,
    ):
        """Pack params for a radial heat source of peak ``max_temp`` at ``(sx, sy)``.

        Decays to ``min_temp`` with width ``sigma``, so the setpoint selects an
        iso-temperature *ring* around the source rather than the source itself.
        ``grad_rot`` is ignored -- rotating a radial field about its source is a no-op.
        """
        del arena_lx, arena_ly, grad_rot
        return _pack([min_temp, max_temp, source_x, source_y, source_sigma])

    @staticmethod
    def _eval_gaussian(params, xy):
        min_temp, max_temp, sx, sy, sigma = (
            params[0],
            params[1],
            params[2],
            params[3],
            params[4],
        )
        r2 = (xy[0] - sx) ** 2 + (xy[1] - sy) ** 2
        return min_temp + (max_temp - min_temp) * jp.exp(-r2 / (2.0 * sigma**2))

    @staticmethod
    def _setpoint_xy_gaussian(params, setpoint):
        """A point on the iso-``setpoint`` ring, at radius ``r*`` due +x of the source.

        Inverting the gaussian gives ``r* = sigma * sqrt(2 * ln((max - min) /
        (setpoint - min)))``, which diverges as the setpoint approaches ``min_temp``;
        the fraction is clipped so it saturates there instead.
        """
        min_temp, max_temp, sx, sy, sigma = (
            params[0],
            params[1],
            params[2],
            params[3],
            params[4],
        )
        span = jp.maximum(max_temp - min_temp, 1e-12)
        frac = jp.clip((setpoint - min_temp) / span, 1e-6, 1.0)
        r = sigma * jp.sqrt(2.0 * jp.maximum(-jp.log(frac), 0.0))
        return jp.stack([sx + r, sy])


class GridField:
    """Temperature field held on a discrete ``(ny, nx)`` grid over the arena.

    Only for fields that are genuinely discrete data -- an image-defined map, or one
    evolved with bounded-domain heat diffusion. The parametric shapes belong in
    :class:`Gradient`, which is exact at the worm's continuous position and diffuses in
    closed form anyway.

    Reads are bilinear (:meth:`evaluate`); seed from image data or :meth:`rasterize`,
    and advance a dynamic field with :meth:`diffuse`. To use one, store it in ``info``
    and read it from ``_temperature_at``.
    """

    @staticmethod
    def rasterize(shape_id, params, arena_lx, arena_ly, nx, ny):
        """Seed an ``(ny, nx)`` grid by evaluating an analytic shape at cell centers."""
        xs = jp.linspace(-arena_lx, arena_lx, nx)
        ys = jp.linspace(-arena_ly, arena_ly, ny)
        gx, gy = jp.meshgrid(xs, ys)  # (ny, nx)
        xy = jp.stack([gx.ravel(), gy.ravel()], axis=-1)
        vals = jax.vmap(lambda p: Gradient.evaluate(shape_id, params, p))(xy)
        return vals.reshape(ny, nx)

    @staticmethod
    def evaluate(grid, xy, arena_lx, arena_ly):
        """Bilinear interpolation of ``grid`` at world position ``xy`` (edge-clamped)."""
        ny, nx = grid.shape
        fx = jp.clip((xy[0] + arena_lx) / (2.0 * arena_lx) * (nx - 1), 0.0, nx - 1)
        fy = jp.clip((xy[1] + arena_ly) / (2.0 * arena_ly) * (ny - 1), 0.0, ny - 1)
        x0 = jp.floor(fx).astype(jp.int32)
        y0 = jp.floor(fy).astype(jp.int32)
        x1 = jp.minimum(x0 + 1, nx - 1)
        y1 = jp.minimum(y0 + 1, ny - 1)
        wx, wy = fx - x0, fy - y0
        return (
            grid[y0, x0] * (1 - wx) * (1 - wy)
            + grid[y0, x1] * wx * (1 - wy)
            + grid[y1, x0] * (1 - wx) * wy
            + grid[y1, x1] * wx * wy
        )

    @staticmethod
    def diffuse(grid, alpha, dt, dx, dy, n_sub):
        """Advance ``grid`` by heat diffusion ``dT/dt = alpha * laplacian(T)``.

        Explicit finite differences with Neumann (zero-flux) boundaries, so heat
        reflects off the arena walls. ``n_sub`` is a static sub-step count, chosen so
        each sub-step satisfies the explicit-diffusion stability bound.
        """
        dt_sub = dt / n_sub
        cx = alpha * dt_sub / dx**2
        cy = alpha * dt_sub / dy**2

        def body(g, _):
            gp = jp.pad(g, 1, mode="edge")  # zero-flux (Neumann) walls
            lap = cx * (gp[1:-1, 2:] - 2 * g + gp[1:-1, :-2]) + cy * (
                gp[2:, 1:-1] - 2 * g + gp[:-2, 1:-1]
            )
            return g + lap, None

        grid, _ = jax.lax.scan(body, grid, None, length=n_sub)
        return grid

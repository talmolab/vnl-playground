"""Thermal-gradient (scalar temperature field) factory for the thermotaxis task.

A temperature field maps a planar position ``(x, y)`` to a scalar temperature. The
field must be evaluated every simulation step on *traced* positions and may differ
per vmapped parallel environment, so a field cannot be stored as a Python object in
``mjx_env.State.info`` (info must be a pytree of arrays). Instead:

- :meth:`Gradient.make_gradient` (called once at ``reset``) packs a shape's parameters
  into a fixed-length array ``params``, which is stored in ``info`` alongside the
  integer ``shape_id`` naming the shape.
- :meth:`Gradient.evaluate` (called every step) is a pure function that
  ``jax.lax.switch`` es on ``shape_id`` to the right per-type evaluator.

A field describes the *plate*, not the agent: it is pinned to the arena by its physical
parameters (``min_temp`` / ``max_temp`` over ``arena_lx`` / ``arena_ly``, plus a source
location for radial shapes) and knows nothing about the setpoint. The setpoint is a
property of the *worm* (its preferred cultivation temperature), lives in the task
config, and the goal it implies -- the level set ``T = setpoint`` -- is *derived*
from the field by :meth:`Gradient.setpoint_xy` rather than configured. So a linear
field's target is the isotherm ``x = x*``, and a gaussian field's target is a *ring*
of radius ``r*`` about the source; in both cases moving the setpoint moves the goal.

This module does **no sampling**. Every parameter arrives as a concrete scalar that the
environment already drew from its own config intervals, so `reset` is the single place
per episode where randomness is consumed and this file stays a pure
parameters-to-field mapping: same inputs, same field, no key threading. The one place a
key still appears is :meth:`Gradient.sample_shape_id`, which picks among field *shapes*
-- a discrete choice over this registry, so it belongs here rather than in the env --
and even that takes the key explicitly rather than owning a stream.
"""

from typing import Any, List, Sequence, Tuple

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

    TYPES: Tuple[str, ...] = ("linear", "gaussian")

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

        Pure: every argument is a concrete scalar the caller has already drawn (see the
        module docstring), so this is a deterministic parameters-to-``params`` mapping
        with no key and no randomness. The argument names are exactly the environment's
        config keys, so the env can pass its draws through by keyword.

        Args:
            shape_id: int32 index into :attr:`TYPES`, e.g. from :meth:`sample_shape_id`.
            min_temp, max_temp: The plate's temperature range, and the only control on
                gradient steepness. Both shapes are pinned to these: ``linear`` runs
                ``min_temp`` at ``x = -arena_lx`` to ``max_temp`` at ``x = +arena_lx``,
                and ``gaussian`` peaks at ``max_temp`` on the source and decays to
                ``min_temp`` far from it.
            arena_lx, arena_ly: Arena half-extents.
            grad_rot: Direction of the gradient, in radians off +x. ``linear`` only --
                a radial shape has no direction to turn. 0 reproduces the v1 field.
            source_x, source_y: Heat-source location for radial shapes. Unused by
                ``linear``, which has no source -- its field is fixed by the plate's
                extent, temperature range and direction alone.
            source_sigma: Width of the radial falloff (gaussian only).

        Returns:
            The ``(_PARAM_WIDTH,)`` float parameter vector for this field. The plate
            *extent* is deliberately not packed in and not returned: it is the plate's
            boundary rather than a term in ``T(xy)``, and the caller already holds the
            values it passed in. The setpoint is absent for a different reason -- it
            belongs to the worm, not the plate.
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
    def sample_shape_id(cls, candidates: List[str], key: jax.Array) -> jp.ndarray:
        """Pick one of ``candidates`` (from :meth:`candidate_types`) as an int32 id.

        The only randomness left in this module, because choosing among field *shapes*
        is a choice over :attr:`TYPES` and so belongs with the registry. A single
        candidate resolves to a constant and consumes no randomness.
        """
        cand_ids = [cls.TYPES.index(t) for t in candidates]
        if len(cand_ids) == 1:
            return jp.asarray(cand_ids[0], dtype=jp.int32)
        local_idx = jax.random.randint(key, (), 0, len(cand_ids))
        return jp.asarray(cand_ids, dtype=jp.int32)[local_idx]

    @classmethod
    def candidate_types(cls, gradient_type: Any) -> List[str]:
        """Resolve ``gradient_type`` to the list of shapes an episode may draw from.

        Accepts ``"linear"``, a comma-separated ``"linear,gaussian"``, ``"random"`` for
        every implemented type, or ``None`` -> ``"linear"``. The comma form exists
        because the config field is typed ``str``: ConfigDict refuses to override a
        string with a list, so a sequence would make the multi-shape case reachable only
        by editing ``default_config`` -- and a field that changes type depending on what
        you want from it is exactly the ambiguity this config avoids elsewhere. A real
        ``list``/``tuple`` is still accepted for programmatic callers.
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
                raise ValueError(
                    f"Unknown gradient_type '{t}'. Available: {cls.TYPES}"
                )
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

        The *goal* is the whole level set -- an isotherm line for ``linear``, a ring
        about the source for ``gaussian`` -- and the task scores temperature error, so
        nothing in the environment needs a single goal point. This is a diagnostic:
        rendering marks it, and it is the natural way to ask "where does this setpoint
        put the target on this plate?".

        Each shape returns the point on its level set nearest the field's own
        reference (the plate centre for ``linear``, the source for ``gaussian``). If
        the setpoint is off the field's range the level set is empty and the returned
        point is clamped to the nearest achievable one, so this never yields NaN.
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

        The field is ``t_mid + g . xy`` with ``g`` pointing ``grad_rot`` radians off
        +x, so the isotherms are straight lines perpendicular to ``g`` -- a rotation of
        the ramp, not a radial field (that is ``gaussian``). ``grad_rot = 0`` reproduces
        the original +x-pointing v1 field exactly.

        ``|g|`` is normalized by the plate's half-extent measured *along* ``g`` -- the
        rectangle's support function ``Lx|cos| + Ly|sin|`` -- rather than by ``Lx``, so
        the plate still spans exactly ``[min_temp, max_temp]`` corner to corner at every
        angle. Without that the diagonal would reach further than the axis and the
        effective steepness (and so the start error that ``exp_scale`` is tuned against)
        would drift with the drawn angle. On a square plate the normalizer still varies
        with angle; only ``arena_lx == arena_ly`` *and* a disc region would make ``|g|``
        angle-independent.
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

        ``T = t_mid + g . xy``, so the isotherm is the line perpendicular to ``g``
        through ``g * (setpoint - t_mid) / |g|^2``, which is that nearest point.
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

        Decays to ``min_temp`` far away with width ``sigma``, so -- as for ``linear``
        -- the plate's temperature range is exactly ``[min_temp, max_temp]`` and the
        setpoint selects an iso-temperature *ring* around the source rather than the
        source itself. ``grad_rot`` is ignored: a radial field has no direction to turn
        (rotating it about its own source is the identity).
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
        (setpoint - min)))``: the peak (``setpoint = max``) collapses the ring to the
        source, and colder setpoints push it outward, diverging as the setpoint
        approaches ``min_temp``. The fraction is clipped so a setpoint above the peak
        gives ``r* = 0`` and one at/below ``min_temp`` saturates instead of diverging.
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
    """Temperature field held on a discrete 2D grid over the arena.

    Use this only for fields that are genuinely discrete data -- an arbitrary or
    image-defined temperature map, or a field you want to evolve with true
    bounded-domain heat diffusion. For the parametric shapes (linear, gaussian),
    prefer the analytic :class:`Gradient`: it returns the exact temperature at the
    worm's *continuous* position with no discretization/interpolation error, and
    those shapes even diffuse in closed form (a gaussian stays gaussian; a linear
    field is diffusion-invariant), so a grid buys nothing there.

    A grid necessarily samples space, so reads use bilinear interpolation. The array
    is ``(ny, nx)`` with ``x`` indexing axis 1 and ``y`` indexing axis 0. Seed it from
    image data directly, or from an analytic shape via :meth:`rasterize`; for a
    dynamic field, advance it each step with :meth:`diffuse`. To plug one into the
    env, store it in ``info`` and read it in ``_temperature_at`` via :meth:`evaluate`.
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

        Explicit finite differences with Neumann (zero-flux / insulated) boundaries,
        sub-stepped ``n_sub`` times for numerical stability (``n_sub`` is a static int
        chosen so each sub-step satisfies the explicit-diffusion stability bound).
        Unlike closed-form diffusion of an analytic shape, this respects the finite
        arena walls (heat reflects and total heat is conserved).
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

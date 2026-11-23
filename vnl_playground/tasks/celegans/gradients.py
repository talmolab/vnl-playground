"""Thermal fields for the thermotaxis task: plate shapes, field noise, and dynamics.

Three layers, all pure functions of explicit arrays (``info`` must be a pytree):

* :class:`Gradient` -- analytic plate shapes, packed into a fixed-width param vector
  keyed by an integer ``shape_id``. These are the field's initial condition.
* :class:`FieldNoise` -- spatially correlated noise (random Fourier features), frozen
  or drifting in time.
* :class:`StaticField` / :class:`DiffusingField` -- how the plate evolves, behind one
  ``init`` / ``evaluate`` / ``advance`` API whose state lives in ``info["field"]``.

A field describes the *plate*, not the setpoint, which belongs to the worm; the goal is
the derived level set ``T = setpoint``. Nothing here samples unless handed a key.
"""

from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jp

# Per-source columns of the gaussian mixture, in packed order.
SOURCE_PARAMS = ("x", "y", "sigma", "amp")

# Grid used to locate a mixture's isotherm numerically (markers only).
_SETPOINT_GRID = 65


def _pack(vals: Sequence[Any], width: int) -> jp.ndarray:
    """Pack scalars / flat arrays into a zero-padded ``(width,)`` vector."""
    flat = jp.concatenate([jp.ravel(jp.asarray(v, dtype=jp.float32)) for v in vals])
    return jp.zeros(width, dtype=jp.float32).at[: flat.shape[0]].set(flat)


def plate_axes(region: jp.ndarray, nx: int, ny: int) -> tuple:
    """Node coordinates ``(xs, ys)`` spanning the plate, edges included."""
    xs = jp.linspace(-region[0], region[0], nx)
    ys = jp.linspace(-region[1], region[1], ny)
    return xs, ys


class Gradient:
    """Factory + evaluator for the analytic plate shapes.

    ``TYPES`` is the registry; a shape's index into it is its ``shape_id``. Add one by
    implementing ``_build_<name>`` / ``_eval_<name>`` / ``_setpoint_xy_<name>`` and
    appending to ``TYPES`` and the branch lists below.
    """

    TYPES: tuple[str, ...] = ("linear", "gaussian")

    @staticmethod
    def param_width(max_sources: int) -> int:
        """Packed width: ``[base, (x, y, sigma, amp) * K]``, which also fits linear's 3."""
        return 1 + len(SOURCE_PARAMS) * max(int(max_sources), 1)

    # ------------------------------------------------------------------ factory
    @classmethod
    def make_gradient(
        cls,
        shape_id: jp.ndarray,
        *,
        min_temp: jp.ndarray,
        temp_slope: jp.ndarray,
        arena_lx: jp.ndarray,
        arena_ly: jp.ndarray,
        grad_rot: jp.ndarray,
        sources: jp.ndarray,
    ) -> jp.ndarray:
        """Pack one episode's field parameters for the shape ``shape_id``.

        Args:
            shape_id: int32 index into :attr:`TYPES`.
            min_temp: Plate base temperature: the linear plate's minimum, and the
                mixture's background.
            temp_slope: Linear gradient magnitude, in C/cm.
            arena_lx, arena_ly: Plate half-extents, in cm.
            grad_rot: Linear gradient direction, radians off +x.
            sources: ``(K, 4)`` rows of ``SOURCE_PARAMS``; inactive rows have amp 0.

        Returns:
            The ``(param_width(K),)`` parameter vector.
        """
        width = cls.param_width(sources.shape[0])
        args = dict(
            min_temp=min_temp,
            temp_slope=temp_slope,
            arena_lx=arena_lx,
            arena_ly=arena_ly,
            grad_rot=grad_rot,
            sources=sources,
        )
        builders = [cls._build_linear, cls._build_gaussian]
        return jax.lax.switch(
            shape_id, [lambda a, fn=fn: _pack(fn(**a), width) for fn in builders], args
        )

    @classmethod
    def sample_shape_id(cls, candidates: list[str], key: jax.Array) -> jp.ndarray:
        """Pick one of ``candidates`` as an int32 id (constant if only one)."""
        cand_ids = [cls.TYPES.index(t) for t in candidates]
        if len(cand_ids) == 1:
            return jp.asarray(cand_ids[0], dtype=jp.int32)
        local_idx = jax.random.randint(key, (), 0, len(cand_ids))
        return jp.asarray(cand_ids, dtype=jp.int32)[local_idx]

    @classmethod
    def candidate_types(cls, gradient_type: Any) -> list[str]:
        """Resolve ``gradient_type`` to the shapes an episode may draw from.

        Accepts ``"linear"``, a comma-separated ``"linear,gaussian"``, ``"random"`` for
        every type, a list/tuple, or ``None`` -> ``"linear"``.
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
    def evaluate(
        cls, shape_id: jp.ndarray, params: jp.ndarray, xy: jp.ndarray
    ) -> jp.ndarray:
        """Analytic plate temperature ``T(xy)`` for ``(shape_id, params)``."""
        return jax.lax.switch(
            shape_id, [cls._eval_linear, cls._eval_gaussian], params, xy
        )

    @classmethod
    def setpoint_xy(
        cls,
        shape_id: jp.ndarray,
        params: jp.ndarray,
        setpoint: jp.ndarray,
        region: jp.ndarray,
    ) -> jp.ndarray:
        """A point on the ``T = setpoint`` level set, for markers only."""
        return jax.lax.switch(
            shape_id,
            [cls._setpoint_xy_linear, cls._setpoint_xy_gaussian],
            params,
            setpoint,
            region,
        )

    # --------------------------------------------------------------- linear field
    @staticmethod
    def _build_linear(min_temp, temp_slope, arena_lx, arena_ly, grad_rot, sources):
        """``T = t_mid + g . xy`` with ``|g| = temp_slope`` at ``grad_rot``.

        ``reach`` is the plate's half-extent along ``g``, so ``min_temp`` is the true
        plate minimum and the maximum is ``min_temp + 2 * slope * reach``.
        """
        del sources
        cos_t, sin_t = jp.cos(grad_rot), jp.sin(grad_rot)
        reach = arena_lx * jp.abs(cos_t) + arena_ly * jp.abs(sin_t)
        t_mid = min_temp + temp_slope * reach
        return [t_mid, temp_slope * cos_t, temp_slope * sin_t]

    @staticmethod
    def _eval_linear(params, xy):
        return params[0] + params[1] * xy[0] + params[2] * xy[1]

    @staticmethod
    def _setpoint_xy_linear(params, setpoint, region):
        """Point on the isotherm nearest the plate centre: ``g (s - t_mid) / |g|^2``."""
        del region
        g = params[1:3]
        g2 = jp.maximum(jp.sum(g**2), 1e-12)  # guard a flat field
        return g * ((setpoint - params[0]) / g2)

    # ------------------------------------------------------------- gaussian mixture
    @staticmethod
    def _build_gaussian(min_temp, temp_slope, arena_lx, arena_ly, grad_rot, sources):
        """``[min_temp, sources.ravel()]``; ``T = min_temp + sum_i A_i g_i(r_i)``."""
        del temp_slope, arena_lx, arena_ly, grad_rot
        return [min_temp, sources]

    @staticmethod
    def _eval_gaussian(params, xy):
        src = params[1:].reshape(-1, len(SOURCE_PARAMS))  # (K, 4), K static
        r2 = (xy[0] - src[:, 0]) ** 2 + (xy[1] - src[:, 1]) ** 2
        sigma = jp.maximum(src[:, 2], 1e-6)  # padded rows of a linear vector are 0
        return params[0] + jp.sum(src[:, 3] * jp.exp(-r2 / (2.0 * sigma**2)))

    @classmethod
    def _setpoint_xy_gaussian(cls, params, setpoint, region):
        """Isotherm crossing nearest the plate centre, found on a grid.

        A cell is on the level set if ``T - setpoint`` changes sign to its right or upper
        neighbour; with no crossing, the cell closest in temperature.
        """
        xs, ys = plate_axes(region, _SETPOINT_GRID, _SETPOINT_GRID)
        gx, gy = jp.meshgrid(xs, ys)  # (ny, nx)
        pts = jp.stack([gx, gy], axis=-1)
        err = jax.vmap(jax.vmap(lambda p: cls._eval_gaussian(params, p)))(pts) - setpoint
        sign = err >= 0.0
        cross = jp.zeros_like(sign)
        cross = cross.at[:, :-1].set(sign[:, :-1] != sign[:, 1:])
        cross = cross.at[:-1, :].set(cross[:-1, :] | (sign[:-1, :] != sign[1:, :]))
        dist = jp.sqrt(gx**2 + gy**2)
        idx = jp.where(
            jp.any(cross),
            jp.argmin(jp.where(cross, dist, jp.inf)),
            jp.argmin(jp.abs(err)),
        )
        return pts.reshape(-1, 2)[idx]


class FieldNoise:
    """Smooth random field via random Fourier features.

    ``n(xy) = std * sqrt(2/K) * sum_k cos(w_k . xy + phi_k)`` with ``w ~ N(0, I/l^2)`` and
    ``phi ~ U(0, 2 pi)`` approximates a GP with variance ``std^2`` and squared-exponential
    kernel ``exp(-d^2 / 2 l^2)``, exact at any continuous position. Features are stored as
    ``(K, 5)`` rows ``[wx, wy, phi, std, tau]``; the episode's std and drift time ride
    along as constant columns so they can differ per episode.
    """

    @staticmethod
    def sample(
        key: jax.Array,
        std: jp.ndarray,
        length_scale: jp.ndarray,
        n_features: int,
        tau: jp.ndarray = 0.0,
    ) -> jp.ndarray:
        """Draw ``n_features`` random features for one episode (``tau <= 0``: frozen)."""
        w_key, phi_key = jax.random.split(key)
        omega = jax.random.normal(w_key, (n_features, 2)) / length_scale
        phi = jax.random.uniform(phi_key, (n_features, 1), maxval=2.0 * jp.pi)
        consts = jp.broadcast_to(jp.stack([std, jp.asarray(tau)]), (n_features, 2))
        return jp.concatenate([omega, phi, consts], axis=1).astype(jp.float32)

    @staticmethod
    def evaluate(feats: jp.ndarray, xy: jp.ndarray) -> jp.ndarray:
        """Noise value at a single position ``xy``."""
        k = feats.shape[0]
        phase = feats[:, :2] @ xy + feats[:, 2]
        return feats[0, 3] * jp.sqrt(2.0 / k) * jp.sum(jp.cos(phase))

    @staticmethod
    def rasterize(feats: jp.ndarray, xs: jp.ndarray, ys: jp.ndarray) -> jp.ndarray:
        """Noise on the ``(ny, nx)`` grid ``xs x ys``, separably.

        ``cos(a + b) = cos a cos b - sin a sin b`` with ``a = wx x`` and ``b = wy y + phi``
        turns ``K nx ny`` cosines into ``K (nx + ny)`` plus one matmul.
        """
        k = feats.shape[0]
        a = feats[:, 0:1] * xs[None, :]  # (K, nx)
        b = feats[:, 1:2] * ys[None, :] + feats[:, 2:3]  # (K, ny)
        grid = jp.cos(b).T @ jp.cos(a) - jp.sin(b).T @ jp.sin(a)  # (ny, nx)
        return feats[0, 3] * jp.sqrt(2.0 / k) * grid

    @staticmethod
    def drift(feats: jp.ndarray, key: jax.Array, dt: float) -> jp.ndarray:
        """Random-walk the phases so the field decorrelates as ``exp(-t / tau)``.

        Phase variance grows by ``2 dt / tau`` per step and ``E[cos(dphi)] =
        exp(-var / 2)``; the marginal variance is unchanged. ``tau <= 0``: no-op.
        """
        tau = feats[0, 4]
        var = jp.where(tau > 0.0, 2.0 * dt / jp.maximum(tau, 1e-12), 0.0)
        dphi = jp.sqrt(var) * jax.random.normal(key, (feats.shape[0],))
        return feats.at[:, 2].add(dphi)


class GridField:
    """Temperature held on a ``(ny, nx)`` node grid spanning the plate, edges included.

    Row index follows +y and column index +x. Reads are bilinear and edge-clamped.
    """

    @staticmethod
    def rasterize(
        fn: Callable[[jp.ndarray], jp.ndarray], region: jp.ndarray, nx: int, ny: int
    ) -> jp.ndarray:
        """Evaluate a pointwise field ``fn(xy)`` at every node."""
        xs, ys = plate_axes(region, nx, ny)
        gx, gy = jp.meshgrid(xs, ys)
        return jax.vmap(jax.vmap(lambda x, y: fn(jp.stack([x, y]))))(gx, gy)

    @staticmethod
    def evaluate(grid: jp.ndarray, xy: jp.ndarray, region: jp.ndarray) -> jp.ndarray:
        """Bilinear interpolation of ``grid`` at world position ``xy``."""
        ny, nx = grid.shape
        fx = jp.clip((xy[0] + region[0]) / (2.0 * region[0]) * (nx - 1), 0.0, nx - 1)
        fy = jp.clip((xy[1] + region[1]) / (2.0 * region[1]) * (ny - 1), 0.0, ny - 1)
        x0 = jp.minimum(jp.floor(fx).astype(jp.int32), nx - 2)
        y0 = jp.minimum(jp.floor(fy).astype(jp.int32), ny - 2)
        wx, wy = fx - x0, fy - y0
        return (
            grid[y0, x0] * (1 - wx) * (1 - wy)
            + grid[y0, x0 + 1] * wx * (1 - wy)
            + grid[y0 + 1, x0] * (1 - wx) * wy
            + grid[y0 + 1, x0 + 1] * wx * wy
        )

    @staticmethod
    def interior_mask(nx: int, ny: int) -> jp.ndarray:
        """``(ny, nx)`` bool, False on the boundary nodes."""
        mask = jp.zeros((ny, nx), dtype=bool)
        return mask.at[1:-1, 1:-1].set(True)

    @staticmethod
    def diffuse(
        grid: jp.ndarray,
        alpha: float,
        dt: float,
        dx: jp.ndarray,
        dy: jp.ndarray,
        n_sub: int,
        bc: str = "neumann",
    ) -> jp.ndarray:
        """Advance ``dT/dt = alpha * lap(T)`` by ``n_sub`` explicit steps of ``dt``.

        ``bc="neumann"``: zero-flux walls via mirrored ghost nodes (conserves the node
        mean). ``bc="dirichlet"``: boundary nodes are never updated, so they hold
        whatever they started at.
        """
        cx = alpha * dt / dx**2
        cy = alpha * dt / dy**2
        interior = GridField.interior_mask(grid.shape[1], grid.shape[0])

        def body(g, _):
            gp = jp.pad(g, 1, mode="edge")  # ghost = node -> zero flux across the wall
            lap = cx * (gp[1:-1, 2:] - 2 * g + gp[1:-1, :-2]) + cy * (
                gp[2:, 1:-1] - 2 * g + gp[:-2, 1:-1]
            )
            if bc == "dirichlet":
                lap = jp.where(interior, lap, 0.0)
            return g + lap, None

        grid, _ = jax.lax.scan(body, grid, None, length=n_sub)
        return grid


# ---------------------------------------------------------------- field dynamics
class StaticField:
    """Analytic plate plus noise; only the noise can change (if ``tau > 0``).

    State: ``{"shape_id", "params", "noise"}``.
    """

    def __init__(self, ctrl_dt: float, noise_on: bool, drifting: bool):
        self.ctrl_dt = float(ctrl_dt)
        self.noise_on = bool(noise_on)
        self.drifting = self.noise_on and bool(drifting)  # tau itself is per episode

    def init(self, shape_id, params, noise, region) -> dict:
        del region
        return {"shape_id": shape_id, "params": params, "noise": noise}

    def evaluate(self, state: dict, xy: jp.ndarray) -> jp.ndarray:
        temp = Gradient.evaluate(state["shape_id"], state["params"], xy)
        if self.noise_on:
            temp = temp + FieldNoise.evaluate(state["noise"], xy)
        return temp

    def advance(self, state: dict, key: jax.Array) -> dict:
        if not self.drifting:
            return state
        noise = FieldNoise.drift(state["noise"], key, self.ctrl_dt)
        return {**state, "noise": noise}


class DiffusingField:
    """Plate on a node grid, evolved by the heat equation at ``sim_dt``.

    The initial condition is the analytic shape plus noise, rasterized. With drift, each
    control step adds the noise increment as a heat source before diffusing.
    State: ``{"grid", "region", "noise"}``.
    """

    def __init__(
        self,
        *,
        alpha: float,
        nx: int,
        ny: int,
        bc: str,
        sim_dt: float,
        ctrl_dt: float,
        min_region: Sequence[float],
        noise_on: bool,
        drifting: bool,
    ):
        if bc not in ("neumann", "dirichlet"):
            raise ValueError(f"field_dynamics.bc must be neumann|dirichlet, got {bc!r}.")
        if nx < 3 or ny < 3:
            raise ValueError(f"field_dynamics grid must be >= 3x3, got {nx}x{ny}.")
        self.n_sub = int(round(ctrl_dt / sim_dt))
        if self.n_sub < 1 or abs(self.n_sub * sim_dt - ctrl_dt) > 1e-6 * ctrl_dt:
            raise ValueError(
                f"ctrl_dt ({ctrl_dt}) must be an integer multiple of sim_dt ({sim_dt})."
            )
        # FTCS stability on the finest grid any episode can draw.
        dx = 2.0 * float(min_region[0]) / (nx - 1)
        dy = 2.0 * float(min_region[1]) / (ny - 1)
        alpha_max = 0.5 / (sim_dt * (1.0 / dx**2 + 1.0 / dy**2))
        if alpha > alpha_max:
            raise ValueError(
                f"field_dynamics.alpha={alpha} is unstable at sim_dt={sim_dt} on a "
                f"{nx}x{ny} grid over the smallest plate (dx={dx:.4f}, dy={dy:.4f} cm); "
                f"need alpha <= {alpha_max:.4g} cm^2/s, or a coarser grid."
            )
        self.alpha, self.nx, self.ny, self.bc = float(alpha), int(nx), int(ny), bc
        self.alpha_max = alpha_max
        self.sim_dt, self.ctrl_dt = float(sim_dt), float(ctrl_dt)
        self.noise_on = bool(noise_on)
        self.drifting = self.noise_on and bool(drifting)

    def _noise_grid(self, noise, region):
        return FieldNoise.rasterize(noise, *plate_axes(region, self.nx, self.ny))

    def init(self, shape_id, params, noise, region) -> dict:
        grid = GridField.rasterize(
            lambda xy: Gradient.evaluate(shape_id, params, xy), region, self.nx, self.ny
        )
        if self.noise_on:
            grid = grid + self._noise_grid(noise, region)
        return {"grid": grid, "region": region, "noise": noise}

    def evaluate(self, state: dict, xy: jp.ndarray) -> jp.ndarray:
        return GridField.evaluate(state["grid"], xy, state["region"])

    def advance(self, state: dict, key: jax.Array) -> dict:
        grid, region, noise = state["grid"], state["region"], state["noise"]
        if self.drifting:
            new_noise = FieldNoise.drift(noise, key, self.ctrl_dt)
            inc = self._noise_grid(new_noise, region) - self._noise_grid(noise, region)
            if self.bc == "dirichlet":
                inc = jp.where(GridField.interior_mask(self.nx, self.ny), inc, 0.0)
            grid, noise = grid + inc, new_noise
        dx = 2.0 * region[0] / (self.nx - 1)
        dy = 2.0 * region[1] / (self.ny - 1)
        grid = GridField.diffuse(
            grid, self.alpha, self.sim_dt, dx, dy, self.n_sub, self.bc
        )
        return {"grid": grid, "region": region, "noise": noise}


def make_field_dynamics(
    cfg: Any,
    *,
    sim_dt: float,
    ctrl_dt: float,
    min_region: Sequence[float],
    noise_on: bool,
    drifting: bool,
) -> StaticField | DiffusingField:
    """Build the dynamics named by ``cfg.mode`` (``"static"`` | ``"diffusing"``).

    ``drifting`` is static (any episode may drift); each episode's tau is in its noise.
    """
    mode = str(cfg["mode"]).lower()
    if mode == "static":
        return StaticField(ctrl_dt, noise_on, drifting)
    if mode == "diffusing":
        return DiffusingField(
            alpha=float(cfg["alpha"]),
            nx=int(cfg["nx"]),
            ny=int(cfg["ny"]),
            bc=str(cfg["bc"]).lower(),
            sim_dt=sim_dt,
            ctrl_dt=ctrl_dt,
            min_region=min_region,
            noise_on=noise_on,
            drifting=drifting,
        )
    raise ValueError(f"field_dynamics.mode must be static|diffusing, got {mode!r}.")

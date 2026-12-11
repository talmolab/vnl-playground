"""Thermotaxis task for virtual C. elegans.

A thermal gradient (see :mod:`vnl_playground.tasks.celegans.gradients`) is laid over a
*subregion* of the standard infinite-plane arena floor -- a temperature-controlled plate
on a much larger table. The worm senses the local temperature and must reach the
``setpoint`` isotherm (biologically, its preferred cultivation temperature).

The plate is configured by its physics alone (base temperature, slope, extent, shape,
sources) and the setpoint belongs to the worm, so the goal is *derived*: the level set
``T = setpoint``, an isotherm line on a linear plate and rings around gaussian sources.
The field may carry smooth noise and may diffuse over the episode (``field_noise``,
``field_dynamics``).

Nothing geometric terminates -- ``nan`` is the only default termination, so runs end on
the harness's ``episode_length``. Off the plate the field is neither cut off nor held
flat: the plate's temperature anomaly decays as an isotropic gaussian of width
``outside_sigma`` toward an ambient temperature below ``min_temp``, so an escaped worm
always reads a gradient pointing home and leaving is a recoverable error. The field is
continuous but not smooth across the edge: the return slope is 0 at the edge itself,
peaks one sigma out and is dead by three.

Two asymmetries are deliberate. Temperature is *sensed* at the head, as the animal does,
but the reward and success test are evaluated at the body centroid -- the head's gait
sweep moves its temperature several times faster than the worm's net progress. And
thermal dose is always accumulated, but by default costs nothing (and is observed only
with ``thermal.observe_dose``).

Config convention, no exceptions: **a scalar is deterministic and anything randomizable
is a ``{"low", "high"}`` interval**, uniform per episode, with ``low == high``
deterministic (consuming no randomness). The one non-uniform interval is
``obs_noise_std``, log-uniform by default (``obs_noise_dist``, ``obs_noise_p_zero``),
and ``setpoint`` / ``init_x`` / ``init_y`` may leave a bound ``None`` to track the
episode's plate (its temperature range / ``init_extent`` of its half-extents).
The one discrete knob, ``gradient_type``, is always a string. Every interval is drawn in :meth:`Thermotaxis._init_info`, the single
per-episode sampler, which hands :func:`Gradient.make_gradient` concrete numbers.
"""

import collections
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from vnl_playground.tasks.celegans import base as celegans_base
from vnl_playground.tasks.celegans import consts
from vnl_playground.tasks.celegans.gradients import (
    SOURCE_PARAMS,
    FieldNoise,
    Gradient,
    make_field_dynamics,
    plate_axes,
)
from vnl_playground.tasks.reward_registry import RewardRegistry
from vnl_playground.tasks.utils import (
    resolve_interval,
    sample_interval,
)

_registry = RewardRegistry()

# Name of the texture + material the renderer bakes the thermal field into.
_FIELD_MATERIAL = "thermal_field"

# How far past the plate every view extends, in `outside_sigma` widths: the field is
# ~flat at ambient beyond 3 sigma, so 2 shows the whole navigable falloff.
_RENDER_FALLOFF_SIGMAS = 2.0

# Near clipping plane of the render-only model, as a fraction of the model's extent.
# MuJoCo's 0.01 default puts it 0.4 mm out here -- exactly where the zoomed worm cameras
# sit, so the floor and the near half of every marker get sliced away.
_RENDER_ZNEAR_FRACTION = 1e-4
# Floor on the start error in the normalized error-reduction metric, for the rare
# episode that spawns on the isotherm (`min_start_error_eps` normally prevents it).
_START_ERR_FLOOR = 1e-3

# Marker sites dotting the plate edge in the rendered model: spacing in WORM LENGTHS,
# radius as a fraction of that spacing, site group, and a cap (which thins the spacing
# uniformly rather than truncating an edge; ~340 sites on the default plate).
_BOUNDARY_SITE_SPACING = 0.5
_BOUNDARY_SITE_RADIUS = 0.15
_BOUNDARY_SITE_GROUP = 4
_MAX_BOUNDARY_SITES = 1200

# Site group of the overhead worm marker. Not the touch-sensor group (3), or showing the
# marker would drag a translucent capsule onto every segment with it.
_WORM_SITE_GROUP = 5

# Episodes drawn to measure the start-error distribution when auto-tuning exp_scale.
# One vmapped `_init_info` and no physics, so this costs milliseconds at construction.
_EXP_SCALE_SAMPLES = 4096

# Candidate start positions per episode when `min_start_error_eps > 0`. A fixed batch
# rather than a `lax.while_loop`, whose trip count under vmap is set by the unluckiest
# env in the batch. 16 leaves an all-fail probability of ~1e-11 on the widest configs.
_START_CANDIDATES = 16

# Plate config keys, in the order `reset` draws them; each is also `make_gradient`'s
# argument name, so adding a field parameter needs no wiring beyond these three places.
# `gradient_type` is absent: a discrete choice, drawn separately.
_GRADIENT_PARAMS = (
    "min_temp",
    "temp_slope",
    "arena_lx",
    "arena_ly",
    "grad_rot",
)

# Per-episode field-noise intervals (`field_noise.*`).
_NOISE_PARAMS = ("std", "length_scale", "tau")
# Random Fourier features per noise field: numerical accuracy, not physics.
_NOISE_FEATURES = 64

# Plate grid used at reset to measure the field's range (ambient, max error, checks).
_RANGE_GRID = 33

# Episodes drawn by the constructor's setpoint-reachability check.
_REACH_SAMPLES = 1024

# Knobs of the field OUTSIDE the plate. Not part of `_GRADIENT_PARAMS`: the falloff is
# the same for every shape and is applied by `_field_temp`, which is what keeps
# `Gradient.evaluate` free of the region extent.
_OUTSIDE_PARAMS = ("outside_sigma", "ambient_drop")


def default_config() -> config_dict.ConfigDict:
    """Returns the default configuration for the Thermotaxis environment."""
    config = config_dict.create(
        episode_length=2000,
        action_repeat=1,
        init_z=0.0,
        # ------------------------------------------------------------- the WORM
        # Planar start, written to the root slide joints by reset() and checked against
        # the thermal region at construction. Widening it widens the start error, which
        # `temperature.exp_scale` is tuned against. The default origin start is 1.05 cm
        # from the isotherm at x = 1.0 (the body spawns ~0.05 cm behind the root).
        # A None bound tracks THIS episode's plate: low -> -init_extent * L, high ->
        # +init_extent * L, with L its `arena_lx` / `arena_ly` half-extent.
        init_x={"low": 0.0, "high": 0.0},
        init_y={"low": 0.0, "high": 0.0},
        init_extent=0.95,  # 0.95 * 2 cm = +/- 1.9 on the default plate
        # Minimum start error as a MULTIPLE of `success.epsilon`; 0 disables it. Without
        # it a plate-sized start rectangle spawns the worm already inside the band ~10%
        # of the time, so `in_band` pays for holding still and the success metrics read
        # healthy while the policy has learned nothing. Rejection-sampled at the ROOT
        # rather than the reward point, so it is not exact below ~1 epsilon.
        min_start_error_eps=2.0,
        # Initial heading in RADIANS (the `free_body_rot` hinge); 0 faces +x, straight up
        # the default gradient. Randomizing it forces gradient *search* -- a fixed
        # heading leaves the default field solvable open-loop -- and is the axis most
        # likely to need `obs_history` > 0. The hinge sits at the first segment, so a
        # heading also swings the reward point on a ~0.05 cm circle.
        init_rot={"low": 0.0, "high": 0.0},
        # The worm's preferred cultivation temperature, IN DEGREES, and the only control
        # over where it has to go. On the default plate (T = 20 + 2.5x) setpoint 22.5
        # puts the isotherm at x = 1.0, each degree moving it 0.4 cm right; the
        # constructor prints the target and warns if the interval leaves the plate's
        # range (no isotherm -> unsolvable). Randomizing it across mid-plate is the
        # second search axis: the goal lands on either side, so the SIGN matters.
        # A None bound tracks THIS episode's measured plate range (low -> plate min,
        # high -> plate max), so {None, None} puts the isotherm uniformly anywhere on
        # the plate whatever min_temp / temp_slope draw -- in cm, the same task.
        setpoint={"low": 22.5, "high": 22.5},
        # ------------------------------------------------------------ the PLATE
        # The plate's physics only; the target comes from `setpoint` above. Names are
        # exactly `Gradient.make_gradient`'s arguments (see `_GRADIENT_PARAMS`).
        # Field shape(s) an episode may draw: "linear", a comma-separated
        # "linear,gaussian" to pick per episode, or "random" for every type.
        gradient_type="linear",
        # Plate base temperature (linear: its minimum; gaussian: the background) and the
        # linear slope in C/cm. The max is derived: min + 2 * slope * reach along g.
        min_temp={"low": 15.0, "high": 15.0},
        temp_slope={"low": 2.5, "high": 2.5},
        # Per-episode slope draw: "uniform" or "log_uniform" (needs low > 0; equal
        # weight per decade, for ranges spanning shallow to steep plates).
        temp_slope_dist="uniform",
        # Half-extents of the thermal region, in cm: a genuine per-episode plate size
        # (stored in `info["region"]`), not just a slope knob. Only the RENDERED floor
        # and the model geometry use the static upper bound, being built once.
        arena_lx={"low": 2.0, "high": 2.0},
        arena_ly={"low": 2.0, "high": 2.0},
        # -------------------------------------------------------------- the WALLS
        # Optional physical fence at the plate edge, OFF because it puts the off-plate
        # falloff out of reach and kills the `region/*` metrics. Static geometry, so a
        # randomized extent is fenced at its largest draw (the constructor warns). Sizes
        # in cm; the worm is ~0.1 long with a ~0.004 body radius.
        walls=dict(
            enabled=False,
            # No continuous collision detection, so a wall is transparent above
            # thickness / sim_dt = 4 cm/s. The worm tops out near 0.07.
            thickness=0.04,
            height=0.02,  # above the floor, ~5 body radii
            depth=0.01,  # below it: the worm rests ~0.003 cm under the floor plane
            margin=0.0,  # slack outside the plate before the inner face
            # MuJoCo's defaults, not the task's agar-soft floor contact (d0 = 0), which
            # a worm driven at 1 cm/s pushed straight through. Friction stays the task's.
            solimp={
                "d0": 0.9,
                "dwidth": 0.95,
                "width": 0.001,
                "midpoint": 0.5,
                "power": 2,
            },
            solref={"timeconst": 0.02, "dampratio": 1.0},
        ),
        # ------------------------------------------------- the field OUTSIDE the plate
        #     T(xy) = T_amb + (T(edge nearest xy) - T_amb) * exp(-d^2 / (2 sigma^2))
        # with `d` the distance to the plate rectangle, so every escape direction decays
        # alike and the gradient out there points home. Inside, d = 0 and this is exactly
        # the plate's own field. `outside_sigma` is the falloff length in cm: the return
        # slope is 0 at the edge, peaks at d = sigma (3 C/cm off the cold edge on the
        # defaults, 9 off the hot one) and is dead by 3 sigma.
        outside_sigma={"low": 1.0, "high": 1.0},
        # Ambient as a drop below the plate's measured minimum, in measured plate spans,
        # per episode. Must be > 0, or the outside sits at the cold edge's own
        # temperature -- the flat dead zone this falloff exists to remove. 0.5 puts
        # ambient at 10 C here, so `T - setpoint` spans ~[-12.5, +2.5].
        ambient_drop={"low": 0.5, "high": 0.5},
        # Gradient direction in RADIANS off +x -- `linear` only, and the strongest search
        # axis: fixed, "up-gradient" is always world +x, an answer the worm can memorize.
        # |g| stays `temp_slope` at every angle, so on a square plate rotation moves the
        # centre temperature (20 -> 22.07 C at 45 deg); the exp_scale auto-tune sees it.
        grad_rot={"low": 0.0, "high": 0.0},
        # Gaussian mixture, `gaussian` shape only: T = min_temp + sum_i A_i exp(-r_i^2 /
        # 2 sigma_i^2). Each source draws its own x/y/sigma/amp; amp is signed (cold sinks
        # allowed) and its peak slope is |amp| / (sigma sqrt(e)). One source puts the
        # setpoint ring at r = sigma sqrt(2 ln(amp / (setpoint - min))).
        gaussian=dict(
            max_sources=1,  # static; sizes the param vector
            n_sources={"low": 1, "high": 1},  # active per episode, ints in [1, max]
            x={"low": 0.0, "high": 0.0},
            y={"low": 0.0, "high": 0.0},
            sigma={"low": 1.0, "high": 1.0},  # cm
            amp={"low": 10.0, "high": 10.0},  # C above min_temp
        ),
        # Smooth spatial noise ON the plate (fades off it with the anomaly), independent
        # of the per-step sensor `obs_noise_std`: a GP-like field of std C and
        # correlation length cm, drawn once per episode. tau > 0 (s) drifts it with
        # correlation exp(-t / tau), tau <= 0 freezes it; an interval straddling 0 mixes
        # frozen and drifting episodes. Under diffusion the drift is a heat source.
        field_noise=dict(
            std={"low": 0.0, "high": 0.0},
            # cm, > 0; useful ~0.1 (fine ripples) .. ~4 (one tilt across the plate).
            length_scale={"low": 0.5, "high": 0.5},
            # s, any real; useful ~ctrl_dt (white in time) .. ~episode (near frozen).
            tau={"low": 0.0, "high": 0.0},
            # Draw for each param with low < high: "uniform" | "log_uniform" (needs
            # low > 0; frozen episodes come from p_frozen instead).
            dist="uniform",
            # "C" | "r" (linear plates only): std given as r = noise slope / temp_slope, so
            # std_C = r * length_scale * temp_slope and the wrong-way share Phi(-1/r)
            # does not depend on the scale or the plate.
            std_units="C",
            p_frozen=0.0,  # share of episodes with tau forced to 0, on top of the draw
        ),
        # "static": the field never changes (except drifting noise). "diffusing": it is
        # rasterized onto an nx x ny plate grid and follows dT/dt = alpha lap(T) at
        # sim_dt. bc "neumann" insulates the edges (relaxes to the mean); "dirichlet"
        # holds them at their initial values (a linear plate then never changes). The
        # off-plate falloff follows the evolving edge. A changing field also moves the
        # `progress` potential without the worm moving.
        field_dynamics=dict(
            mode="static",
            alpha=1.4e-3,  # cm^2/s, ~agar; stability limit ~0.1 on the default grid
            nx=64,
            ny=64,
            bc="neumann",
        ),
        # ------------------------------------------------------- sensing and scoring
        # Thermosensory body: C. elegans senses temperature at the head, not the root.
        sensor_body="torso1_body",
        # Where the REWARD and success criterion are evaluated: "centroid" | "root" |
        # "head". The head's gait sweep changes its temperature several times faster than
        # the worm's net progress, so scoring there has SNR well below 1 and lets a nose
        # flick count as success.
        reward_body="centroid",
        # Thermal stress: a dimensionless hinge, 0 inside [setpoint - cold_tol, setpoint +
        # hot_tol] and linear outside it (asymmetric -- heat is the noxious side). Its
        # time integral, the "dose", is always accumulated; making it matter is opt-in via
        # the `thermal_stress` reward or a `thermal_dose` termination.
        thermal=dict(
            hot_tol=2.0,
            cold_tol=4.0,
            dose_scale=30.0,  # divides the dose to make the observed value O(1)
            # Append dose / dose_scale to task_obs. The tolerances are in C, so on steep
            # plates an unused dose is a large, growing input that slows learning; turn it
            # off unless the dose costs something. True keeps old checkpoints' obs width.
            observe_dose=True,
        ),
        # What SUCCESS means, in one place: `epsilon` is the band half-width and
        # `hold_steps` how many CONSECUTIVE steps inside it count as reaching the
        # setpoint. `epsilon_units` "C" reads it in degrees; "cm" (linear plates only)
        # in distance from the isotherm, i.e. `epsilon * temp_slope` C per episode, so the
        # band keeps its spatial width as the slope is swept or randomized. `epsilon` is shared with the `in_band` reward -- paying for one band
        # and scoring on another is a mismatch -- but `hold_steps` deliberately is not
        # (see that term). Four metrics come out of it, shaped for the eval wrapper's
        # sum-over-episode aggregation:
        #   success/entered_band     -> 1/0 per episode: ever entered the band
        #   success/reached_setpoint -> 1/0 per episode: ever held it `hold_steps`
        #   success/in_band          -> steps spent in the band
        #   success/in_band/per_step -> fraction of the episode spent in the band
        # Progress is also logged config-free as `error_reduction/*` (see `_is_done`):
        #   error_reduction/net                 -> err_start - err_final, in degrees
        #   error_reduction/net/per_step        -> mean per-step drop in error
        #   error_reduction/normalized          -> the same over err_start: 0 = no
        #                                          reduction, 1 = sitting on the setpoint
        #   error_reduction/normalized/per_step -> mean per-step normalized drop
        success=dict(epsilon=0.5, epsilon_units="C", hold_steps=20),
        # Observation realism, all off by default and independent: additive white noise,
        # pure transport delay in control steps (<= max_obs_delay), and a first-order
        # sensor response lag in seconds (<= 0 disables).
        # Sensor noise std (C) is drawn once per episode, the noise itself per step.
        # Fixed level: low == high. Override as obs_noise_std.low/.high, not a scalar.
        obs_noise_std={"low": 0.0, "high": 0.0},
        obs_noise_dist="log_uniform",  # "log_uniform" (needs low > 0) | "uniform"
        obs_noise_p_zero=0.0,  # share of episodes with no noise, on top of the draw
        # Units of obs_noise_std: "C" (degrees) or "cm" (linear plates only): the drawn
        # std is a position-equivalent error, scaled by this episode's temp_slope to C,
        # so the noise is equally hard on shallow and steep plates.
        obs_noise_units="C",
        # Also emit obs["privileged_state"] for an asymmetric critic (train with
        # obs_keys.value=privileged_state): task_obs plus the reward's inputs at the
        # reward point (see `_privileged_extras`). The policy's obs is unchanged.
        privileged_obs=False,
        obs_delay=0,
        max_obs_delay=4,
        sensor_tau=0.0,
        # PAST temperature readings appended to the observation, most-recent-first, each
        # relative to the setpoint and taken from the same delayed/lagged/noisy buffer.
        # This is what makes dT/dt computable from a single observation, which is how
        # C. elegans thermotaxis works (AFD is a temporal differentiator); at 0 a
        # memoryless policy sees only a level and must infer motion elsewhere.
        obs_history=20,
        # Control steps between history samples: element k is the reading k * stride
        # steps back, so the window spans obs_history * stride steps at the same input
        # width. Point samples, not bin means: a stride near half the head-swing period
        # or longer aliases the swing (use sensor_tau to low-pass first).
        obs_history_stride=1,
        # Sample-and-hold sensor: sample every `obs_history_stride` steps from reset and
        # hold the obs in between, so the newest reading is 0..stride-1 steps old and the
        # history shifts by one slot per sample. False: the newest reading is current.
        obs_hold=False,
        reward_terms={
            # Dense guidance: weight * exp(-(err / exp_scale)^2 / 2). A per-step LEVEL,
            # so it rejects undulation noise well but is farmable by loitering.
            #
            # exp_scale is the width in degrees. The reward's SLOPE is what teaches, and
            # for a fixed error e it peaks at exp_scale = e / sqrt(2) -- so the rule is
            # exp_scale ~= start error / 1.4, retuned on any change to steepness or to
            # the start->setpoint distance. Or leave it <= 0 and the constructor measures
            # it once across every randomized axis (2.625 C -> 1.857 here).
            "temperature": {"weight": 1.0, "exp_scale": -1.0},
            # Alternative dense channel, off by default: potential-based progress, the
            # per-step change in a potential of the error. Telescopes over a trajectory,
            # so it cannot be farmed and is worth at most `weight` for a whole episode.
            "progress": {
                "weight": 0.0,
                # "linear"   -> phi = 1 - err/max_err: constant-magnitude guidance.
                # "gaussian" -> phi = exp(-(err/exp_scale)^2/2): peaks near the goal,
                #               weakest where a lost worm needs it most.
                "mode": "linear",
                "max_err": 0.0,  # 0 = auto (max reachable error, per episode)
                # Only used by mode="gaussian"; <= 0 auto-tunes it as for `temperature`.
                "exp_scale": -1.0,
            },
            # Graded cost for sitting outside the thermal tolerance band.
            "thermal_stress": {"weight": 0.0},
            # Per-step bonus for every step inside `success.epsilon`, paying the worm to
            # GET to the isotherm and STAY there. Replaces a terminating success, which
            # was farmable (hovering just outside beat succeeding, since succeeding
            # forfeited the rest of the episode); being in the band now strictly
            # dominates, with no bonus >= w/(1-gamma) constraint. Ignores
            # `success.hold_steps` on purpose -- a payout gated on N consecutive steps is
            # farmable by leaving and re-entering, a per-step stream has nothing to re-arm.
            "in_band": {"weight": 1.0},
            # Terminal reward/penalty per termination; keys must name ENABLED ones or the
            # flag lookup KeyErrors. `reached_setpoint` is absent because success no
            # longer terminates -- re-enabling it means adding its bonus back here AND
            # zeroing `in_band`, or the same event pays twice.
            "termination_bonus": {
                "bonuses": {
                    "nan": 0.0,
                }
            },
            # Two independent wall terms, both read from the physics' contacts (per-wall
            # contact sensors under warp, mjx's contact table under jax) rather than the
            # touch sensors (the policy's own noisy channel):
            #   wall_collision: -w * touching, blind to force, discourages leaning
            #   wall_impact:    -w * touching * F^2 / (F^2 + force_scale^2)
            # F is the contact normal force in body weights. The Hill squash is quadratic
            # near zero, so a graze is nearly free where a sigmoid would price it like a
            # real hit, and it bounds the per-step cost at w.
            "wall_collision": {"weight": 0.0},
            # force_scale: the force scoring 0.5, the measured median hit
            "wall_impact": {"weight": 0.0, "force_scale": 0.05},
            # Per-step time cost -> reach the setpoint ASAP. Off: the loiter exploit is
            # closed by `in_band`, not by this. Enabling it shrinks the hovering payoff to
            # (weight_temp - weight_time) per step.
            "time": {"weight": 0.0},
            # Metabolic proxies on the decoder's muscle ctrl (95 muscles, 0-1), per step.
            # control: -w * sum(ctrl^2), ~12 at any speed (tonic ~0.33/muscle), so it
            # barely sees gait. control_diff: -w * sum((ctrl_t - ctrl_{t-1})^2), tracks
            # undulation frequency and so speed: ~0.12 / 0.27 / 0.43 at 0.1 / 0.3 /
            # 0.5 mm/s (MaintainVelocity calibration); lin300 reference 1.3 on approach.
            "control": {"weight": 0.0},
            "control_diff": {"weight": 0.0},
            "energy": {"weight": 0.0, "max_value": 50.0},
        },
        termination_criteria={
            # Success is OFF here: it is the `in_band` reward and the `success/*` metrics
            # instead. Takes no arguments, reading the `success` block above.
            # "reached_setpoint": {},
            # Leaving the plate is OFF, and the reason the field now extends past it: a
            # cliff at an invisible boundary, at a point where the then-clamped field
            # gave the worm no gradient home. Still MEASURED either way, by the
            # `region/*` metrics. Takes `margin` and `require_all_bodies`.
            # "out_of_bounds": {"margin": 0.0, "require_all_bodies": True},
            "nan": {},
            # "thermal_dose": {"max_dose": 30.0},  # opt-in: see `thermal` above
        },
        **celegans_base.default_config(),
    )
    return config


class Thermotaxis(celegans_base.CelegansEnv):
    """Thermotaxis environment: navigate a thermal gradient to a target temperature.

    Reachability note: the default scale is sized to the worm (empirical speed
    0.01-0.03 cm/s, max ~0.07), so the ~1 cm start->setpoint distance is covered in
    ~1000 of the 2000 steps even at the slow end. Keep a direct traversal comfortably
    inside the episode when changing ``init_x`` / ``setpoint`` / ``arena_lx`` /
    ``episode_length``, or an enabled ``time`` cost makes every step net-negative.
    """

    _registry = _registry

    def __init__(
        self,
        rng: jax.Array = jax.random.PRNGKey(0),
        config: config_dict.ConfigDict = default_config(),
        config_overrides: dict[str, str | int | list[Any]] | None = None,
    ) -> None:
        """Builds the arena, worm and (optional) walls, then compiles the model.

        ``rng`` is stored for reference only; per-episode randomness comes from the key
        passed to :meth:`reset`.
        """
        super().__init__(config, config_overrides)
        self._rng = rng
        if "thermal_dose" in self._config.termination_criteria and not (
            self._config.thermal.observe_dose
        ):
            warnings.warn(
                "thermal_dose termination with thermal.observe_dose=False: the policy "
                "cannot see the state that ends its episode."
            )

        # Resolve every static interval up front, so the per-episode path never touches
        # the ConfigDict and a bad `gradient_type` fails here rather than at first reset.
        self._grad = {
            name: resolve_interval(self._config[name], name)
            for name in _GRADIENT_PARAMS
        }
        slope_dist = str(self._config.get("temp_slope_dist", "uniform"))
        if slope_dist not in ("uniform", "log_uniform"):
            raise ValueError(
                f"temp_slope_dist must be 'uniform' or 'log_uniform'; got {slope_dist!r}."
            )
        lo, hi = self._grad["temp_slope"]
        if slope_dist == "log_uniform" and lo <= 0.0:
            raise ValueError(f"log_uniform temp_slope needs low > 0 (got {lo}).")
        self._slope_log = slope_dist == "log_uniform" and lo < hi  # static switch
        self._shape_candidates = Gradient.candidate_types(self._config.gradient_type)
        self._outside = {
            name: resolve_interval(self._config[name], name) for name in _OUTSIDE_PARAMS
        }
        if self._outside["outside_sigma"][0] <= 0.0:
            raise ValueError(
                f"outside_sigma must be > 0 (got {list(self._outside['outside_sigma'])});"
                " it is the gaussian falloff length off the plate, in cm."
            )
        if self._outside["ambient_drop"][0] < 0.0:
            raise ValueError(
                f"ambient_drop must be >= 0 (got {list(self._outside['ambient_drop'])});"
                " it is how far BELOW min_temp the field decays, in plate spans."
            )
        if self._outside["ambient_drop"][0] == 0.0:
            warnings.warn(
                "ambient_drop=0 decays the field to min_temp outside the plate, i.e. to "
                "the cold edge's own temperature -- a worm leaving on the cold side "
                "sees a flat field and has no gradient to navigate back with."
            )
        self._resolve_field_config()

        # ConfigDict annoyingly sorts dictionary by keys
        friction = [
            self.config.friction["tan_floor"],
            self.config.friction["tan_body"],
            self.config.friction["tor"],
            self.config.friction["roll_floor"],
            self.config.friction["roll_body"],
        ]
        solimp = [
            self.config.solimp["d0"],
            self.config.solimp["dwidth"],
            self.config.solimp["width"],
            self.config.solimp["midpoint"],
            self.config.solimp["power"],
        ]
        solref = [
            self.config.solref["timeconst"],
            self.config.solref["dampratio"],
        ]
        solreffriction = [
            self.config.solreffriction["timeconst"],
            self.config.solreffriction["dampratio"],
        ]

        if self.config.contact_geom.lower() == "mesh":
            contact_geom = mujoco.mjtGeom.mjGEOM_MESH
        elif self.config.contact_geom.lower() == "capsule":
            contact_geom = mujoco.mjtGeom.mjGEOM_CAPSULE
        else:
            contact_geom = mujoco.mjtGeom.mjGEOM_SPHERE

        # Spawn at the origin facing +x; the planar (x, y) start is set in reset() by
        # writing the root slide-joint qpos (see base's _set_root).
        self.add_worm(
            torque_actuators=self._config.torque_actuators,
            rescale_factor=self._config.rescale_factor,
            pos=[0.0, 0.0, self._config.init_z],
            quat=(1, 0, 0, 0),
            friction=friction,
            solimp=solimp,
            solref=solref,
            solreffriction=solreffriction,
            contact_geom=contact_geom,
            muscle_config=self._config.muscle_config,
            joint_config=self._config.joint_config,
        )

        self._spec.worldbody.add_light(pos=[0, 0, 10], dir=[0, 0, -1])

        # After add_worm, so wall contacts can be paired with the walker's geoms, and
        # before compile, so the walls are part of the real model.
        self._wall_names: list[str] = self._add_plate_walls(
            friction, solreffriction, contact_geom
        )
        self._wall_sensors: list[str] = self._add_wall_contact_sensors()

        # NOTE: the floor geom is left exactly as the shared arena defines it -- the
        # thermal region is a task-level construct, not a physical edge, so contact
        # geometry and every proprioceptive input match the other C. elegans tasks.

        # Marker site so a top-down render shows the ~mm worm at all, sized against the
        # FIELD extent since that is what the overhead camera frames. Its own site group,
        # so render() can show it overhead and hide it on the zoomed gait view.
        lx, ly = self._field_extent()
        worm_site = self._spec.body(f"{self.root_name}{self.suffix}").add_site()
        worm_site.name = "worm_marker"
        worm_site.type = mujoco.mjtGeom.mjGEOM_SPHERE
        worm_site.size = [0.05 * min(lx, ly), 0.0, 0.0]
        worm_site.rgba = [0.1, 0.1, 0.1, 1.0]
        worm_site.group = _WORM_SITE_GROUP

        self.compile()

        # Static model data for `_wall_contact_state`, which runs under trace.
        self._wall_geom_ids = np.array(
            [self.mj_model.geom(name).id for name in self._wall_names], dtype=np.int32
        )
        # Normal axis (0 = x, 1 = y) of each wall: its thinnest horizontal side.
        self._wall_normal_axis = [
            int(np.argmin(self.mj_model.geom_size[i][:2])) for i in self._wall_geom_ids
        ]
        # The two backends store contacts differently; pick the reader once.
        self._wall_contact_state = (
            self._wall_contact_state_warp
            if str(self.get_param("mujoco_impl")).lower() == "warp"
            else self._wall_contact_state_jax
        )
        # Normalizes the contact force into body weights; measured off the model so it
        # follows `rescale_factor` and gravity.
        self._worm_weight = float(
            sum(
                self.mj_model.body_mass[self.mj_model.body(f"{name}{self.suffix}").id]
                for name in self.body_names
            )
            * abs(float(self.mj_model.opt.gravity[2]))
        )

        # The unit for anything sized against the animal (currently the edge markers).
        self._worm_length = self._measure_worm_length()

        # Normalizer for the base class's `rewards/normalized` metric, which brax's
        # EvalWrapper sums over an episode -- so it must be the best achievable EPISODE
        # return. The two dense channels differ in kind and cannot share one rule:
        # `temperature` and `in_band` are per-step (worth weight * episode_length), while
        # `progress` telescopes to at most `weight` over any episode. Both dense terms
        # are read, not just the enabled one, so this follows whichever the config picks.
        temperature_weight = float(
            self._config.reward_terms.get("temperature", {}).get("weight", 0.0)
        )
        progress_weight = float(
            self._config.reward_terms.get("progress", {}).get("weight", 0.0)
        )
        bonuses = (
            self._config.reward_terms.get("termination_bonus", {})
            .get("bonuses", {})
            .values()
        )
        in_band_weight = float(
            self._config.reward_terms.get("in_band", {}).get("weight", 0.0)
        )
        self.max_reward = (
            (temperature_weight + in_band_weight) * int(self._config.episode_length)
            + progress_weight
            + max([0.0] + [float(bonus) for bonus in bonuses])
        )

        # The success band, from the one place that defines it (`config.success`). Its
        # per-episode value in degrees is `info["success_eps"]` (see `_episode_eps`);
        # step() advances the in-band counter, terminations and rewards only read it.
        self._resolve_success_band()
        self._success_hold = max(int(self._config.success.hold_steps), 1)
        # Minimum spawn distance from the target isotherm, in bands. Static, so
        # `_init_info`'s rejection branch is decided at trace time.
        self._min_start_mult = float(self._config.min_start_error_eps)

        # Forward-Euler blend coefficient for the RC sensor lag, clamped to 1 so a tau
        # below the control step just tracks the true temperature.
        self._sensor_tau = float(self._config.sensor_tau)
        self._rc_lag = self._sensor_tau > 0.0
        self._rc_coeff = (
            min(float(self.ctrl_dt) / self._sensor_tau, 1.0) if self._rc_lag else 1.0
        )

        # One ring buffer of past readings serves both the transport delay (which picks
        # the read offset) and the observation history (which walks back from it), so it
        # holds obs_delay + obs_history * stride + 1 samples -- and at least
        # max_obs_delay + 1, so obs_delay can be raised up to that without resizing.
        self._obs_delay = int(self._config.obs_delay)
        self._obs_history = int(self._config.obs_history)
        self._obs_stride = int(self._config.get("obs_history_stride", 1))
        if self._obs_stride < 1:
            raise ValueError(f"obs_history_stride ({self._obs_stride}) must be >= 1.")
        self._obs_hold = bool(self._config.get("obs_hold", False))
        self._privileged_obs = bool(self._config.get("privileged_obs", False))
        self._resolve_obs_noise()
        if self._obs_delay < 0 or self._obs_history < 0:
            raise ValueError(
                f"obs_delay ({self._obs_delay}) and obs_history "
                f"({self._obs_history}) must be non-negative."
            )
        if self._obs_delay > int(self._config.max_obs_delay):
            raise ValueError(
                f"obs_delay ({self._obs_delay}) exceeds max_obs_delay "
                f"({int(self._config.max_obs_delay)})."
            )
        self._buf_len = (
            max(
                int(self._config.max_obs_delay),
                self._obs_delay
                + self._obs_history * self._obs_stride
                + (self._obs_stride - 1 if self._obs_hold else 0),
            )
            + 1
        )

        # Start pose. Checked against the SMALLEST drawable plate, and only a warning:
        # starting out in the falloff is legal, just a weaker gradient to work with. Any
        # heading is legal (the hinge wraps), so it gets no extent.
        start_lx, start_ly = self._min_region_extent()
        self._init_extent = float(self._config.get("init_extent", 0.95))
        self._init_x = self._resolve_open_interval("init_x", start_lx)
        self._init_y = self._resolve_open_interval("init_y", start_ly)
        self._init_rot = resolve_interval(self._config.init_rot, "init_rot")
        self._setpoint = self._resolve_open_interval("setpoint")
        self._check_setpoint_reachable()
        edge = f"{self._init_extent:g} L"
        print(
            f"Worm will start in x={self._interval_str(self._init_x, '-' + edge, edge)}, "
            f"y={self._interval_str(self._init_y, '-' + edge, edge)}, "
            f"heading={list(self._init_rot)} rad, "
            f"setpoint={self._setpoint_str()} C "
            "(low == high on an axis is a fixed value)."
        )
        target = self._static_target_xy()
        if target is not None:
            print(
                f"Target level set (T = {self._setpoint[0]} C) passes through "
                f"({float(target[0]):.3f}, {float(target[1]):.3f}) cm."
            )

        # Last: it draws episodes, so every interval above must already be resolved.
        self._resolve_exp_scale()

    # ----------------------------------------------------------------- the walls
    def _add_plate_walls(
        self,
        friction: Sequence[float],
        solreffriction: Sequence[float],
        contact_geom: mujoco.mjtGeom,
    ) -> list[str]:
        """Fences the plate with walls if ``config.walls.enabled``, else returns [].

        Placed at the largest drawable plate, since the walls are compiled once, and
        sunk ``walls.depth`` below the floor so the worm -- which rests under the floor
        plane on this soft contact model -- cannot slip beneath them.
        """
        if not bool(self._config.walls.enabled):
            return []
        lx, ly = self._region_extent()
        min_lx, min_ly = self._min_region_extent()
        if (min_lx, min_ly) != (lx, ly):
            warnings.warn(
                "walls.enabled with a randomized plate extent (arena_lx="
                f"{list(self._grad_interval('arena_lx'))}, arena_ly="
                f"{list(self._grad_interval('arena_ly'))}): the walls are static "
                f"geometry and are placed at the LARGEST draw ({lx}, {ly}), so smaller "
                "plates are not fenced at their own edge."
            )
        floor_z = float(self._spec.geom("floor").pos[2])
        depth = float(self._config.walls.depth)
        # ConfigDict sorts dicts by key, so spell out MuJoCo's order.
        wall_solimp = [
            self._config.walls.solimp[key]
            for key in ("d0", "dwidth", "width", "midpoint", "power")
        ]
        wall_solref = [
            self._config.walls.solref[key] for key in ("timeconst", "dampratio")
        ]
        walls = self.add_border_walls(
            lx=lx,
            ly=ly,
            thickness=float(self._config.walls.thickness),
            height=float(self._config.walls.height) + depth,
            base_z=floor_z - depth,
            margin=float(self._config.walls.margin),
            friction=friction,
            solimp=wall_solimp,
            solref=wall_solref,
            solreffriction=solreffriction,
            contact_geom=contact_geom,
        )
        print(
            f"Fenced the plate with {len(walls)} walls at "
            f"|x| = {lx + float(self._config.walls.margin)}, "
            f"|y| = {ly + float(self._config.walls.margin)} cm "
            f"(thickness {self._config.walls.thickness}, "
            f"height {self._config.walls.height} above the floor)."
        )
        return walls

    @property
    def has_walls(self) -> bool:
        """Whether the plate is physically fenced (see ``config.walls``)."""
        return bool(self._wall_names)

    def _wall_extent(self) -> tuple:
        """Half-extents of the fenced area (the walls' inner faces), in cm.

        Static, unlike ``info["region"]``: the walls cannot follow a randomized extent.
        """
        lx, ly = self._region_extent()
        margin = float(self._config.walls.margin)
        return lx + margin, ly + margin

    def _add_wall_contact_sensors(self) -> list[str]:
        """Adds a contact sensor per wall (warp only) reading the worm's contacts with it.

        Warp's contact pool is shared by every env, so scanning it can't tell whose
        contacts are whose; the sensors match per world. MJX's jax impl can't match a
        body subtree, and walls aren't used there, so it keeps its own reader.

        Returns:
            Sensor names, in ``self._wall_names`` order; [] if none were added.
        """
        if not self._wall_names or str(self.get_param("mujoco_impl")).lower() != "warp":
            return []
        # The walker's top body (torso1), not `root_name` (mid-body torso13): a
        # subtree sensor on that would miss the front half.
        (top,) = [b for b in self._spec.worldbody.bodies if b.name.endswith(self.suffix)]
        names = []
        for wall in self._wall_names:
            names.append(f"{wall}_contact")
            self._spec.add_sensor(
                name=names[-1],
                type=mujoco.mjtSensor.mjSENS_CONTACT,
                objtype=mujoco.mjtObj.mjOBJ_XBODY,  # the body's whole subtree
                objname=top.name,
                reftype=mujoco.mjtObj.mjOBJ_GEOM,
                refname=wall,
                intprm=[3, 3, 1],  # data found|force, reduce netforce, 1 slot
            )
        # Warp stores at most this many matches per sensor and world (default 64) but
        # its netforce loop reads all of them, past the buffer. Allow ~4 contacts per
        # collidable worm geom (a capsule makes <= 2 with a box), rounded to a power of
        # two for its tile sort.
        geoms = top.find_all(mujoco.mjtObj.mjOBJ_GEOM)
        n_geoms = sum(1 for g in geoms if g.contype or g.conaffinity)
        maxmatch = 1 << int(np.ceil(np.log2(max(64, 4 * n_geoms))))
        self._spec.add_numeric(name="contact_sensor_maxmatch", data=[maxmatch])
        return names

    def _wall_force(self, active, adr, efc_force) -> tuple:
        """Shared tail of the two backends: ``(n_contacts, force in body weights)``.

        Args:
            active: Per-contact mask of real, penetrating worm/wall contacts.
            adr: Per-contact index of the contact's NORMAL row in ``efc_force``.
            efc_force: The solver's constraint forces.
        """
        # An inactive row's address is not a valid index, so clamp before gathering and
        # let `active` (not the gather) decide what counts.
        normal = jp.where(active, efc_force[jp.clip(adr, 0, efc_force.shape[0] - 1)], 0.0)
        return jp.sum(active).astype(jp.int32), jp.sum(normal) / self._worm_weight

    def _wall_contact_state_jax(self, data: mjx.Data) -> tuple:
        """Active worm/wall contacts under the jax impl, which keeps a fixed table.

        Unused rows sit at a non-negative distance, so ``dist < 0`` means both
        penetrating and real.
        """
        if not self.has_walls:
            return jp.zeros((), dtype=jp.int32), jp.zeros(())
        impl = data._impl
        contact = impl.contact
        is_wall = jp.any(
            jp.isin(contact.geom, jp.asarray(self._wall_geom_ids)), axis=-1
        )
        active = jp.logical_and(contact.dist < 0.0, is_wall)
        return self._wall_force(active, contact.efc_address, impl.efc_force)

    def _wall_contact_state_warp(self, data: mjx.Data) -> tuple:
        """Worm/wall contacts under the warp impl, from the per-wall contact sensors.

        Each reads ``[n matched, net force]``, the force in the global frame. Its part
        along the wall's normal is the summed normal force; friction is tangential.
        """
        if not self.has_walls:
            return jp.zeros((), dtype=jp.int32), jp.zeros(())
        count, force = 0.0, 0.0
        for name, axis in zip(self._wall_sensors, self._wall_normal_axis):
            s = data.bind(self.mjx_model, self._spec.sensor(name)).sensordata
            count += s[0]
            force += jp.abs(s[1 + axis])
        return jp.asarray(count).astype(jp.int32), force / self._worm_weight

    # ------------------------------------------------------- exp_scale autotuning
    def _spawn_centroid_offset(self) -> jp.ndarray:
        """Planar offset from the spawn point to the body centroid, at heading 0.

        The worm is rigid in the rest pose, so the centroid sits a fixed ~0.05 cm behind
        the spawn point and a heading merely rotates that offset. One forward pass here
        therefore gives the reward point for *any* sampled start and heading, which is
        what lets :meth:`_sample_start_errors` skip physics.
        """
        data = mjx.make_data(
            self.mj_model,
            impl=self._config.mujoco_impl,
            naconmax=self._config.naconmax,
            njmax=self._config.njmax,
        )
        data = self._set_root(data, pos=(0.0, 0.0, 0.0), rot=0.0)
        return self._body_xy(data)

    def _sample_start_errors(self, n_samples: int) -> np.ndarray:
        """Start errors ``|T(reward point) - setpoint|`` over ``n_samples`` episodes.

        Draws through :meth:`_init_info` rather than re-deriving the field, so it
        measures exactly what ``reset`` produces across every randomized axis with no
        closed form to keep in step. Only the spawn pose is shortcut, via
        :meth:`_spawn_centroid_offset`.
        """
        infos = jax.vmap(self._init_info)(
            jax.random.split(jax.random.PRNGKey(0), n_samples)
        )
        offset = self._spawn_centroid_offset()
        cos, sin = jp.cos(infos["start_rot"]), jp.sin(infos["start_rot"])
        rotated = jp.stack(
            [cos * offset[0] - sin * offset[1], sin * offset[0] + cos * offset[1]],
            axis=-1,
        )
        xy = infos["start_xy"] + rotated
        temps = jax.vmap(self._temperature_at)(xy, infos)
        return np.asarray(jp.abs(temps - infos["setpoint"]))

    @staticmethod
    def _slope_optimal_scale(errors: np.ndarray) -> float:
        """The gaussian width capturing the most guidance, on average, at these errors.

        For a single error ``e`` the slope of ``w * exp(-(e/s)^2 / 2)`` is maximized at
        ``s = e / sqrt(2)``, the ``start error / 1.4`` rule quoted in ``default_config``.
        Averaging that slope over a *distribution* of errors breaks the rule rather than
        extending it: the attainable slope diverges as ``e -> 0``, so episodes spawning
        near the isotherm dominate the mean and drive the optimum toward zero width
        (measured: a 17.5-25 setpoint spread gave 0.105).

        So maximize the mean slope *relative to the best achievable at that same error*,
        ``u * exp(1 - u)`` with ``u = (e/s)^2 / 2`` -- scale-free, in [0, 1], and exactly
        1 at the closed form, which a single fixed error therefore reproduces. Solved on
        a 512-point log grid, resolving well under a percent.
        """
        grid = np.geomspace(
            0.05 * float(np.mean(errors)), 5.0 * float(errors.max()), 512
        )
        u = 0.5 * (errors[:, None] / grid[None, :]) ** 2
        captured = u * np.exp(1.0 - u)  # (n_errors, n_grid), each in [0, 1]
        return float(grid[int(np.argmax(captured.mean(axis=0)))])

    def _resolve_exp_scale(self) -> None:
        """Replace every gaussian ``exp_scale <= 0`` with a measured value.

        Covers ``temperature`` and ``progress`` in ``mode="gaussian"``. Both pay through
        the same ``phi = exp(-(e/s)^2 / 2)``: one as a level, the other as its per-step
        change ``~ phi'(e) * de``, so the slope that teaches is the same function of
        ``e`` and one tuned width serves both. Errors are sampled once, only if needed.

        Resolved once here, not per reset: a per-episode width would make the same state
        worth different amounts in different episodes. The number is written back into
        the config, so a saved config reports what the run trained with -- which also
        makes it sticky, and re-tuning means putting the sentinel back.
        """
        terms = self._config.reward_terms
        names = [
            name
            for name in ("temperature", "progress")
            if name in terms
            and float(terms[name].get("exp_scale", 1.0)) <= 0.0
            and (name != "progress" or terms[name].get("mode", "linear") == "gaussian")
        ]
        if not names:
            return
        errors = self._sample_start_errors(_EXP_SCALE_SAMPLES)
        mean_err = float(np.mean(errors))
        if mean_err < 1e-3:
            raise ValueError(
                "Cannot auto-tune exp_scale: the mean start error is "
                f"{mean_err:.2e} C, i.e. the worm spawns essentially on the target "
                "isotherm, so there is no approach to shape. Move init_x / setpoint "
                "apart, or set exp_scale explicitly."
            )
        scale = self._slope_optimal_scale(errors)
        for name in names:
            terms[name]["exp_scale"] = scale
        print(
            f"Auto-tuned exp_scale = {scale:.3f} for {', '.join(names)} from a "
            f"start error of {mean_err:.3f} +/- {float(np.std(errors)):.3f} C "
            f"(range {float(np.min(errors)):.3f}-{float(np.max(errors)):.3f}, "
            f"{_EXP_SCALE_SAMPLES} sampled episodes)."
        )
        # A width below the success band means the dense channel is ~flat everywhere the
        # worm still has work to do -- it only pays once the episode is already won.
        if scale < self._nominal_eps():
            warnings.warn(
                f"Auto-tuned exp_scale ({scale:.3f}) is below the "
                f"reached_setpoint epsilon ({self._nominal_eps():.3f} C), so the dense reward "
                "is essentially flat outside the success band and guides nothing. The "
                "start error is too small for shaping to matter -- move init_x / "
                "setpoint apart."
            )

    def _resolve_success_band(self) -> None:
        """Validate ``success.epsilon`` and its units (``"C"`` or ``"cm"``)."""
        self._success_eps = float(self._config.success.epsilon)
        units = str(self._config.success.get("epsilon_units", "C"))
        if units not in ("C", "cm"):
            raise ValueError(f"success.epsilon_units must be 'C' or 'cm'; got {units!r}.")
        if units == "cm" and self._shape_candidates != ["linear"]:
            # Only a linear plate has one slope to convert by; elsewhere it varies in space.
            raise ValueError(
                "success.epsilon_units='cm' needs gradient_type='linear'; got "
                f"{self._shape_candidates}."
            )
        self._eps_in_cm = units == "cm"

    def _episode_eps(self, temp_slope: jp.ndarray) -> jp.ndarray:
        """This episode's band half-width in degrees, given its plate slope (C/cm)."""
        if self._eps_in_cm:
            return (self._success_eps * temp_slope).astype(jp.float32)
        return jp.asarray(self._success_eps, dtype=jp.float32)

    def _nominal_eps(self) -> float:
        """Band half-width in degrees at the mid slope, for constructor messages."""
        if self._eps_in_cm:
            return self._success_eps * float(np.mean(self._grad["temp_slope"]))
        return self._success_eps

    def _resolve_obs_noise(self) -> None:
        """Validate the per-episode sensor-noise std distribution."""
        low, high = resolve_interval(self._config.obs_noise_std, "obs_noise_std")
        dist = str(self._config.obs_noise_dist)
        p_zero = float(self._config.obs_noise_p_zero)
        if low < 0.0:
            raise ValueError(f"obs_noise_std low ({low}) must be >= 0.")
        if dist not in ("log_uniform", "uniform"):
            raise ValueError(
                f"obs_noise_dist must be 'log_uniform' or 'uniform'; got {dist!r}."
            )
        if dist == "log_uniform" and low < high and low <= 0.0:
            raise ValueError(
                f"log_uniform obs_noise_std needs low > 0 (got {low}); use "
                "obs_noise_p_zero for noiseless episodes."
            )
        if not 0.0 <= p_zero <= 1.0:
            raise ValueError(f"obs_noise_p_zero ({p_zero}) must be in [0, 1].")
        units = str(self._config.get("obs_noise_units", "C"))
        if units not in ("C", "cm"):
            raise ValueError(f"obs_noise_units must be 'C' or 'cm'; got {units!r}.")
        if units == "cm" and self._shape_candidates != ["linear"]:
            raise ValueError(
                "obs_noise_units='cm' needs gradient_type='linear'; got "
                f"{self._shape_candidates}."
            )
        self._obs_noise_in_cm = units == "cm"
        self._obs_noise = (low, high)
        self._obs_noise_dist = dist
        self._obs_noise_p_zero = p_zero
        # Static switch: the per-step draw is compiled out when no episode can be noisy.
        self._obs_noise_on = high > 0.0 and p_zero < 1.0

    def _sample_obs_noise_std(self, key: jax.Array) -> jp.ndarray:
        """This episode's sensor-noise std: 0 w.p. p_zero, else a (log-)uniform draw.

        Deterministic parts (low == high, p_zero in {0, 1}) consume no randomness.
        """
        low, high = self._obs_noise
        zero_key, std_key = jax.random.split(key)
        if low == high:
            std = jp.asarray(low, dtype=jp.float32)
        elif self._obs_noise_dist == "log_uniform":
            std = jp.exp(
                jax.random.uniform(std_key, (), minval=np.log(low), maxval=np.log(high))
            )
        else:
            std = jax.random.uniform(std_key, (), minval=low, maxval=high)
        if self._obs_noise_p_zero >= 1.0:
            return jp.zeros((), jp.float32)
        if self._obs_noise_p_zero > 0.0:
            std = jp.where(
                jax.random.uniform(zero_key, ()) < self._obs_noise_p_zero, 0.0, std
            )
        return std.astype(jp.float32)

    def _resolve_field_config(self) -> None:
        """Resolve gaussian sources, field noise and dynamics; build ``self._field``."""
        g = self._config.gaussian
        self._max_sources = int(g.max_sources)
        n_lo, n_hi = resolve_interval(g.n_sources, "gaussian.n_sources")
        self._n_sources = (int(n_lo), int(n_hi))
        if not 1 <= self._n_sources[0] <= self._n_sources[1] <= self._max_sources:
            raise ValueError(
                f"gaussian.n_sources={list(self._n_sources)} must lie in "
                f"[1, max_sources={self._max_sources}]."
            )
        self._sources = {
            name: resolve_interval(g[name], f"gaussian.{name}")
            for name in SOURCE_PARAMS
        }
        if self._sources["sigma"][0] <= 0.0:
            raise ValueError("gaussian.sigma must be > 0.")

        fn = self._config.field_noise
        self._noise = {
            name: resolve_interval(fn[name], f"field_noise.{name}")
            for name in _NOISE_PARAMS
        }
        self._noise_on = self._noise["std"][1] > 0.0
        if self._noise_on and self._noise["length_scale"][0] <= 0.0:
            raise ValueError("field_noise.length_scale must be > 0.")
        self._noise_dist = str(fn.get("dist", "uniform"))
        if self._noise_dist not in ("uniform", "log_uniform"):
            raise ValueError(
                "field_noise.dist must be 'uniform' or 'log_uniform'; got "
                f"{self._noise_dist!r}."
            )
        for name, (lo, hi) in self._noise.items():
            if self._noise_dist == "log_uniform" and lo < hi and lo <= 0.0:
                raise ValueError(
                    f"log_uniform field_noise.{name} needs low > 0 (got {lo}); use "
                    "field_noise.p_frozen for frozen episodes."
                )
        units = str(fn.get("std_units", "C"))
        if units not in ("C", "r"):
            raise ValueError(f"field_noise.std_units must be 'C' or 'r'; got {units!r}.")
        if units == "r" and self._shape_candidates != ["linear"]:
            raise ValueError(
                "field_noise.std_units='r' needs gradient_type='linear'; got "
                f"{self._shape_candidates}."
            )
        self._noise_std_r = units == "r"
        self._noise_p_frozen = float(fn.get("p_frozen", 0.0))
        if not 0.0 <= self._noise_p_frozen <= 1.0:
            raise ValueError(
                f"field_noise.p_frozen ({self._noise_p_frozen}) must be in [0, 1]."
            )

        self._field = make_field_dynamics(
            self._config.field_dynamics,
            sim_dt=float(self.sim_dt),
            ctrl_dt=float(self.ctrl_dt),
            min_region=self._min_region_extent(),
            noise_on=self._noise_on,
            drifting=self._noise["tau"][1] > 0.0 and self._noise_p_frozen < 1.0,
        )


    def _sample_noise_param(self, name: str, key: jax.Array) -> jp.ndarray:
        """One field-noise param: the constant, or a (log-)uniform draw (`field_noise.dist`)."""
        lo, hi = self._noise[name]
        if self._noise_dist == "log_uniform" and lo < hi:
            return jp.exp(
                jax.random.uniform(key, (), minval=np.log(lo), maxval=np.log(hi))
            ).astype(jp.float32)
        return sample_interval((lo, hi), key)

    @property
    def _field_is_dynamic(self) -> bool:
        """True if the field changes within an episode (diffusion or drifting noise)."""
        return self._field.drifting or self._config.field_dynamics.mode != "static"

    # ----------------------------------------------------------------- helpers
    def _grad_interval(self, name: str) -> tuple:
        """``(low, high)`` for one plate parameter, resolved once in ``__init__``."""
        return self._grad[name]

    def _region_extent(self) -> tuple:
        """LARGEST thermal-region half-extents (Lx, Ly) the config can draw.

        The static upper bound, so it is only correct for what is built once and must
        contain every draw: the rendered floor, the field texture, the marker size and
        the construction-time checks. Anything per-episode -- clamping, the potential's
        normalizer, out-of-bounds -- must read ``info["region"]`` instead.
        """
        return self._grad_interval("arena_lx")[1], self._grad_interval("arena_ly")[1]

    def _field_extent(self, region: Sequence[float] | None = None) -> tuple:
        """Half-extents worth DRAWING: the plate plus the useful part of its falloff.

        Every view extends by :data:`_RENDER_FALLOFF_SIGMAS` gaussian widths, past which
        the field is flat at ambient. ``region`` is one episode's plate (from
        ``info["region"]``); omitted, this is the static upper bound.
        """
        lx, ly = self._region_extent() if region is None else (region[0], region[1])
        margin = _RENDER_FALLOFF_SIGMAS * self._outside["outside_sigma"][1]
        return float(lx) + margin, float(ly) + margin

    def _measure_worm_length(self) -> float:
        """Head-to-tail distance in the model's rest pose, in cm.

        Measured rather than hardcoded so it tracks ``rescale_factor``, and taken between
        :data:`consts.END_EFFECTORS` rather than over a bounding box, which the arena
        plane would swamp.
        """
        data = mujoco.MjData(self.mj_model)
        mujoco.mj_forward(self.mj_model, data)
        head, tail = consts.END_EFFECTORS[0], consts.END_EFFECTORS[-1]
        pos = [
            data.xpos[self.mj_model.body(f"{name}{self.suffix}").id]
            for name in (head, tail)
        ]
        return float(np.linalg.norm(pos[1] - pos[0]))

    def _min_region_extent(self) -> tuple:
        """SMALLEST half-extents the config can draw, for every-episode checks."""
        return self._grad_interval("arena_lx")[0], self._grad_interval("arena_ly")[0]

    def _resolve_open_interval(
        self, name: str, extent: float | None = None
    ) -> tuple[float | None, float | None]:
        """``(low, high)`` for config ``name``; a ``None`` bound defers to the episode.

        Two numbers go through :func:`resolve_interval` (and its ``extent`` warning).
        One fixed bound may still invert against a plate draw.
        """
        spec = self._config[name]
        try:
            low, high = spec["low"], spec["high"]
        except (TypeError, KeyError, IndexError) as exc:
            raise ValueError(
                f"{name} must be a mapping with 'low' and 'high' keys; got {spec!r}."
            ) from exc
        if low is not None and high is not None:
            return resolve_interval(spec, name, extent)
        return (
            None if low is None else float(low),
            None if high is None else float(high),
        )

    @staticmethod
    def _sample_open_interval(
        interval: tuple[float | None, float | None],
        key: jax.Array,
        low_default: jp.ndarray,
        high_default: jp.ndarray,
    ) -> jp.ndarray:
        """``U(low, high)`` with ``None`` bounds filled per episode; fixed -> as before."""
        low, high = interval
        if low is not None and high is not None:
            return sample_interval((low, high), key)
        lo = low_default if low is None else jp.asarray(low, jp.float32)
        hi = high_default if high is None else jp.asarray(high, jp.float32)
        return jax.random.uniform(key, (), minval=lo, maxval=hi).astype(jp.float32)

    @staticmethod
    def _interval_str(interval, low_name: str, high_name: str) -> str:
        """An interval for messages, naming its episode-tracking bounds."""
        low, high = interval
        return (
            f"[{low_name if low is None else low}, {high_name if high is None else high}]"
        )

    def _setpoint_str(self) -> str:
        """Setpoint interval for messages, naming plate-tracking bounds."""
        return self._interval_str(self._setpoint, "plate min", "plate max")

    @property
    def _setpoint_fixed(self) -> bool:
        """True if every episode draws the same setpoint (no plate-tracking bound)."""
        low, high = self._setpoint
        return low is not None and low == high

    def _sample_setpoint(self, key: jax.Array, plate_range: jp.ndarray) -> jp.ndarray:
        """This episode's setpoint: ``U(low, high)``, ``None`` bounds from ``plate_range``."""
        return self._sample_open_interval(
            self._setpoint, key, plate_range[0], plate_range[1]
        )

    def _sample_start(self, key: jax.Array, region: jp.ndarray) -> jp.ndarray:
        """Root ``(x, y)``; ``None`` bounds are ``+/- init_extent`` of ``region``.

        Splits ``key`` exactly as :func:`sample_intervals`, so fixed bounds draw as before.
        """
        kx, ky = jax.random.split(key, 2)
        reach = self._init_extent * region
        x = self._sample_open_interval(self._init_x, kx, -reach[0], reach[0])
        y = self._sample_open_interval(self._init_y, ky, -reach[1], reach[1])
        return jp.stack([x, y]).astype(jp.float32)

    def _check_setpoint_reachable(self) -> None:
        """Check the setpoint against the plate ranges the config actually draws.

        Measured over :data:`_REACH_SAMPLES` episodes of :meth:`_init_info`, so it covers
        derived maxima, mixtures and noise alike. A setpoint outside an episode's plate
        range has no level set there and is unsolvable: raises if that holds for every
        draw, warns if only for some.
        """
        infos = jax.vmap(self._init_info)(
            jax.random.split(jax.random.PRNGKey(1), _REACH_SAMPLES)
        )
        lo, hi = np.asarray(infos["plate_range"]).T
        s = np.asarray(infos["setpoint"])
        off = (s < lo) | (s > hi)
        span = (
            f"plate ranges drawn: min in [{lo.min():.2f}, {lo.max():.2f}], "
            f"max in [{hi.min():.2f}, {hi.max():.2f}] C"
        )
        if off.all():
            raise ValueError(
                f"setpoint={self._setpoint_str()} is off-plate in every sampled "
                f"episode ({span}); no episode has a target level set."
            )
        if off.any():
            warnings.warn(
                f"setpoint={self._setpoint_str()} is off-plate in {off.mean():.1%} of "
                f"sampled episodes ({span}); those are unsolvable."
            )
        if (hi - lo < 1e-3).any():
            warnings.warn("Some drawn plates are flat (range < 1e-3 C).")

    def _field_is_deterministic(self) -> bool:
        """True if every plate draw is the same (noise aside)."""
        intervals = [self._n_sources, *self._grad.values()]
        intervals += list(self._sources.values())
        return (
            self._setpoint_fixed
            and len(self._shape_candidates) == 1
            and all(lo == hi for lo, hi in intervals)
        )

    def _static_target_xy(self) -> np.ndarray | None:
        """The target point for this config, or ``None`` if it varies per episode.

        Constructor readout only -- the environment never needs a goal *point*, just the
        temperature error.
        """
        if not self._field_is_deterministic():
            return None
        info = self._init_info(jax.random.PRNGKey(0))
        return np.asarray(
            Gradient.setpoint_xy(
                info["shape_id"], info["temp_field"], info["setpoint"], info["region"]
            )
        )

    def _episode_target_xy(self, info: Mapping[str, Any]) -> tuple:
        """``(x, y)`` marker for one episode's goal, as plain floats (rendering only).

        Located on the noiseless initial shape; the goal is the whole level set, which
        :meth:`plot_trajectory` draws as a contour.
        """
        xy = Gradient.setpoint_xy(
            info["shape_id"],
            jp.asarray(info["temp_field"]),
            info["setpoint"],
            jp.asarray(info["region"]),
        )
        xy = np.asarray(xy, dtype=np.float32)
        return float(xy[0]), float(xy[1])

    def _sensor_xy(self, data: mjx.Data) -> jp.ndarray:
        """Planar ``(x, y)`` of the thermosensory head body (temperature is read here)."""
        return self._get_body_pos(data, self._config.sensor_body)[: self.config.dim]

    def _body_xy(self, data: mjx.Data) -> jp.ndarray:
        """Planar position the *reward* is scored at (see ``config.reward_body``).

        ``centroid`` (the mean over all segments) rejects the undulation best; ``root``
        is one lookup and still much quieter than ``head``.
        """
        where = str(self._config.reward_body).lower()
        if where == "head":
            return self._sensor_xy(data)
        if where == "root":
            return self._get_root_pos(data)[: self.config.dim]
        if where != "centroid":
            raise ValueError(
                f"Unknown reward_body '{where}'; expected centroid | root | head."
            )
        bodies = self._get_bodies_pos(data, flatten=False)
        return jp.mean(
            jp.stack([p[: self.config.dim] for p in bodies.values()]), axis=0
        )

    def _off_plate(self, data: mjx.Data, info: Mapping[str, Any]) -> jp.ndarray:
        """Is the reward point outside *this episode's* plate?

        The metric-side counterpart of the ``out_of_bounds`` termination, deliberately
        looser: the single reward point against the bare region, where the termination
        takes a margin and by default waits for EVERY segment. Leaving is not a failure
        (the field decays smoothly off the plate), so this is a diagnostic for how much
        of a run is spent in that weaker field.
        """
        return jp.any(jp.abs(self._body_xy(data)) > info["region"])

    @staticmethod
    def _clamp_to_region(xy: jp.ndarray, info: Mapping[str, Any]) -> jp.ndarray:
        """Project a planar position onto *this episode's* thermal region.

        The identity inside the region; outside, the nearest point of the plate
        rectangle, which is where :meth:`_field_temp` evaluates the plate field.
        """
        return jp.clip(xy, -info["region"], info["region"])

    def _field_temp(
        self,
        field: Mapping[str, Any],
        region: jp.ndarray,
        ambient: jp.ndarray,
        sigma: jp.ndarray,
        xy: jp.ndarray,
    ) -> jp.ndarray:
        """The temperature field, plate plus falloff, at a continuous position ``xy``::

            d     = distance from xy to the plate rectangle  (0 inside it)
            T(xy) = ambient + (T_plate(proj(xy)) - ambient) * exp(-d^2 / (2 sigma^2))

        ``T_plate`` is the current state of ``self._field`` (static or diffusing, noise
        included). Fading the plate's *edge* value means the gradient outside points
        home from every direction while the plate keeps its own range exactly.

        Split out from :meth:`_temperature_at` so ``_init_info`` -- which runs before
        there is an ``info`` to read -- shares this one definition. ``region`` must be
        this episode's, not the static bound.
        """
        proj = jp.clip(xy, -region, region)
        edge_temp = self._field.evaluate(field, proj)
        d2 = jp.sum(jp.square(xy - proj))
        return ambient + (edge_temp - ambient) * jp.exp(-d2 / (2.0 * sigma**2))

    def _temperature_at(self, xy: jp.ndarray, info: Mapping[str, Any]) -> jp.ndarray:
        """This episode's :meth:`_field_temp` at the continuous position ``xy``."""
        return self._field_temp(
            info["field"],
            info["region"],
            info["ambient_temp"],
            info["outside_sigma"],
            xy,
        )

    def _base_temperature_at(self, xy: jp.ndarray, info: Mapping[str, Any]) -> jp.ndarray:
        """:meth:`_temperature_at` on the noiseless initial plate (no noise, no diffusion)."""
        region, ambient = info["region"], info["ambient_temp"]
        proj = jp.clip(xy, -region, region)
        edge_temp = Gradient.evaluate(info["shape_id"], info["temp_field"], proj)
        d2 = jp.sum(jp.square(xy - proj))
        return ambient + (edge_temp - ambient) * jp.exp(
            -d2 / (2.0 * info["outside_sigma"] ** 2)
        )

    def _plate_range(self, field: Mapping[str, Any], region: jp.ndarray) -> jp.ndarray:
        """``(min, max)`` of the plate field, measured on a ``_RANGE_GRID`` node grid."""
        xs, ys = plate_axes(region, _RANGE_GRID, _RANGE_GRID)
        gx, gy = jp.meshgrid(xs, ys)
        temps = jax.vmap(lambda p: self._field.evaluate(field, p))(
            jp.stack([gx.ravel(), gy.ravel()], axis=-1)
        )
        return jp.stack([jp.min(temps), jp.max(temps)])

    def _temp_error(self, data: mjx.Data, info: Mapping[str, Any]) -> jp.ndarray:
        """Absolute temperature error ``|T(body) - setpoint|`` at the reward point."""
        temp = self._temperature_at(self._body_xy(data), info)
        return jp.abs(temp - info["setpoint"])

    def _field_max_error(self, info: Mapping[str, Any]) -> jp.ndarray:
        """Largest ``|T - setpoint|`` reachable anywhere, for this episode's field.

        The plate's measured extremes (``plate_range``) and the off-plate asymptote
        ``|ambient - setpoint|`` bound the error over the whole plane, keeping the
        ``progress`` potential in [0, 1]. Diffusion cannot exceed the initial extremes
        (maximum principle); drifting noise can, hence a margin of 3 x this episode's
        noise std when it drifts (0 when frozen, so frozen episodes match a noise-free
        normalizer). Pin ``progress.max_err`` for a plate-only normalizer.
        """
        s = info["setpoint"]
        lo, hi = info["plate_range"][0], info["plate_range"][1]
        err = jp.max(jp.abs(jp.stack([lo - s, hi - s, info["ambient_temp"] - s])))
        if self._field.drifting:
            std, tau = info["field_noise"][0], info["field_noise"][2]
            err = err + jp.where(tau > 0.0, 3.0 * std, 0.0)
        return err

    def _thermal_stress(self, data: mjx.Data, info: Mapping[str, Any]) -> jp.ndarray:
        """Dimensionless thermal stress at the body: 0 inside the tolerance band.

        A one-sided hinge per side, each normalized by its own tolerance, so 1.0 means
        "one full tolerance beyond the band". Asymmetric by default because heat is the
        noxious side for C. elegans.
        """
        temp = self._temperature_at(self._body_xy(data), info)
        hot = float(self._config.thermal.hot_tol)
        cold = float(self._config.thermal.cold_tol)
        over = jp.maximum(temp - (info["setpoint"] + hot), 0.0) / hot
        under = jp.maximum((info["setpoint"] - cold) - temp, 0.0) / cold
        return over + under

    def _sense_temperature(self, data: mjx.Data, info: Mapping[str, Any]) -> jp.ndarray:
        """The ``(obs_history + 1,)`` temperature readings observed, most recent first.

        Element 0 is the sensor state after RC lag and noise, as it stood ``obs_delay``
        steps ago; element k is that same channel k * ``obs_history_stride`` steps
        further back; with ``obs_hold`` all of them are taken from the last sample on the
        stride grid (``obs_clock`` steps ago). Both knobs are
        offsets into the one ring buffer :meth:`step` writes, which stores readings
        *after* noise, so a remembered sample is what was actually measured -- re-drawing
        noise per read would let the policy average it away over the history.
        """
        del data
        offsets = jp.arange(self._obs_history + 1, dtype=jp.int32) * self._obs_stride
        if self._obs_hold:
            offsets = offsets + info["obs_clock"]  # steps since the last sample
        read_idx = (info["hist_index"] - 1 - self._obs_delay - offsets) % self._buf_len
        return info["temp_history"][read_idx]

    def _record_obs_temp(
        self, data: mjx.Data, info: dict[str, Any], true_temp: jax.Array
    ) -> None:
        """Log the observed vs true sensor temperature (both setpoint-relative) in info.

        ``obs_temp`` is exactly obs element 0 (after lag, delay and noise);
        ``true_temp`` is the instantaneous field temperature at the sensor.
        """
        info["obs_temp"] = self._sense_temperature(data, info)[0] - info["setpoint"]
        info["true_temp"] = true_temp - info["setpoint"]

    def _init_info(self, rng: jax.Array) -> dict[str, Any]:
        """Build the per-episode ``info`` dict (gradient, setpoint, start, buffers, rng).

        The ONE place an episode's randomness is drawn: every knob is sampled here from a
        resolved interval and the field factory is handed concrete numbers, so no helper
        takes a key. Each draw gets its own split, keeping the start independent of the
        plate and the setpoint, and new axes take their keys *after* the existing ones so
        that adding one leaves every earlier stream bit-identical.
        """
        grad_key, stream_key = jax.random.split(rng)
        stream_key, noise_key = jax.random.split(stream_key)
        stream_key, start_key, rot_key = jax.random.split(stream_key, 3)
        stream_key, setpoint_key = jax.random.split(stream_key)
        stream_key, outside_key = jax.random.split(stream_key)
        # Field keys fold in from the episode key so the streams above are unchanged.
        source_key, noise_field_key, field_rng = jax.random.split(
            jax.random.fold_in(rng, 1), 3
        )
        obs_noise_std = self._sample_obs_noise_std(jax.random.fold_in(rng, 2))

        # The plate: one key per parameter, so a deterministic one does not shift the
        # others' draws, plus one for the shape choice.
        grad_keys = jax.random.split(grad_key, len(_GRADIENT_PARAMS) + 1)
        plate = {
            name: sample_interval(self._grad[name], key)
            for name, key in zip(_GRADIENT_PARAMS, grad_keys)
        }
        if self._slope_log:  # same key as the uniform draw it replaces
            lo, hi = self._grad["temp_slope"]
            u = jax.random.uniform(
                grad_keys[_GRADIENT_PARAMS.index("temp_slope")], (),
                minval=np.log(lo), maxval=np.log(hi),
            )
            plate["temp_slope"] = jp.exp(u).astype(jp.float32)
        shape_id = Gradient.sample_shape_id(self._shape_candidates, grad_keys[-1])
        sources = self._sample_sources(source_key)
        params = Gradient.make_gradient(shape_id, sources=sources, **plate)
        region = jp.stack([plate["arena_lx"], plate["arena_ly"]]).astype(jp.float32)

        noise_keys = jax.random.split(noise_field_key, len(_NOISE_PARAMS) + 1)
        noise_draw = {
            name: self._sample_noise_param(name, key)
            for name, key in zip(_NOISE_PARAMS, noise_keys)
        }
        noise_ls = jp.maximum(noise_draw["length_scale"], 1e-6)
        noise_std = noise_draw["std"]
        if self._noise_std_r:  # r -> C on this plate
            noise_std = noise_std * noise_ls * plate["temp_slope"]
        noise_tau = noise_draw["tau"]
        if self._noise_p_frozen >= 1.0:
            noise_tau = jp.zeros((), jp.float32)
        elif self._noise_p_frozen > 0.0:  # fold_in leaves the splits above unchanged
            frozen = (
                jax.random.uniform(jax.random.fold_in(noise_field_key, 1), ())
                < self._noise_p_frozen
            )
            noise_tau = jp.where(frozen, 0.0, noise_tau)
        noise = FieldNoise.sample(
            noise_keys[-1], noise_std, noise_ls, _NOISE_FEATURES, tau=noise_tau
        )
        field = self._field.init(shape_id, params, noise, region)
        plate_range = self._plate_range(field, region)

        # `ambient_drop` is in measured plate spans, so ambient follows THIS episode's
        # field and a randomized range keeps the same relative outside contrast.
        outside_keys = jax.random.split(outside_key, len(_OUTSIDE_PARAMS))
        outside = {
            name: sample_interval(self._outside[name], key)
            for name, key in zip(_OUTSIDE_PARAMS, outside_keys)
        }
        ambient = plate_range[0] - outside["ambient_drop"] * (
            plate_range[1] - plate_range[0]
        )

        setpoint = self._sample_setpoint(setpoint_key, plate_range)
        success_eps = self._episode_eps(plate["temp_slope"])
        if self._obs_noise_in_cm:  # cm-equivalent draw -> degrees on this plate
            obs_noise_std = (obs_noise_std * plate["temp_slope"]).astype(jp.float32)
        if self._min_start_mult > 0.0:
            # Rejection-sample the spawn clear of the target isotherm (see
            # `min_start_error_eps`); splitting `start_key` leaves other streams alone.
            cand_keys = jax.random.split(start_key, _START_CANDIDATES)
            cands = jax.vmap(
                lambda k: self._sample_start(k, region)
            )(cand_keys)
            errs = jp.abs(
                jax.vmap(
                    lambda p: self._field_temp(
                        field, region, ambient, outside["outside_sigma"], p
                    )
                )(cands)
                - setpoint
            )
            ok = errs >= self._min_start_mult * success_eps
            # First qualifying candidate, else the farthest -- the best available rather
            # than a silent violation.
            idx = jp.where(jp.any(ok), jp.argmax(ok), jp.argmax(errs))
            start_xy = cands[idx]
        else:
            start_xy = self._sample_start(start_key, region)
        start_rot = sample_interval(self._init_rot, rot_key)
        return {
            "start_xy": start_xy,
            "start_rot": start_rot,
            "setpoint": setpoint,
            "success_eps": success_eps,  # band half-width in C (see `success`)
            "temp_field": params,  # the noiseless initial shape
            "shape_id": shape_id,
            "field": field,  # live field state, advanced by step()
            "field_rng": field_rng,  # drift stream, separate from obs noise
            "plate_range": plate_range,  # measured (min, max) of the initial field
            # This episode's plate half-extents (Lx, Ly), read by the falloff and the
            # potential's normalizer so both track a randomized extent.
            "region": region,
            # Its falloff: gaussian width in cm, and the temperature it decays to. Stored
            # per episode so `_temperature_at` and rendering see the field the worm did.
            "outside_sigma": outside["outside_sigma"],
            "ambient_temp": ambient.astype(jp.float32),
            "rng": stream_key,  # persistent obs-noise stream
            "noise_key": noise_key,  # refreshed each step
            "obs_noise_std": obs_noise_std,  # this episode's sensor-noise std, in C
            # This episode's field noise: [std C, length_scale cm, tau s (0 = frozen), r].
            "field_noise": jp.stack([
                noise_std, noise_ls, noise_tau,
                noise_std / (noise_ls * plate["temp_slope"]),
            ]).astype(jp.float32),
            # Ring buffer of past readings, shared by the obs delay and history.
            "temp_history": jp.zeros(self._buf_len, dtype=jp.float32),
            # Observed vs true sensor temperature, for logging (see `_record_obs_temp`).
            "obs_temp": jp.asarray(0.0, dtype=jp.float32),
            "true_temp": jp.asarray(0.0, dtype=jp.float32),
            "hist_index": jp.asarray(0, dtype=jp.int32),
            "obs_clock": jp.asarray(0, dtype=jp.int32),  # steps since reset, mod stride
            "sensor_state": jp.asarray(0.0, dtype=jp.float32),  # RC-lag filtered temp
            "prev_err": jp.asarray(0.0, dtype=jp.float32),  # progress-reward baseline
            # Error at the spawn, the reference for `error_reduction/normalized`.
            "start_err": jp.asarray(0.0, dtype=jp.float32),
            # Per-episode normalizer for the progress potential (see _field_max_error).
            "max_err": jp.asarray(0.0, dtype=jp.float32),
            # Accumulated thermal dose, and the run of consecutive in-band steps.
            "dose": jp.asarray(0.0, dtype=jp.float32),
            "in_band_steps": jp.asarray(0, dtype=jp.int32),
            # Success, as a latch plus its RISING EDGE: `reached` is "held the band for
            # `success.hold_steps` at some point", `just_reached` fires on the one step it
            # closes. The edge is what makes a per-episode success FLAG possible under a
            # wrapper that SUMS metrics; a summed latch would read as "steps since first
            # success" instead. Gating on `done` cannot work here -- nothing in the
            # default config terminates, so episodes end on the time limit, which brax's
            # EpisodeWrapper applies *outside* this env, leaving `done` 0 on every step.
            "reached": jp.asarray(False),
            "just_reached": jp.asarray(False),
            # The same pair without the hold: `entered` says the worm found the isotherm,
            # `reached` says it could stay on it, and `entered` moves first in training.
            # NOT seeded from the spawn the way `in_band_steps` is -- the eval wrapper
            # zeroes reset's metrics, so latching there would consume the edge unrecorded.
            "entered": jp.asarray(False),
            "just_entered": jp.asarray(False),
            # State / latch / edge again, for being off the plate. Kept in info rather
            # than recomputed per reader so every consumer tests the boundary at the same
            # point on the same step. `off_plate` IS seeded at reset, being a state
            # rather than an event: a start out in the falloff reads off-plate on frame 0.
            "off_plate": jp.asarray(False),
            "left_plate": jp.asarray(False),
            "just_left_plate": jp.asarray(False),
            # Wall contact, same pattern (all zero when unfenced), plus the force in body
            # weights and the contact count. `wall_onset` fires when contact STARTS, so a
            # sum counts distinct collisions rather than steps spent leaning.
            "touching_wall": jp.asarray(False),
            "wall_force": jp.asarray(0.0, dtype=jp.float32),
            "wall_contacts": jp.asarray(0, dtype=jp.int32),
            "wall_onset": jp.asarray(False),
            "ever_hit_wall": jp.asarray(False),
            "just_hit_wall": jp.asarray(False),
            "prev_action": self.null_action(),
            "action": self.null_action(),
        }

    def _sample_sources(self, key: jax.Array) -> jp.ndarray:
        """``(max_sources, 4)`` gaussian sources; rows past the drawn count get amp 0."""
        n_key, *col_keys = jax.random.split(key, len(SOURCE_PARAMS) + 1)
        k = self._max_sources
        cols = [
            jax.vmap(lambda kk, iv=self._sources[name]: sample_interval(iv, kk))(
                jax.random.split(ck, k)
            )
            for name, ck in zip(SOURCE_PARAMS, col_keys)
        ]
        sources = jp.stack(cols, axis=1).astype(jp.float32)
        n_lo, n_hi = self._n_sources
        n = n_lo if n_lo == n_hi else jax.random.randint(n_key, (), n_lo, n_hi + 1)
        active = jp.arange(k) < n
        return sources.at[:, 3].multiply(active)

    def null_action(self) -> jp.ndarray:
        """Return zero action."""
        return jp.zeros(self.action_size)

    # ------------------------------------------------------------- env interface
    def reset(self, rng: jax.Array) -> mjx_env.State:
        """Sample a gradient and place the worm at this episode's start."""
        info = self._init_info(rng)

        data = mjx.make_data(
            self.mj_model,
            impl=self._config.mujoco_impl,
            naconmax=self._config.naconmax,
            njmax=self._config.njmax,
        )
        # Root z stays 0; the spawn height is the `init_z` frame offset from add_worm.
        # NOTE: _set_root ends in mjx.forward, required either way -- mjx.make_data does
        # not populate xpos/xmat, so every position read below would otherwise be zero.
        data = self._set_root(
            data,
            pos=(info["start_xy"][0], info["start_xy"][1], 0.0),
            rot=info["start_rot"],
        )

        # Prefill the delay/history buffer with the CLEAN starting temperature: the worm
        # opens at rest, so its memory of t < 0 is a flat history, not a stack of noise.
        init_temp = self._temperature_at(self._sensor_xy(data), info)
        info["temp_history"] = jp.full_like(info["temp_history"], init_temp)
        info["sensor_state"] = init_temp
        self._record_obs_temp(data, info, init_temp)
        # Potential normalizer, then the baseline error so the first-step progress reward
        # is exactly 0. Both at the reward point, matching what the terms measure.
        info["max_err"] = self._field_max_error(info)
        info["prev_err"] = self._temp_error(data, info)
        info["start_err"] = info["prev_err"]
        # Seed the in-band counter and the boundary state from the spawn, so frame 0
        # reports where the worm actually is. Their latches are not seeded (see
        # `_init_info`), and this is moot under the default `min_start_error_eps`.
        info["in_band_steps"] = jp.astype(
            info["prev_err"] < info["success_eps"], jp.int32
        )
        info["off_plate"] = self._off_plate(data, info)
        # Wall contact, already resolved by `_set_root`'s forward.
        contacts, force = self._wall_contact_state(data)
        info["wall_contacts"], info["wall_force"] = contacts, force
        info["touching_wall"] = contacts > 0
        self._record_overflow(data, info)

        metrics: dict[str, Any] = {}
        obs = self._get_obs(data, info)
        # Terminations first so the termination_bonus reward can read their flags.
        done = self._is_done(data, info, metrics)
        reward = self._get_reward(data, info, metrics)

        return mjx_env.State(data, obs, reward, jp.astype(done, float), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        """Advance one control step and update the sensor / success / contact state."""
        n_steps = int(self._config.ctrl_dt / self._config.sim_dt)
        info = state.info
        data = self._physics_step(state.data, action, n_steps, info)

        info["prev_action"] = info["action"]
        info["action"] = action

        # Advance the obs-noise rng stream.
        rng, noise_key = jax.random.split(info["rng"])
        info["rng"] = rng
        info["noise_key"] = noise_key

        # The field advances by the same ctrl_dt as the physics, before it is sensed.
        if self._field_is_dynamic:
            field_rng, field_key = jax.random.split(info["field_rng"])
            info["field_rng"] = field_rng
            info["field"] = self._field.advance(info["field"], field_key)

        # RC lag toward the true head temperature, then push this step's reading into the
        # ring buffer. Noise is added on the way IN, so a sample is drawn once and then
        # remembered as measured; `sensor_state` stays clean, since readout error must
        # not feed back into the filter's recursion.
        true_temp = self._temperature_at(self._sensor_xy(data), info)
        if self._rc_lag:
            info["sensor_state"] = info["sensor_state"] + self._rc_coeff * (
                true_temp - info["sensor_state"]
            )
        else:
            info["sensor_state"] = true_temp
        reading = info["sensor_state"]
        if self._obs_noise_on:
            reading = reading + info["obs_noise_std"] * jax.random.normal(
                info["noise_key"], ()
            )
        idx = info["hist_index"]
        info["temp_history"] = info["temp_history"].at[idx].set(reading)
        info["hist_index"] = (idx + 1) % self._buf_len
        info["obs_clock"] = (info["obs_clock"] + 1) % self._obs_stride
        self._record_obs_temp(data, info, true_temp)

        # Interoceptive state, updated before obs/terminations read it. The in-band run
        # resets to 0 the moment the body leaves, so `hold_steps` means *consecutive*.
        info["dose"] = info["dose"] + self._thermal_stress(data, info) * self.ctrl_dt
        in_band = self._temp_error(data, info) < info["success_eps"]
        info["in_band_steps"] = jp.where(in_band, info["in_band_steps"] + 1, 0).astype(
            jp.int32
        )
        was_reached = info["reached"]
        info["reached"] = jp.logical_or(
            was_reached, info["in_band_steps"] >= self._success_hold
        )
        info["just_reached"] = jp.logical_and(
            info["reached"], jp.logical_not(was_reached)
        )
        # The no-hold criterion, read off the counter rather than the local `in_band`, so
        # both flags and the reward test the band through `in_band_steps`.
        was_entered = info["entered"]
        info["entered"] = jp.logical_or(was_entered, info["in_band_steps"] > 0)
        info["just_entered"] = jp.logical_and(
            info["entered"], jp.logical_not(was_entered)
        )
        # And the boundary, latched the same way.
        info["off_plate"] = self._off_plate(data, info)
        was_left = info["left_plate"]
        info["left_plate"] = jp.logical_or(was_left, info["off_plate"])
        info["just_left_plate"] = jp.logical_and(
            info["left_plate"], jp.logical_not(was_left)
        )
        # Wall contact. `wall_onset` tests the previous step, not a latch.
        contacts, force = self._wall_contact_state(data)
        info["wall_contacts"], info["wall_force"] = contacts, force
        was_touching = info["touching_wall"]
        info["touching_wall"] = contacts > 0
        info["wall_onset"] = jp.logical_and(
            info["touching_wall"], jp.logical_not(was_touching)
        )
        was_hit = info["ever_hit_wall"]
        info["ever_hit_wall"] = jp.logical_or(was_hit, info["touching_wall"])
        info["just_hit_wall"] = jp.logical_and(
            info["ever_hit_wall"], jp.logical_not(was_hit)
        )

        obs = self._get_obs(data, info)
        done = self._is_done(data, info, state.metrics)
        reward = self._get_reward(data, info, state.metrics)
        reward = jp.nan_to_num(reward)

        # Advance the progress-reward baseline to this step's error.
        info["prev_err"] = self._temp_error(data, info)

        return state.replace(
            data=data,
            obs=obs,
            info=info,
            reward=reward,
            done=done.astype(float),
        )

    def _get_obs(
        self, data: mjx.Data, info: Mapping[str, Any]
    ) -> collections.OrderedDict:
        """Observation: exteroceptive temperature + interoceptive dose, plus proprioception.

        ``task_obs`` is ``[prev_action, kinematic_sensors, touch_sensors, T_t - setpoint,
        ..., T_{t-obs_history} - setpoint, dose / dose_scale]`` -- the same self-state
        prefix the other walker tasks use, then the thermosensory block newest-first with
        dose last, so an index inside it keeps its meaning as ``obs_history`` changes.
        The dose entry exists only with ``thermal.observe_dose``.

        Temperature is reported *relative to the setpoint*, signed. That matches the
        biology (AFD's threshold is plastic and tracks the cultivation temperature, so
        the animal's representation is already setpoint-referenced) and keeps the
        observation sufficient once the setpoint is randomized, where an absolute reading
        would need a second channel carrying the setpoint. The sign tells the worm which
        side of the isotherm it is on.

        The touch sensors are exteroceptive, hence here rather than in ``proprioception``
        -- on a fenced plate they are the only way the worm knows it hit something --
        and are included whether or not walls exist, since they belong to the body.
        Note the collision *cost* deliberately reads mjx's contact table instead: this is
        the noisy channel the policy feels, not the ground truth it is charged against.

        The dose is hidden state that determines termination once ``thermal_dose`` is
        enabled, so a policy that cannot see it cannot predict the end of an episode.

        ``origin`` (commented out) is the world origin in the root frame, encoding world
        position *and* heading -- allocentric content in egocentric form. Useful for
        testing whether learning is limited by partial observability, but not a signal
        the animal has.
        """
        thermal = self._config.thermal
        dose = (
            [jp.reshape(info["dose"] / float(thermal.dose_scale), (1,))]
            if thermal.observe_dose
            else []
        )
        task_obs = jp.concatenate(
            [
                info["prev_action"],
                self._get_kinematic_sensors(data),
                # Exteroceptive, hence here and not in proprioception.
                self._get_touch_sensors(data),
                # self._get_origin(data),
                self._sense_temperature(data, info) - info["setpoint"],
                *dose,
            ]
        )
        obs = collections.OrderedDict(
            task_obs=task_obs,
            proprioception=self._get_proprioception(data, info, flatten=False),
        )
        if not self._privileged_obs:
            return collections.OrderedDict(state=obs)
        # Critic input = the policy's obs plus privileged extras: a critic on state
        # alone can bias the policy gradient under partial observability.
        privileged = collections.OrderedDict(
            task_obs=jp.concatenate([task_obs, self._privileged_extras(data, info)]),
            proprioception=obs["proprioception"],
        )
        return collections.OrderedDict(state=obs, privileged_state=privileged)

    def _privileged_extras(self, data: mjx.Data, info: Mapping[str, Any]) -> jp.ndarray:
        """Critic-only ``(4,)``: what the reward reads, at the reward point.

        ``[e / max_err, e_plate / max_err, clip(e / success_eps, +/-5), in-band run /
        hold_steps]`` with ``e`` = signed T - setpoint on the live field (noise
        included) and ``e_plate`` on the noiseless plate. The first is the progress
        potential's input, so the value can absorb noise in the reward the actor
        cannot see (the head sits ~half a noise length from the centroid).
        """
        xy = self._body_xy(data)
        e = self._temperature_at(xy, info) - info["setpoint"]
        e_plate = self._base_temperature_at(xy, info) - info["setpoint"]
        hold = jp.minimum(info["in_band_steps"] / self._success_hold, 1.0)
        return jp.stack([
            e / info["max_err"],
            e_plate / info["max_err"],
            jp.clip(e / info["success_eps"], -5.0, 5.0),
            hold,
        ]).astype(jp.float32)

    # ------------------------------------------------------------------ rewards
    @staticmethod
    def _proximity(err, max_err, mode="linear", exp_scale=2.0):
        """Shaping potential in [0, 1]: 1 at the setpoint, 0 at ``max_err``.

        ``linear`` has a constant slope, so guidance is as strong at 5 degrees of error
        as at 0.5; ``gaussian`` is a bump of width ``exp_scale``, kept for ablation.

        NOTE on a radial field ``1 - err/max_err`` is itself gaussian in space and its
        slope does vanish far from the peak -- normalize by ``||grad T||`` here to
        recover uniform spatial guidance before using those.
        """
        if mode == "linear":
            return 1.0 - jp.clip(err / max_err, 0.0, 1.0)
        if mode == "gaussian":
            return jp.exp(-((err / exp_scale) ** 2) / 2)
        raise ValueError(f"Unknown progress mode '{mode}'; expected linear | gaussian.")

    @_registry.reward("progress")
    def _progress_reward(
        self, data, info, metrics, weight, mode="linear", max_err=0.0, exp_scale=2.0
    ) -> float:
        """Potential-based progress toward the target isotherm.

        ``reward = weight * (phi(err_t) - phi(err_{t-1}))``, which telescopes to
        ``phi_final - phi_start`` over any trajectory -- so it cannot be farmed by
        loitering, and ``weight`` bounds the dense channel for a whole episode.

        ``max_err <= 0`` uses this episode's auto normalizer
        (:meth:`_field_max_error`), keeping ``weight`` meaningful as steepness changes.
        Measured at ``config.reward_body``, not the head, whose gait sweep swings its
        temperature ~4x faster than the worm's net progress.
        """
        err = self._temp_error(data, info)
        scale = info["max_err"] if max_err <= 0.0 else jp.asarray(max_err)
        reward = weight * (
            self._proximity(err, scale, mode, exp_scale)
            - self._proximity(info["prev_err"], scale, mode, exp_scale)
        )
        metrics["rewards/progress"] = metrics["rewards/progress/per_step"] = reward
        metrics["magnitudes/temp_error"] = metrics["magnitudes/temp_error/per_step"] = (
            err
        )
        return reward

    @_registry.reward("thermal_stress")
    def _thermal_stress_cost(self, data, info, metrics, weight) -> float:
        """Graded cost for holding the body outside the thermal tolerance band.

        Pushes back toward tolerable temperatures instead of ending the episode at a
        cliff, so the down-gradient excursions real worms make while searching stay
        affordable. The dose it integrates accumulates whatever this weight is.
        """
        stress = self._thermal_stress(data, info)
        cost = -weight * stress
        metrics["costs/thermal_stress"] = metrics["costs/thermal_stress/per_step"] = (
            cost
        )
        metrics["magnitudes/thermal_stress"] = metrics[
            "magnitudes/thermal_stress/per_step"
        ] = stress
        metrics["magnitudes/dose"] = metrics["magnitudes/dose/per_step"] = info["dose"]
        return cost

    @_registry.reward("temperature")
    def _temperature_reward(self, data, info, metrics, weight, exp_scale=2.5) -> float:
        """Gaussian proximity reward on the temperature error (``weight`` at zero error).

        ``reward = weight * exp(-(err / exp_scale)^2 / 2)``, the default dense channel.
        ``exp_scale`` is the width in degrees; keep it near the typical start error so
        the gaussian's steepest region covers the approach (see ``default_config``).

        Being a positive per-step level it is farmable by loitering, which is why the
        success bonus is the per-step ``in_band`` rather than a terminating one; the
        non-farmable alternative is ``progress``. Measured at ``config.reward_body``.
        """
        err = self._temp_error(data, info)
        reward = weight * jp.exp(-((err / exp_scale) ** 2) / 2)
        metrics["rewards/temperature"] = metrics["rewards/temperature/per_step"] = (
            reward
        )
        metrics["magnitudes/temp_error"] = metrics["magnitudes/temp_error/per_step"] = (
            err
        )
        return reward

    @_registry.reward("termination_bonus")
    def _termination_bonus(self, data, info, metrics, bonuses) -> float:
        """Terminal reward (+ve) or penalty (-ve) per termination name in ``bonuses``.

        Reads the flags ``_is_done`` writes, which runs before ``_get_reward`` in both
        reset and step, so each bonus is applied exactly once on its terminating step.
        """
        del data, info
        total = jp.asarray(0.0, dtype=jp.float32)
        for name, bonus in bonuses.items():
            fired = metrics[f"terminations/{name}"]
            contribution = bonus * fired
            total = total + contribution
            metrics[f"rewards/termination_bonus/{name}"] = contribution
        metrics["rewards/termination_bonus"] = metrics[
            "rewards/termination_bonus/per_step"
        ] = total
        return total

    @_registry.reward("in_band")
    def _in_band_bonus(self, data, info, metrics, weight) -> float:
        """Per-step bonus while the reward point is inside the success band.

        Pays ``weight`` on every step with ``|T(body) - setpoint| < info["success_eps"]``,
        with no hold requirement by design: a payout gated on N consecutive steps is
        farmable by leaving and re-entering to re-arm it. ``success.hold_steps`` governs
        the metric and the optional termination only. Reads ``in_band_steps > 0`` rather
        than recomputing the error, so the band paid for is the band scored.

        Also the single place the ``success/*`` metrics are written, so they exist
        whatever the config enables and even at zero weight. Brax's EvalWrapper SUMS
        them over an episode and divides any ``per_step`` name by its length, which is
        what each is shaped for:

        - ``success/in_band``          -> steps spent inside the band this episode
        - ``success/in_band/per_step`` -> the fraction of the episode spent inside it
        - ``success/entered_band``     -> one-shot: this episode ever found the isotherm
        - ``success/reached_setpoint`` -> one-shot: it also held for ``hold_steps``

        The flags bracket the run: `entered` without `reached` is a worm that crosses the
        isotherm and sails past, a tracking problem rather than a navigation one. Both
        are rising edges rather than latches, since a summed latch reads as "steps since
        first success" -- see :meth:`_init_info` on why `done` cannot be used instead.
        """
        del data
        in_band = info["in_band_steps"] > 0
        bonus = weight * jp.astype(in_band, jp.float32)
        metrics["rewards/in_band"] = metrics["rewards/in_band/per_step"] = bonus
        metrics["success/in_band"] = metrics["success/in_band/per_step"] = jp.astype(
            in_band, float
        )
        metrics["success/entered_band"] = jp.astype(info["just_entered"], float)
        metrics["success/reached_setpoint"] = jp.astype(info["just_reached"], float)
        return bonus

    @_registry.reward("wall_collision")
    def _wall_collision_cost(self, data, info, metrics, weight) -> float:
        """Flat per-step cost for being in contact with a wall, blind to how hard.

        Pairs with ``wall_impact``, which prices the same event by force; this is what
        discourages *leaning*, which that one's dead zone makes nearly free.

        Also logs the contact rate (``collisions/*``) and the touch vector's norm and
        peak. Prefer the peak: the norm buries a two-segment spike in 52 baselines.
        """
        touching = jp.astype(info["touching_wall"], jp.float32)
        cost = -weight * touching
        metrics["costs/wall_collision"] = metrics["costs/wall_collision/per_step"] = (
            cost
        )
        metrics["collisions/in_contact"] = metrics["collisions/in_contact/per_step"] = (
            touching
        )
        metrics["collisions/wall_hits"] = metrics["collisions/wall_hits/per_step"] = (
            jp.astype(info["wall_onset"], jp.float32)
        )
        metrics["collisions/ever_hit_wall"] = jp.astype(
            info["just_hit_wall"], jp.float32
        )
        metrics["collisions/wall_contacts"] = metrics[
            "collisions/wall_contacts/per_step"
        ] = jp.astype(info["wall_contacts"], jp.float32)
        touch = self._get_touch_sensors(data)
        metrics["magnitudes/touch"] = metrics["magnitudes/touch/per_step"] = (
            jp.linalg.norm(touch) if touch.size else jp.zeros(())
        )
        metrics["magnitudes/touch_max"] = metrics["magnitudes/touch_max/per_step"] = (
            jp.max(touch) if touch.size else jp.zeros(())
        )
        return cost

    @_registry.reward("wall_impact")
    def _wall_impact_cost(self, data, info, metrics, weight, force_scale=0.05) -> float:
        """Per-step cost for hitting a wall hard, graded by the contact force.

        ``cost = -weight * touching * F^2 / (F^2 + force_scale^2)``, with ``F`` the
        contact normal force in body weights and ``force_scale`` the force scoring 0.5
        (the measured median hit). The Hill squash is quadratic near zero, so a graze
        scores 0.06 where a matched sigmoid would give 0.13, and it bounds the cost at
        ``weight``.
        """
        del data
        f_sq = jp.square(info["wall_force"])
        severity = f_sq / (f_sq + force_scale**2)
        cost = -weight * jp.astype(info["touching_wall"], jp.float32) * severity
        metrics["costs/wall_impact"] = metrics["costs/wall_impact/per_step"] = cost
        metrics["magnitudes/wall_force"] = metrics["magnitudes/wall_force/per_step"] = (
            info["wall_force"]
        )
        metrics["magnitudes/wall_severity"] = metrics[
            "magnitudes/wall_severity/per_step"
        ] = severity
        return cost

    @_registry.reward("control")
    def _control_cost(self, data, info, metrics, weight) -> float:
        """Cost for control effort (action magnitude)."""
        del data
        ctrl_magnitude = jp.sum(jp.square(info["action"]))
        cost = -weight * ctrl_magnitude
        metrics["costs/control"] = metrics["costs/control/per_step"] = cost
        metrics["magnitudes/control"] = metrics["magnitudes/control/per_step"] = (
            ctrl_magnitude
        )
        return cost

    @_registry.reward("control_diff")
    def _control_diff_cost(self, data, info, metrics, weight) -> float:
        """Cost for the change in control between steps, sum((ctrl_t - ctrl_{t-1})^2).

        0 on the first step, whose prev_action is the reset's zero null action (the
        decoder never emits all zeros), so the cost never charges the jump from rest.
        """
        del data
        diff = jp.sum(jp.square(info["action"] - info["prev_action"]))
        diff = jp.where(jp.any(info["prev_action"] != 0), diff, 0.0)
        cost = -weight * diff
        metrics["costs/control_diff"] = metrics["costs/control_diff/per_step"] = cost
        metrics["magnitudes/control_diff"] = metrics[
            "magnitudes/control_diff/per_step"
        ] = diff
        return cost

    @_registry.reward("energy")
    def _energy_cost(self, data, info, metrics, weight, max_value) -> float:
        """Cost for energy consumption (clipped)."""
        del info
        energy = jp.minimum(
            jp.sum(jp.abs(data.qvel) * jp.abs(data.qfrc_actuator)), max_value
        )
        cost = -weight * energy
        metrics["costs/energy"] = metrics["costs/energy/per_step"] = cost
        metrics["magnitudes/energy"] = metrics["magnitudes/energy/per_step"] = energy
        return cost

    @_registry.reward("time")
    def _time_cost(self, data, info, metrics, weight) -> float:
        """Constant per-step cost (temporal pressure to reach the setpoint sooner)."""
        del data, info
        cost = jp.asarray(-weight, dtype=jp.float32)
        metrics["costs/time"] = metrics["costs/time/per_step"] = cost
        return cost

    # ------------------------------------------------------------- terminations
    def _is_done(self, data: mjx.Data, info: Mapping[str, Any], metrics: dict) -> bool:
        """Base terminations, plus the ``region/*`` metrics.

        The base class logs one metric per ENABLED termination, which would make these
        vanish in exactly the configuration that needs them, since ``out_of_bounds`` is
        off by default. No reward reads the boundary either, so they are logged from this
        hook -- the one place that runs on every reset and step regardless of the config.

        They mirror the ``success/*`` set and aggregate the same way:
        ``region/off_plate`` sums to the steps spent off the plate, its ``/per_step``
        form to the fraction of the episode, and ``region/left_plate`` is the one-shot
        "ever left" flag. Read together: ``left_plate`` near 1 with a small
        ``off_plate/per_step`` is a worm that oversteps and comes back, which the
        off-plate gradient is built to allow; both near 1 is a worm living out in the
        falloff, worth knowing before reading its success rate.
        """
        done = super()._is_done(data, info, metrics)
        metrics["region/off_plate"] = metrics["region/off_plate/per_step"] = jp.astype(
            info["off_plate"], float
        )
        metrics["region/left_plate"] = jp.astype(info["just_left_plate"], float)
        # Constant per episode, so the per-step mean is the episode's draw.
        metrics["obs/noise_std/per_step"] = info["obs_noise_std"]
        self._error_reduction_metrics(data, info, metrics)
        self._kinematics_metrics(data, metrics)

        return done

    def _kinematics_metrics(self, data: mjx.Data, metrics: dict) -> None:
        """Log the body's instantaneous velocity, in cm/s (x10 for mm/s).

        - ``kinematics/speed``: |COM velocity| in the plane (subtreelinvel sensor)
        - ``kinematics/forward_velocity``: COM velocity along the tail->head chord,
          + forward, - backward (reversals)

        Instantaneous, so it carries the undulation's within-cycle wobble; the
        ``/per_step`` episode mean is the average speed.
        """
        dim = self.config.dim
        vel = self.subtree_linvel(data)[:dim]
        axis = (
            self._get_body_pos(data, self.body_names[0])
            - self._get_body_pos(data, self.body_names[-1])
        )[:dim]
        axis = axis / (jp.linalg.norm(axis) + 1e-8)
        metrics["kinematics/speed"] = metrics["kinematics/speed/per_step"] = (
            jp.linalg.norm(vel)
        )
        metrics["kinematics/forward_velocity"] = metrics[
            "kinematics/forward_velocity/per_step"
        ] = jp.dot(vel, axis)

    def _error_reduction_metrics(
        self, data: mjx.Data, info: Mapping[str, Any], metrics: dict
    ) -> None:
        """Log this step's drop in ``|T - setpoint|``, raw and as a fraction of the start.

        Written from the ``_is_done`` hook so they exist under every reward config.
        ``prev_err`` still holds the previous step's error here (``step`` advances it
        after the reward), and equals the current error at reset, so the first value is
        0. Under the eval wrapper's sum-over-episode aggregation the per-step drops
        telescope:

        - ``error_reduction/net``                 -> err_start - err_final (degrees)
        - ``error_reduction/net/per_step``        -> mean drop per step
        - ``error_reduction/normalized``          -> (err_start - err_final) / err_start:
          0 is no net progress, 1 is ending exactly on the setpoint, negative is ending
          farther away than it started
        - ``error_reduction/normalized/per_step`` -> mean normalized drop per step
        """
        drop = info["prev_err"] - self._temp_error(data, info)
        normalized = drop / jp.maximum(info["start_err"], _START_ERR_FLOOR)
        metrics["error_reduction/net"] = metrics["error_reduction/net/per_step"] = drop
        metrics["error_reduction/normalized"] = metrics[
            "error_reduction/normalized/per_step"
        ] = normalized

    @_registry.termination("reached_setpoint")
    def _reached_setpoint(self, data, info) -> bool:
        """Success: the body held within ``epsilon`` of the setpoint for ``hold_steps``.

        Requiring a run of steps makes the task isothermal *tracking* rather than
        brushing across the isotherm once; ``hold_steps`` of 0 or 1 reduces to first
        contact. OFF by default -- success is the ``in_band`` reward and the
        ``success/*`` metrics instead. Takes no arguments, reading ``config.success``, so
        it cannot score a different band than the reward pays for.
        """
        del data
        return info["reached"]

    @_registry.termination("thermal_dose")
    def _thermal_dose(self, data, info, max_dose) -> bool:
        """Gave up: accumulated thermal dose exceeded ``max_dose``.

        The worm may go as cold or as hot as it likes, but not for arbitrarily long.
        Off by default.
        """
        del data
        return info["dose"] > max_dose

    @_registry.termination("out_of_bounds")
    def _out_of_bounds(self, data, info, margin, require_all_bodies=True) -> bool:
        """Left the thermal region: outside ``|x| > Lx + margin`` / ``|y| > Ly + margin``.

        OFF by default. The arena is an infinite plane, so this was never a physical edge
        but a cliff at an invisible rectangle; the field now decays off the plate
        (:meth:`_field_temp`), making leaving recoverable. With ``require_all_bodies``
        the episode ends only once EVERY segment is outside, so a head flick across the
        boundary costs nothing; otherwise the reward point alone is tested. The boundary
        is this episode's ``info["region"]``.
        """
        bounds = info["region"] + margin
        if not require_all_bodies:
            return jp.any(jp.abs(self._body_xy(data)) > bounds)
        bodies = self._get_bodies_pos(data, flatten=False)
        xy = jp.stack([p[: self.config.dim] for p in bodies.values()])
        return jp.all(jp.any(jp.abs(xy) > bounds, axis=-1))

    @_registry.termination("nan")
    def _nan_termination(self, data, info) -> bool:
        """NaNs detected in the simulation state."""
        del info
        return jp.any(jp.isnan(data.qpos))

    # ---------------------------------------------------------------- rendering
    def _field_texture(
        self, info, resolution, cells, checker, fine_subdiv, alpha
    ) -> np.ndarray:
        """Bake the thermal field into an ``(N, N, 3)`` uint8 image for the floor.

        Row/column convention, verified rather than assumed (getting it wrong
        mirror-inverts silently): column index increases with world +x and row index with
        world -y, so row 0 is the +y edge, matching ``plt.imshow(origin="upper")``.

        The image composites the arena's own two greys in a coarse checker (so
        ``alpha=0`` is the plain floor), the temperature colour blended over by
        ``alpha``, and a brightness modulation on that checker plus a fainter
        sub-checker. Two scales, because one static texture serves both the whole-plate
        overhead view and a camera zoomed to ~2 mm, where a coarse cell fills the frame.

        It spans :meth:`_field_extent`, the plate *and* its falloff. ``resolution`` and
        ``cells`` are specified against the PLATE and scaled up with that extent here, so
        a texel and a cell keep their size in cm rather than coarsening as the field
        grows.
        """
        plate_lx, plate_ly = self._region_extent()
        lx, ly = self._field_extent()
        scale = max(lx / plate_lx, ly / plate_ly)
        cells = int(round(max(int(cells), 1) * scale))
        n = int(round(int(resolution) * scale))
        xs = np.linspace(-lx, lx, n, endpoint=False) + lx / n
        ys = np.linspace(ly, -ly, n, endpoint=False) - ly / n
        gx, gy = np.meshgrid(xs, ys)  # (n, n): axis 1 -> +x, axis 0 -> -y
        # Through _temperature_at, not Gradient.evaluate, so the texture shows the field
        # the worm senses. This matters once the extent is randomized: the floor is baked
        # at the largest drawable one, and a raw evaluation would paint the band beyond
        # this episode's plate edge with temperatures the worm can never sense.
        temps = np.asarray(
            jax.vmap(lambda p: self._temperature_at(p, info))(
                jp.asarray(np.stack([gx.ravel(), gy.ravel()], axis=-1))
            )
        )
        # Normalize colour over the PLATE only, so the halo's colder-than-cold tail
        # saturates at the blue end instead of compressing the plate into the ramp's top.
        on_plate = (np.abs(gx.ravel()) <= plate_lx) & (np.abs(gy.ravel()) <= plate_ly)
        temp_rgb = self._temperature_colors(
            temps,
            1.0,
            vmin=float(temps[on_plate].min()),
            vmax=float(temps[on_plate].max()),
        )[:, :3].reshape(n, n, 3)

        idx = np.arange(n)
        cell = max(1, n // max(int(cells), 1))
        parity = (idx[:, None] // cell + idx[None, :] // cell) % 2
        base = np.where(
            parity[..., None] == 0,
            np.array([0.1, 0.2, 0.3]),  # arena.xml's grid rgb1 / rgb2
            np.array([0.2, 0.3, 0.4]),
        )
        rgb = (1.0 - alpha) * base + alpha * temp_rgb
        rgb = rgb * (1.0 + checker * (2.0 * parity - 1.0))[..., None]
        if int(fine_subdiv) > 1:
            fine = max(1, cell // int(fine_subdiv))
            fine_parity = (idx[:, None] // fine + idx[None, :] // fine) % 2
            rgb = rgb * (1.0 + (checker / 3.0) * (2.0 * fine_parity - 1.0))[..., None]
        return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)

    def _add_boundary_sites(self, spec, region: np.ndarray) -> int:
        """Dot the plate edge with marker sites, in worm-length units. Returns the count.

        Nothing terminates at the edge any more, but it is still where the gradient stops
        being the plate's and starts being the falloff. Dots rather than a line because
        the spacing is readable: at :data:`_BOUNDARY_SITE_SPACING` worm lengths they
        merge into a line at arena scale and separate into beads (a distance scale) on a
        zoomed camera.

        Added to the render-only spec copy, in their own site group so :meth:`render` can
        toggle them independently, and placed at THIS episode's ``region``.
        """
        lx, ly = float(region[0]), float(region[1])
        spacing = _BOUNDARY_SITE_SPACING * self._worm_length
        n_x = max(int(round(2.0 * lx / spacing)), 1)
        n_y = max(int(round(2.0 * ly / spacing)), 1)
        # Thin both axes by the same factor past the cap, so the spacing stays even.
        total = 2 * (n_x + 1) + 2 * max(n_y - 1, 0)
        if total > _MAX_BOUNDARY_SITES:
            thin = int(np.ceil(total / _MAX_BOUNDARY_SITES))
            n_x, n_y = max(n_x // thin, 1), max(n_y // thin, 1)

        xs = np.linspace(-lx, lx, n_x + 1)
        ys = np.linspace(-ly, ly, n_y + 1)[1:-1]  # corners already placed by xs
        points = (
            [(x, -ly) for x in xs]
            + [(x, ly) for x in xs]
            + [(-lx, y) for y in ys]
            + [(lx, y) for y in ys]
        )
        radius = _BOUNDARY_SITE_RADIUS * spacing
        for i, (x, y) in enumerate(points):
            site = spec.worldbody.add_site()
            site.name = f"plate_edge_{i}"
            site.type = mujoco.mjtGeom.mjGEOM_SPHERE
            site.size = [radius, 0.0, 0.0]
            site.pos = [float(x), float(y), radius]  # resting on the floor
            site.rgba = [1.0, 1.0, 1.0, 0.9]
            site.group = _BOUNDARY_SITE_GROUP
        return len(points)

    def _render_model(self, info, tex_resolution, **texture_kwargs) -> mujoco.MjModel:
        """Compile a *render-only* model: floor shrunk to the field, field baked in.

        Everything happens on a copy of the spec, so rollouts are unaffected. (Shrinking
        a plane is visual-only anyway -- planes are infinite half-spaces for collision --
        but there is no reason to mutate shared state.)

        Colouring the floor geom itself rather than covering it with tile geoms decouples
        texture resolution from per-frame cost: ~0.04 mm per texel at 1024 over a +/-2 cm
        plate, and zero extra geoms per frame.
        """
        spec = self._spec.copy()
        # Sized to the plate PLUS its falloff, and to the same extent the texture is
        # sampled over -- the two must match or the field lands mis-scaled on the floor.
        lx, ly = self._field_extent()
        floor = spec.geom("floor")
        floor.size = [lx, ly, float(floor.size[2])]
        # A fenced plate already has a visible boundary: the wall geoms themselves.
        if not self.has_walls:
            self._add_boundary_sites(spec, np.asarray(info["region"], dtype=float))

        # Dimensions come from the image, not `tex_resolution`: `_field_texture` scales
        # it up to cover the falloff, so only the image knows how big it ended up.
        image = self._field_texture(info, tex_resolution, **texture_kwargs)
        texture = spec.add_texture()
        texture.name = _FIELD_MATERIAL
        texture.type = mujoco.mjtTexture.mjTEXTURE_2D
        texture.width = texture.height = int(image.shape[0])
        texture.nchannel = 3
        texture.data = image.reshape(-1).tobytes()

        material = spec.add_material()
        material.name = _FIELD_MATERIAL
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = _FIELD_MATERIAL
        # texrepeat 1 with texuniform off maps exactly one copy across the plane, so
        # texel (0, 0) lands on the (-x, +y) corner of the plate. Verified, not assumed.
        material.texrepeat = [1, 1]
        material.texuniform = False
        # Kill the specular highlight: on a flat plate it renders as a bright radial
        # hotspot that reads as part of the temperature field.
        material.specular = 0.0
        material.shininess = 0.0
        material.reflectance = 0.0
        floor.material = _FIELD_MATERIAL

        model = spec.compile()
        # Pull the near clipping plane in, or it lands *in* the scene on the zoomed worm
        # cameras and slices away the floor and the near half of every marker. Nothing
        # here is thicker than a worm, so 100x closer costs no visible depth precision.
        model.vis.map.znear = _RENDER_ZNEAR_FRACTION
        return model

    @staticmethod
    def _temperature_colors(
        temps: np.ndarray,
        alpha: float,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> np.ndarray:
        """Map temperatures to a saturated blue->red RGBA (in [0, 1]).

        Normalized over ``temps``, or over ``vmin``/``vmax`` when given -- pass the
        plate's own range so the off-plate falloff saturates rather than compressing it.
        The ramp is steep about the midpoint, giving cold and warm halves with a thin
        transition instead of a washed-out middle. Dependency-free, so rendering never
        fails on a missing colormap.
        """
        t = np.asarray(temps, dtype=np.float64)
        tmin = float(t.min()) if vmin is None else float(vmin)
        tmax = float(t.max()) if vmax is None else float(vmax)
        tn = np.clip((t - tmin) / (tmax - tmin + 1e-8), 0.0, 1.0)
        cold = np.array([40.0, 90.0, 215.0])  # saturated blue
        warm = np.array([215.0, 45.0, 55.0])  # saturated red
        # steep ramp: pure blue below ~0.44, pure red above ~0.56, thin blend between.
        frac = np.clip((tn - 0.5) / 0.12 + 0.5, 0.0, 1.0)[..., None]
        rgb = (cold + (warm - cold) * frac) / 255.0
        rgba = np.concatenate([rgb, np.full((rgb.shape[0], 1), alpha)], axis=-1)
        return rgba.astype(np.float32)

    def _overlay_text(self, frame: np.ndarray, lines: Sequence[str]) -> np.ndarray:
        """Draw a translucent dark panel with crisp white text (top-left corner).

        Uses cv2 if available, else Pillow; if neither is installed, warns once and
        returns the frame unchanged so rendering never hard-fails on annotations.
        """
        try:
            import cv2

            fs, th, line_h = 0.55, 1, 22
            widths = [
                cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][0]
                for l in lines
            ]
            panel_w = min(frame.shape[1], max(widths) + 16)
            panel_h = 12 + line_h * len(lines)
            panel = frame.copy()
            cv2.rectangle(panel, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
            frame = cv2.addWeighted(panel, 0.5, frame, 0.5, 0)
            for j, line in enumerate(lines):
                cv2.putText(
                    frame,
                    line,
                    (8, 24 + j * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    fs,
                    (255, 255, 255),
                    th,
                    cv2.LINE_AA,
                )
            return frame
        except ImportError:
            pass
        try:
            from PIL import Image, ImageDraw

            img = Image.fromarray(frame).convert("RGB")
            draw = ImageDraw.Draw(img, "RGBA")
            line_h = 16
            draw.rectangle([0, 0, 210, 6 + line_h * len(lines)], fill=(0, 0, 0, 140))
            for j, line in enumerate(lines):
                draw.text((6, 3 + j * line_h), line, fill=(255, 255, 255))
            return np.asarray(img)
        except ImportError:
            if not getattr(self, "_warned_no_text", False):
                warnings.warn("Neither cv2 nor PIL available; skipping annotations.")
                self._warned_no_text = True
            return frame

    def _resolve_camera(self, camera, arena_lx: float, arena_ly: float):
        """Resolve a camera spec to ``(camera_arg, is_overhead)``.

        ``None`` / ``"overhead"`` builds a free top-down camera framing the whole arena,
        where the worm is drawn as a marker; anything else is a named camera, treated as
        a zoomed view where the marker is omitted so the gait is visible.
        """
        if camera is None or camera == "overhead":
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [0.0, 0.0, 0.0]
            cam.distance = 2.9 * max(arena_lx, arena_ly)
            cam.azimuth = 90.0
            cam.elevation = -90.0
            return cam, True
        return camera, False

    def render(
        self,
        trajectory: Sequence[mjx_env.State],
        height: int = 480,
        width: int = 640,
        camera: str | int | Sequence | None = None,
        scene_option: Optional["mujoco.MjvOption"] = None,
        annotate: bool = True,
        overlay_gradient: bool = True,
        grid_resolution: int = 48,
        overlay_alpha: float = 0.85,
        grid_checker: float = 0.18,
        tex_resolution: int = 1024,
        fine_subdiv: int = 4,
        show_markers: bool = True,
        show_boundary: bool = True,
        fps: float | None = None,
        vid_path: str | None = None,
    ) -> list[np.ndarray]:
        """Render a rollout with the thermal gradient painted onto the floor.

        The field is baked into a texture on the floor geom (blue = cold, red = warm)
        rather than drawn as tile geoms, so the plate is coloured *and* keeps a real
        checker at a resolution independent of per-frame cost. A green marker sits on the
        target level set and a black one on the worm, which is otherwise sub-pixel at
        arena scale, and white beads mark the plate edge.

        Uses a private copy of the spec (see :meth:`_render_model`) with the floor shrunk
        to the plate plus its falloff, so a worm that leaves is still drawn over the field
        it senses; beyond that the field is flat at ambient.

        Args:
            trajectory: Single-environment states, one per control step. The gradient is
                read from ``trajectory[0].info`` and assumed constant.
            height, width: Frame size in pixels, per camera.
            camera: Camera name/id, or a list of them tiled horizontally (e.g.
                ``["overhead", "track-worm"]`` for arena + gait). See
                :meth:`_resolve_camera`.
            scene_option: Optional MjvOption, overriding the per-view site visibility.
            annotate: Caption each frame with step, per-step and cumulative reward,
                ``current_temp / setpoint`` and any terminations that fired.
            overlay_gradient: Paint the field onto the floor; False uses the env's own
                model as-is (full-size checkered arena).
            grid_resolution: Coarse checker cells across the PLATE. 48 over a +/-2 cm
                plate is a ~0.8 mm cell, about one worm length. Free per frame.
            overlay_alpha: Blend of temperature colour over the arena's checker greys.
            grid_checker: Checker contrast, as a fraction of the cell colour (0 off).
            tex_resolution: Texels across the PLATE; 1024 over +/-2 cm is ~0.04 mm each.
                Like ``grid_resolution``, the image grows past this to cover the falloff
                at the same density.
            fine_subdiv: Sub-checker subdivisions per coarse cell, at a third of the
                contrast (0 or 1 off) -- landmarks for a zoomed tracking camera.
            show_markers: Draw the worm and setpoint markers.
            show_boundary: Draw the plate-edge beads. Separate from ``show_markers``
                because a zoomed view wants the edge but not the marker over the body.
                Needs ``overlay_gradient``; ignored on a fenced plate, whose walls are
                real geometry.
            fps: Video frame rate (defaults to ``1 / ctrl_dt``).
            vid_path: If given, also write the frames to this path.

        Returns:
            List of rendered RGB frames (HxWx3 uint8).
        """
        if len(trajectory) == 0:
            return []

        # Episode-constant gradient params (from the first state).
        info0 = trajectory[0].info
        setpoint = float(np.asarray(info0["setpoint"]))
        setpoint_loc = self._episode_target_xy(info0)

        # Frame the field -- plate plus falloff -- not the (much larger) arena plane.
        arena_lx, arena_ly = self._field_extent()

        if overlay_gradient:
            mj_model = self._render_model(
                info0,
                tex_resolution,
                cells=grid_resolution,
                checker=grid_checker,
                fine_subdiv=fine_subdiv,
                alpha=overlay_alpha,
            )
        else:
            mj_model = self.mj_model
        mj_model.vis.global_.offwidth = max(int(mj_model.vis.global_.offwidth), width)
        mj_model.vis.global_.offheight = max(
            int(mj_model.vis.global_.offheight), height
        )
        mj_data = mujoco.MjData(mj_model)
        # Head body: the temperature annotation reflects what the worm senses there.
        head_bid = mj_model.body(f"{self._config.sensor_body}{self.suffix}").id

        renderer = mujoco.Renderer(mj_model, height=height, width=width, max_geom=2000)

        cam_specs = list(camera) if isinstance(camera, (list, tuple)) else [camera]
        resolved_cams = [self._resolve_camera(c, arena_lx, arena_ly) for c in cam_specs]

        def field_temp(xy: np.ndarray, info: Mapping[str, Any]) -> float:
            """Sensed temperature (plate plus falloff, as the env reads it)."""
            return float(self._temperature_at(jp.asarray(xy), info))

        term_names = list(self.config.termination_criteria.keys())
        frames: list[np.ndarray] = []
        cumulative = 0.0
        extent = min(arena_lx, arena_ly)
        # This episode's plate, for the overhead boundary outline (the beads on the model
        # already sit at it).
        plate_lx, plate_ly = (float(v) for v in np.asarray(info0["region"]))
        for i, state in enumerate(trajectory):
            mj_data.qpos = np.asarray(state.data.qpos)
            mujoco.mj_forward(mj_model, mj_data)
            head_x = float(mj_data.xpos[head_bid][0])
            head_y = float(mj_data.xpos[head_bid][1])

            views = []
            for cam, is_overhead in resolved_cams:
                # Overhead shows the worm marker; the zoomed gait view hides it so the
                # body is unobstructed. The edge beads show on both -- the crossing is
                # what they are for. A user scene_option wins.
                if scene_option is not None:
                    view_opt = scene_option
                else:
                    view_opt = mujoco.MjvOption()
                    show_site = show_markers and is_overhead
                    view_opt.sitegroup[:] = 0
                    view_opt.sitegroup[_WORM_SITE_GROUP] = 1 if show_site else 0
                    view_opt.sitegroup[_BOUNDARY_SITE_GROUP] = 1 if show_boundary else 0
                renderer.update_scene(mj_data, camera=cam, scene_option=view_opt)
                scene = renderer.scene

                # setpoint marker (green, semi-transparent) on the overhead view only.
                if show_markers and is_overhead and scene.ngeom < scene.maxgeom:
                    mujoco.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.06 * extent, 0.0, 0.0]),
                        np.array([setpoint_loc[0], setpoint_loc[1], 0.03]),
                        np.eye(3).flatten(),
                        np.array([0.1, 0.9, 0.2, 0.55], dtype=np.float32),
                    )
                    scene.ngeom += 1

                # Overhead draws the plate edge as four thin bars instead: the beads are
                # sized to the worm and land sub-pixel at arena scale. Thickness scales
                # with the framed extent, so it stays a hairline at any plate size.
                if show_boundary and is_overhead and not self.has_walls:
                    thick = 0.01 * extent
                    bars = (
                        ((plate_lx + thick, thick, thick), (0.0, -plate_ly)),
                        ((plate_lx + thick, thick, thick), (0.0, plate_ly)),
                        ((thick, plate_ly + thick, thick), (-plate_lx, 0.0)),
                        ((thick, plate_ly + thick, thick), (plate_lx, 0.0)),
                    )
                    for size, (bx, by) in bars:
                        if scene.ngeom >= scene.maxgeom:
                            break
                        mujoco.mjv_initGeom(
                            scene.geoms[scene.ngeom],
                            mujoco.mjtGeom.mjGEOM_BOX,
                            np.array(size),
                            np.array([bx, by, thick]),
                            np.eye(3).flatten(),
                            np.array([1.0, 1.0, 1.0, 0.85], dtype=np.float32),
                        )
                        scene.ngeom += 1

                views.append(np.ascontiguousarray(renderer.render()))

            frame = views[0] if len(views) == 1 else np.concatenate(views, axis=1)
            cumulative += float(state.reward)

            if annotate:
                temp = field_temp(np.array([head_x, head_y]), state.info)
                fired = [
                    n
                    for n in term_names
                    if float(np.asarray(state.metrics.get(f"terminations/{n}", 0.0)))
                    > 0
                ]
                lines = [
                    f"step: {i}",
                    f"reward: {float(state.reward):+.3f}",
                    f"cum reward: {cumulative:+.2f}",
                    f"T/set: {temp:.2f} / {setpoint:.2f}",
                    f"term: {', '.join(fired) if fired else '-'}",
                ]
                frame = self._overlay_text(frame, lines)

            frames.append(frame)

        renderer.close()

        if vid_path is not None:
            import imageio

            if fps is None:
                fps = int(round(1.0 / self.ctrl_dt))
            with imageio.get_writer(vid_path, fps=fps) as writer:
                for frame in frames:
                    writer.append_data(frame)

        return frames

    def render_combined(
        self,
        trajectory: Sequence[mjx_env.State],
        height: int = 480,
        traj_width: int = 560,
        gait_width: int = 480,
        gait_camera: str | int = "track-worm",
        gait_overlay: bool = True,
        gait_grid_resolution: int = 48,
        fps: float | None = None,
        vid_path: str | None = None,
    ) -> list[np.ndarray]:
        """Side-by-side: matplotlib trajectory (left) + MuJoCo gait view (right).

        Left is the CPU field/trajectory view (:meth:`plot_trajectory`); right is a
        camera view of the worm body (needs GL/EGL).

        Args:
            trajectory: Sequence of single-environment states.
            height: Frame height (both panels).
            traj_width, gait_width: Per-panel widths.
            gait_camera: Camera for the gait panel, e.g. ``"top-worm"`` for the body wave
                or ``"track-worm"`` for a profile.
            gait_overlay: Draw the gradient on the gait panel's floor too -- on a
                *tracking* camera, where the worm stays centred, it is what makes the
                motion legible.
            gait_grid_resolution: Checker cells per axis for that overlay. The gait
                camera is zoomed to ~mm, so the default 48 shows only ~3 cells across the
                panel; raise it for a finer reference grid.
            fps: Video frame rate (defaults to ``1 / ctrl_dt``).
            vid_path: If given, also write the composed frames to this path.

        Returns:
            List of composed RGB frames (height x (traj_width + gait_width) x 3).
        """
        traj_frames = self.plot_trajectory(
            trajectory, height=height, width=traj_width, annotate=True
        )
        gait_frames = self.render(
            trajectory,
            height=height,
            width=gait_width,
            camera=gait_camera,
            overlay_gradient=gait_overlay,
            grid_resolution=gait_grid_resolution,
            annotate=False,
            show_markers=False,
        )
        combined = [
            np.concatenate([t, g], axis=1) for t, g in zip(traj_frames, gait_frames)
        ]

        if vid_path is not None:
            import imageio

            if fps is None:
                fps = int(round(1.0 / self.ctrl_dt))
            with imageio.get_writer(vid_path, fps=fps) as writer:
                for frame in combined:
                    writer.append_data(frame)

        return combined

    def plot_trajectory(
        self,
        trajectory: Sequence[mjx_env.State],
        height: int = 480,
        width: int = 560,
        show_trail: bool = True,
        point_size: float = 5.0,
        annotate: bool = True,
        fps: float | None = None,
        vid_path: str | None = None,
        frame_indices: Sequence[int] | None = None,
        legend: bool = True,
    ) -> list[np.ndarray]:
        """Top-down matplotlib view of the worm's path over the thermal field (CPU only).

        Draws the plate (plus whatever surround the head's path reaches) coloured relative to the setpoint
        (blue colder, red warmer), the worm's head as a point plus its trail, the
        iso-``setpoint`` contour (the goal), the plate edge / walls, cm axes, a colorbar
        and a legend below the axes. Needs no
        MuJoCo/GL and does not show the body/gait -- use :meth:`render` with a camera
        like ``"top-worm"`` for that.

        Args:
            trajectory: Sequence of single-environment states.
            height, width: Frame size in pixels.
            show_trail: Draw the path travelled so far.
            point_size: Worm marker size (small -> a point).
            annotate: Title each frame with step / T / reward / terminations.
            fps: Video frame rate (defaults to ``1 / ctrl_dt``).
            vid_path: If given, also write the frames to this path.
            frame_indices: Draw only these steps (trail and cumulative reward still
                use the whole trajectory); ``None`` draws every step.
            legend: Key the field colours and overlays below the axes.

        Returns:
            List of rendered RGB frames (HxWx3 uint8).
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        if len(trajectory) == 0:
            return []

        info0 = trajectory[0].info
        setpoint = float(np.asarray(info0["setpoint"]))
        # Frame this EPISODE's plate, grown to hold the head's whole path if it leaves
        # (fixed over frames), plus a sliver so edge lines are not clipped.
        region = np.asarray(info0["region"], dtype=np.float32)
        plate_lx, plate_ly = float(region[0]), float(region[1])
        # The head's path: it is what reads the gradient, and it shows the gait's sweep.
        head_bid = self.mj_model.body(f"{self._config.sensor_body}{self.suffix}").id
        wpos = np.array([np.asarray(s.data.xpos)[head_bid, :2] for s in trajectory])
        pad = 0.03 * max(plate_lx, plate_ly)
        x0, x1 = min(-plate_lx, wpos[:, 0].min()) - pad, max(plate_lx, wpos[:, 0].max()) + pad
        y0, y1 = min(-plate_ly, wpos[:, 1].min()) - pad, max(plate_ly, wpos[:, 1].max()) + pad

        # Smooth field for imshow / contour; display only.
        n = 200
        cgx, cgy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
        cpts = jp.asarray(np.stack([cgx.ravel(), cgy.ravel()], axis=-1))
        field_of = jax.jit(
            lambda info: jax.vmap(lambda p: self._temperature_at(p, info))(cpts)
        )
        field = np.asarray(field_of(info0)).reshape(n, n)
        # A diffusing / drifting field is redrawn per frame on frame 0's colour scale.
        dynamic = self._field_is_dynamic
        # Colour-scale on the plate's own range (the contour still covers the full
        # field), so the falloff's cold tail saturates instead of squeezing the colorbar.
        on_plate = (np.abs(cgx) <= plate_lx) & (np.abs(cgy) <= plate_ly)
        fvmin, fvmax = float(field[on_plate].min()), float(field[on_plate].max())
        # Centre the diverging map on the setpoint: blue = colder than it, red = warmer,
        # the purple seam = the goal isotherm. Kept strictly around the setpoint even if
        # the plate never reaches it (TwoSlopeNorm needs vmin < vcenter < vmax).
        pad = 1e-3 * max(fvmax - fvmin, 1.0)
        norm = TwoSlopeNorm(
            vcenter=setpoint,
            vmin=min(fvmin, setpoint - pad),
            vmax=max(fvmax, setpoint + pad),
        )

        cmap = LinearSegmentedColormap.from_list(
            "thermo",
            [
                (0.0, "#285fd7"),
                (0.42, "#3a66d2"),
                (0.5, "#8a4f9e"),
                (0.58, "#d24a52"),
                (1.0, "#d72d37"),
            ],
        )

        # Legend, built once. Overlay entries mirror the artists drawn below.
        cold, warm = "#285fd7", "#d72d37"
        legend_handles = [
            Patch(facecolor=cold, edgecolor="white", label="colder than setpoint"),
            Patch(facecolor=warm, edgecolor="white", label="warmer than setpoint"),
            Line2D([], [], color="lime", linestyle="--", linewidth=1.2,
                   label=f"goal: T = setpoint ({setpoint:.2f} C)"),
        ]
        if self.has_walls:
            wall_lx, wall_ly = self._wall_extent()
            if np.allclose([wall_lx, wall_ly], [plate_lx, plate_ly], atol=1e-3):
                legend_handles.append(
                    Line2D([], [], color="white", linewidth=2.0, label="plate edge = walls")
                )
            else:
                legend_handles += [
                    Line2D([], [], color="white", linewidth=0.8, alpha=0.6, label="plate edge"),
                    Line2D([], [], color="white", linewidth=2.0, label="walls"),
                ]
        else:
            legend_handles.append(
                Line2D([], [], color="white", linewidth=0.8, alpha=0.6,
                       label="plate edge")
            )
        if show_trail:
            legend_handles.append(
                Line2D([], [], color="black", linestyle="--", linewidth=1.2, alpha=0.7,
                       label="head path")
            )
        legend_handles.append(
            Line2D([], [], color="black", marker="o", linestyle="none",
                   markersize=point_size, label="head (temperature sensor)")
        )

        term_names = list(self.config.termination_criteria.keys())
        dpi = 100
        frames: list[np.ndarray] = []
        cumulative = 0.0
        keep = None if frame_indices is None else set(int(k) for k in frame_indices)
        for i, state in enumerate(trajectory):
            cumulative += float(state.reward)
            if keep is not None and i not in keep:
                continue
            if dynamic and i > 0:
                field = np.asarray(field_of(state.info)).reshape(n, n)
            fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
            ax = fig.add_subplot(111)
            im = ax.imshow(
                field,
                origin="lower",
                extent=[x0, x1, y0, y1],
                cmap=cmap,
                norm=norm,
                aspect="equal",
            )
            ax.contour(
                cgx,
                cgy,
                field,
                levels=[setpoint],
                colors="lime",
                linewidths=1.2,
                linestyles="--",
            )
            # The plate edge: where the gradient stops being the plate's and starts
            # being the falloff. Not a boundary -- nothing terminates there.
            ax.add_patch(
                plt.Rectangle(
                    (-plate_lx, -plate_ly),
                    2 * plate_lx,
                    2 * plate_ly,
                    fill=False,
                    edgecolor="white",
                    linewidth=0.8,
                    alpha=0.6,
                )
            )
            # The walls, drawn explicitly since this view has no geometry of its own.
            # They coincide with the plate edge unless the extent is randomized.
            if self.has_walls:
                wall_lx, wall_ly = self._wall_extent()
                ax.add_patch(
                    plt.Rectangle(
                        (-wall_lx, -wall_ly),
                        2 * wall_lx,
                        2 * wall_ly,
                        fill=False,
                        edgecolor="white",
                        linewidth=2.0,
                        alpha=0.95,
                    )
                )
            if show_trail and i > 0:
                ax.plot(
                    wpos[: i + 1, 0],
                    wpos[: i + 1, 1],
                    "--",
                    color="black",
                    lw=1.2,
                    alpha=0.7,
                )
            ax.plot(wpos[i, 0], wpos[i, 1], "o", color="black", markersize=point_size)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_xlabel("x (cm)")
            ax.set_ylabel("y (cm)")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="temperature (C)")
            cbar.ax.axhline(setpoint, color="lime", linestyle="--", linewidth=1.2)
            if legend:
                leg = ax.legend(
                    handles=legend_handles,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.13),  # below the x label, outside the plate
                    ncol=3,
                    fontsize=6.5,
                    facecolor="#808080",  # mid grey: both swatches, lime, white and black show
                    edgecolor="white",
                    framealpha=0.9,
                    labelcolor="white",
                    handlelength=2.2,
                )
                leg.set_zorder(10)
            if annotate:
                temp = float(self._temperature_at(jp.asarray(wpos[i]), state.info))
                fired = [
                    nm
                    for nm in term_names
                    if float(np.asarray(state.metrics.get(f"terminations/{nm}", 0.0)))
                    > 0
                ]
                ax.set_title(
                    f"step {i}   T={temp:.2f}/{setpoint:.2f}   "
                    f"r={float(state.reward):+.3f}  cum={cumulative:+.2f}   "
                    f"[{', '.join(fired) if fired else '-'}]",
                    fontsize=8,
                )
            fig.tight_layout()
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            frame = np.asarray(canvas.buffer_rgba())[..., :3].copy()
            frames.append(frame)
            plt.close(fig)

        if vid_path is not None:
            import imageio

            if fps is None:
                fps = int(round(1.0 / self.ctrl_dt))
            with imageio.get_writer(vid_path, fps=fps) as writer:
                for frame in frames:
                    writer.append_data(frame)

        return frames

    def rollout_visualizations(
        self,
        trajectory: Sequence[mjx_env.State],
        max_frames: int = 100,
        fps: float = 10.0,
    ) -> dict[str, tuple[list[np.ndarray], float]]:
        """Task-specific rollout plots for a trainer to log: ``{name: (frames, fps)}``.

        A generic hook: trainers call it if the env has it, knowing nothing of the task.
        A static field gets one still of the whole path (fps unused); a diffusing or
        drifting field gets a video subsampled to at most ``max_frames``, last step
        always included.
        """
        n = len(trajectory)
        if n == 0:
            return {}
        if not self._field_is_dynamic:
            still = self.plot_trajectory(trajectory, frame_indices=[n - 1])
            return {"thermal_trajectory": (still, fps)}
        stride = max(1, -(-n // max_frames))  # ceil(n / max_frames)
        idx = list(range(0, n, stride))
        if idx[-1] != n - 1:
            idx.append(n - 1)
        frames = self.plot_trajectory(trajectory, frame_indices=idx)
        return {"thermal_trajectory": (frames, fps)}

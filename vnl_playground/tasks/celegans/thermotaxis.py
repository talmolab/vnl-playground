"""Thermotaxis task for virtual C. elegans.

A thermal gradient (see :mod:`vnl_playground.tasks.celegans.gradients`) is laid over a
*subregion* of the standard (infinite-plane) arena floor -- think of a temperature-
controlled plate sitting on a much larger table. The worm senses only the local
temperature and must locomote to the location whose temperature matches a target
``setpoint`` (biologically, its preferred cultivation temperature).

Reward is a per-step gaussian proximity on the temperature error
``|T(worm) - setpoint|`` plus a per-step bonus for sitting on the setpoint; a
potential-based *progress* term and optional thermal-stress/control/energy costs are
available. Nothing geometric ends an episode: ``nan`` is the only termination on by
default, so the fixed ``episode_length`` step budget the training harness enforces is
what ends a run. Leaving the plate is a *reversible* mistake rather than a terminal
one, which is what the field outside the plate is built to make true.

Outside the plate the field is neither cut off nor held flat: the plate's temperature
*anomaly* decays as an isotropic gaussian of width ``outside_sigma`` toward an ambient
temperature ``ambient_drop`` plate-spans below ``min_temp``. An escaped worm therefore
still reads a gradient pointing back at the plate, falling off equally in every
direction -- no escape direction pays, and there is no flat dead zone until several
sigma out. Two consequences worth knowing. The target level set ``T = setpoint``
continues off the plate wherever it meets the edge -- not an exploit but what *any*
continuous extension of the field does, since the isotherm cannot stop at a boundary
that is no longer there; ``outside_sigma`` sets how far that halo reaches (~0.57 cm past
the hot edge on the defaults). And the temperature is continuous but not smooth across
the edge: the gaussian's slope vanishes at zero distance, so the return gradient starts
at nothing right at the boundary, peaks one sigma out and dies by three. The worm
therefore senses no jump crossing the edge, but a moment of flatness before the field
starts pulling it back.

Two asymmetries are deliberate. The agent *senses* temperature at the head, as the
animal does, but the reward and the success test are evaluated at the body centroid --
the head's gait sweep moves its temperature several times faster than the worm's net
progress, so head-scored shaping is mostly undulation noise and lets a nose flick count
as reaching the goal. And thermal *dose* (stress integrated over time) is always
accumulated and observed, but by default costs nothing and ends nothing.

The arena is the shared :data:`consts.ARENA_XML_PATH` plane, so contact geometry,
resting height and every proprioceptive input are identical to the other C. elegans
tasks; the worm cannot fall off. With nothing terminating on the plate edge either,
the "region" is now a purely *thermal* construct -- the rectangle the gradient is
pinned to ``[min_temp, max_temp]`` over -- rather than a boundary.

Optionally the plate edge is a real boundary: ``walls.enabled`` fences it with four
boxes the worm collides with, feels through its touch sensors, and can be charged for
by the ``wall_collision`` / ``wall_impact`` costs. Off by default -- it is a different
problem, since the field outside the plate and the "leaving is recoverable" premise
above both become unreachable. The touch sensors are always observed; they are part of
the body, not the arena.

The plate and the worm are configured separately, and the goal falls out of the two.
The plate parameters describe its *physics* only -- temperature range, extent,
shape and (for radial shapes) heat-source location -- while ``setpoint`` is a property
of the *worm*, its preferred cultivation temperature. The target is then the level set
``T = setpoint``, derived from the field rather than configured: an isotherm line on a
linear plate, a ring around the source on a gaussian one. So raising the setpoint on a
left->right plate moves the goal to the right, and there is no separate "goal location"
knob that could contradict the field.

Defaults are deterministic: a fixed start at the origin facing +x, a fixed setpoint, and
a linear left->right gradient the worm traverses. Per-episode randomization is opt-in and
driven entirely by the key passed to ``reset``, so it works under vmap.

One convention covers all of it, with no exceptions: **a scalar in the config is always
deterministic, and anything randomizable is a ``{"low", "high"}`` interval** -- uniform
per episode, with ``low == high`` the deterministic case (which consumes no randomness
and compiles to a constant). The knobs sit flat next to each other, the worm's and the
plate's alike: the planar start is one interval per axis (``init_x`` / ``init_y``), the
heading one more in radians (``init_rot``), the worm's setpoint one more in degrees
(``setpoint``), and the plate contributes ``min_temp`` / ``max_temp``, ``arena_lx`` /
``arena_ly``, ``source_x`` / ``source_y``, ``source_sigma`` and the two knobs of the
outside falloff, ``outside_sigma`` / ``ambient_drop``. Coordinates are two
named intervals rather than an ``(x, y)`` pair precisely so the rule stays exact -- a
bare ``(2.0, 2.0)`` could be read as either a point or a pair of bounds. The one
differently-shaped knob is ``gradient_type``, a discrete choice, which is always a
string: ``"linear"``, a comma-separated ``"linear,gaussian"`` to randomize the field
shape per episode, or ``"random"`` for every implemented type.

All of it is drawn in one place: :meth:`Thermotaxis._init_info`, called from ``reset``,
samples every interval and hands :func:`Gradient.make_gradient` concrete numbers. The
field factory does no sampling of its own, so there is exactly one sampler per episode
and the gradient module stays a pure parameters-to-field mapping.
"""

import collections
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from vnl_playground.tasks.celegans import base as celegans_base
from vnl_playground.tasks.celegans import consts
from vnl_playground.tasks.celegans.gradients import Gradient
from vnl_playground.tasks.reward_registry import RewardRegistry
from vnl_playground.tasks.utils import (
    resolve_interval,
    sample_interval,
    sample_intervals,
)

_registry = RewardRegistry()

# Name of the texture + material the renderer bakes the thermal field into.
_FIELD_MATERIAL = "thermal_field"

# How far past the plate every view extends, in `outside_sigma` widths. The field is
# ~flat at ambient beyond ~3 sigma, so 2 shows the whole navigable falloff -- the band
# the worm can actually sense its way back through -- without wasting frame on it.
_RENDER_FALLOFF_SIGMAS = 2.0

# Marker sites dotting the plate edge in the rendered model: their spacing in WORM
# LENGTHS, their radius as a fraction of that spacing, their site group (3 is the worm
# marker), and a cap on how many the render model will add. The cap only binds on a
# plate very large relative to the worm -- 0.5 worm lengths around the default +/-2 cm
# plate is ~340 sites -- and thins the spacing uniformly rather than truncating an edge.
# Near clipping plane of the render-only model, as a fraction of the model's extent
# (MuJoCo's `vis.map.znear`). The default 0.01 puts it 0.4 mm out on an arena-scale
# model -- exactly where the zoomed worm cameras sit.
_RENDER_ZNEAR_FRACTION = 1e-4

_BOUNDARY_SITE_SPACING = 0.5
_BOUNDARY_SITE_RADIUS = 0.15
_BOUNDARY_SITE_GROUP = 4
_MAX_BOUNDARY_SITES = 1200

# Site group of the overhead worm marker. Not the walker's touch-sensor group (3), or
# showing the marker would drag a translucent capsule onto every segment with it.
_WORM_SITE_GROUP = 5

# The env config keys that describe the plate, in the order `reset` draws them. Each is
# a low/high interval and each is passed to `Gradient.make_gradient` by this same name,
# so adding a field parameter means adding it to the config, to `make_gradient`'s
# signature and to this tuple -- no other wiring. `gradient_type` is deliberately absent:
# it is a discrete choice over shapes, not an interval, and is drawn separately.
# Episodes drawn to measure the start-error distribution when auto-tuning exp_scale.
# One vmapped `_init_info` and no physics, so this is milliseconds at construction; the
# resulting mean is accurate to well under the ~1% the tuning grid resolves.
_EXP_SCALE_SAMPLES = 4096

# Candidate start positions drawn per episode when `min_start_error_eps > 0`. A fixed
# batch rather than a `lax.while_loop`: reset is vmapped over thousands of envs, and a
# while_loop's trip count there is set by the unluckiest env in the batch, whereas this
# costs the same handful of field evaluations every time. 16 is far more than the
# measured reject rate needs (~20% of draws land too close on the widest configs, so
# all-16-fail is ~1e-11); a config that somehow rejects every candidate falls back to
# the farthest one rather than spawning inside the band.
_START_CANDIDATES = 16

_GRADIENT_PARAMS = (
    "min_temp",
    "max_temp",
    "arena_lx",
    "arena_ly",
    "grad_rot",
    "source_x",
    "source_y",
    "source_sigma",
)

# The knobs of the field OUTSIDE the plate, in the order `reset` draws them. Same
# low/high interval convention as everything else, but deliberately not part of
# `_GRADIENT_PARAMS`: they are not arguments of any field shape. The shapes describe the
# plate; how the plate's anomaly falls off over the surrounding table is the same for
# every shape, and is applied by `_field_temp` here rather than inside the gradient
# module -- which is also what keeps `Gradient.evaluate` free of the region extent.
_OUTSIDE_PARAMS = ("outside_sigma", "ambient_drop")


def default_config() -> config_dict.ConfigDict:
    """Returns the default configuration for the Thermotaxis environment."""
    config = config_dict.create(
        episode_length=2000,
        action_repeat=1,
        init_z=0.0,
        # Planar start position, written to the root slide joints by reset(). Each
        # coordinate is a ``low``/``high`` interval that is uniform-sampled once per
        # episode; ``low == high`` is the deterministic case and skips the sample
        # entirely. So ``init_x.low=-1.0, init_x.high=-0.5, init_y.low=-0.5,
        # init_y.high=0.5`` starts the worm anywhere in that rectangle on the cold side,
        # while the default below is the fixed origin start. The intervals are checked
        # against the thermal region at construction.
        #
        # The worm starts cold at the default because the default setpoint (22.5) sits
        # above the mid-plate temperature (20.0), putting its isotherm at x = 1.0: the
        # body spawns ~0.05 cm behind the root joint coordinate, so a start at x=0 gives
        # a 1.05 cm traverse to it.
        #
        # Randomizing the start randomizes the start error too, and the `temperature`
        # reward's exp_scale is tuned against that error (~start error / 1.4, see the
        # note in `reward_terms`) -- retune it against the *mean* start error of the
        # sampled rectangle if you widen these intervals substantially.
        init_x={"low": 0.0, "high": 0.0},
        init_y={"low": 0.0, "high": 0.0},
        # Minimum start error, as a MULTIPLE of the `reached_setpoint` epsilon: the worm
        # must spawn at least this many success-bands away from its target isotherm.
        # 0 disables the constraint (spawn wherever init_x/init_y landed).
        #
        # Without it, a randomized start over a plate-sized rectangle spawns the worm
        # ALREADY INSIDE the success band a substantial fraction of the time (measured:
        # ~10% for init_x/init_y = +/-1.9 with setpoint spanning 15-25). Those episodes
        # hand out `reached_setpoint` for holding still, so the bonus stops being
        # evidence the worm navigated anywhere -- the success metric reads healthy while
        # the policy has learned nothing, and the dense channel spends its gradient on
        # states that need no guidance. 2 epsilon keeps the spawn a full band clear of
        # the isotherm, so reaching it always requires actually moving.
        #
        # Implemented by rejection over `_START_CANDIDATES` draws, so it costs a fixed
        # number of field evaluations and leaves init_x/init_y meaning what they say --
        # the sampled rectangle, minus the slab around this episode's isotherm.
        #
        # The test is applied at the ROOT, where init_x/init_y place the worm, while the
        # reward is scored at the body centroid ~0.05 cm behind it. So the error at the
        # reward point can be up to that offset * the gradient slope below this bound
        # (~0.125 C on the default field) -- immaterial at the 2-epsilon default, which
        # still clears the band by ~0.875 C, but do not shrink this below ~1 epsilon
        # expecting the reward point to honour it exactly.
        min_start_error_eps=2.0,
        # Initial heading, IN RADIANS, written to the `free_body_rot` hinge by reset().
        # Same ``low``/``high`` interval convention as init_x/init_y (``low == high`` is
        # deterministic and consumes no randomness). 0 is the model's own spawn
        # orientation: the worm faces +x, i.e. straight up the default gradient. Use
        # ``{"low": -jp.pi, "high": jp.pi}`` for a uniformly random heading.
        #
        # This is the randomization that forces gradient *search* rather than gradient
        # *following*. With a fixed heading the default field is solvable open-loop --
        # "go forward" is a policy -- so the sensory channel is decorative; once the
        # heading is random the worm has to read dT/dt (or the `origin` observation, if
        # left enabled) to decide which way to turn. Expect this to be the axis that
        # actually needs `obs_history` > 0.
        #
        # Note the worm rotates rigidly about the `free_body_rot` hinge, which sits at
        # the FIRST segment (the spawn point), not at the mid-body root. So the reward
        # point swings on a ~0.05 cm circle about the start coordinate (measured: the
        # root's swing radius is 0.0498 cm), and the heading perturbs the start error by
        # up to that radius * the gradient slope -- ~0.125 C on the default field. That
        # is an order of magnitude below what widening init_x does, so it does not by
        # itself call for an exp_scale retune.
        init_rot={"low": 0.0, "high": 0.0},
        # The worm's preferred cultivation temperature, IN DEGREES. Same ``low``/``high``
        # interval convention as init_x/init_y/init_rot (``low == high`` is deterministic
        # and consumes no randomness).
        #
        # This is the ONLY control over where the worm has to go: the goal is the level
        # set ``T = setpoint`` of whatever field the plate parameters describe, so the setpoint
        # and the plate together *derive* the target rather than being configured against
        # it (see the module docstring). On the default linear plate --
        # T = 20 + 2.5 * x -- setpoint 22.5 puts the target isotherm at x = 1.0, and each
        # degree moves it 0.4 cm right. `Gradient.setpoint_xy` does that inversion; the
        # constructor prints the resolved target and warns if the setpoint interval leaves
        # the plate's temperature range (a setpoint outside [min_temp, max_temp] has no
        # isotherm on the plate, so the error saturates and the episode is unsolvable).
        #
        # Randomizing it is the second axis (after `init_rot`) that forces gradient
        # *search*: with an interval spanning mid-plate the goal can land on either side
        # of the start, so "go up-gradient" stops being a policy and the worm has to read
        # the SIGN of the observed T - setpoint. Note it also randomizes the start error,
        # which the `temperature` reward's exp_scale is tuned against (~mean start error
        # / 1.4, see `reward_terms`) -- retune if you widen this much.
        setpoint={"low": 22.5, "high": 22.5},
        # ------------------------------------------------------------ the PLATE
        # The plate's physics, flat alongside the worm's own knobs above and drawn the
        # same way: `reset` samples each interval and hands `Gradient.make_gradient`
        # concrete numbers, so the field factory does no sampling of its own and every
        # random draw in an episode happens in one place. The names below are exactly
        # `make_gradient`'s arguments; `_GRADIENT_PARAMS` lists them.
        #
        # Deliberately no goal location: min_temp/max_temp over arena_lx/arena_ly pin
        # the field completely, and the target comes from `setpoint`.
        # Which field shape(s) an episode may draw. Always a string, so it stays
        # overridable: "linear", a comma-separated "linear,gaussian" to pick uniformly
        # among them per episode, or "random" for every implemented type.
        gradient_type="linear",
        # The plate's temperature range, and the only control on gradient steepness.
        # Both shapes are pinned to it exactly: `linear` runs min_temp at x = -Lx to
        # max_temp at x = +Lx (slope 2.5 C/cm at the defaults), and `gaussian` peaks at
        # max_temp on the source, decaying to min_temp. Randomizing these randomizes the
        # STEEPNESS (and so the start error the `temperature` reward's exp_scale is tuned
        # against) without moving the target: the goal is the T = setpoint level set, and
        # every draw still spans its own [min_temp, max_temp] over its own plate. The
        # constructor checks the setpoint stays inside the drawn range.
        min_temp={"low": 15.0, "high": 15.0},
        max_temp={"low": 25.0, "high": 25.0},
        # Half-extents of the *thermal region*, a subregion of the (effectively
        # infinite) arena plane. This is where the gradient is pinned to
        # [min_temp, max_temp]; outside it the field decays (see `outside_sigma`).
        #
        # This is a genuine per-episode plate size, not just a slope knob: the sampled
        # extent is stored in `info["region"]` and is what the field is fitted to and
        # what bounds the potential, so a smaller draw is a smaller plate with a steeper
        # gradient rather than a steeper gradient ramping on past min/max_temp. Only the
        # RENDERED floor and the model geometry use the static upper bound (they are
        # built once, at construction), so a randomized extent renders as the largest
        # plate with the episode's own plate edge somewhere inside it.
        arena_lx={"low": 2.0, "high": 2.0},
        arena_ly={"low": 2.0, "high": 2.0},
        # -------------------------------------------------------------- the WALLS
        # Optional physical fence at the plate edge (`CelegansEnv.add_border_walls`).
        # OFF by default: it puts the off-plate falloff out of reach and kills the
        # `region/*` metrics. Static geometry, so a randomized extent is fenced at its
        # largest draw (the constructor warns). Sizes in cm; the worm is ~0.1 long with
        # a ~0.004 body radius.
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
            solimp={"d0": 0.9, "dwidth": 0.95, "width": 0.001, "midpoint": 0.5,
                    "power": 2},
            solref={"timeconst": 0.02, "dampratio": 1.0},
        ),
        # ------------------------------------------------- the field OUTSIDE the plate
        # The plate does not end the world and does not end an episode. Off the plate
        # the temperature is
        #     T(xy) = T_amb + (T(edge nearest xy) - T_amb) * exp(-d^2 / (2 * sigma^2))
        # with `d` the distance to the plate rectangle -- an isotropic gaussian falloff
        # of the plate's anomaly toward an ambient temperature, so every escape
        # direction decays the same way and the gradient out there always points back at
        # the plate. Inside the plate d = 0 and this is exactly the plate's own field, so
        # nothing about the task on the plate changed.
        #
        # This replaced a hard boundary: the field used to be CLAMPED outside (flat at
        # the edge temperature, so an escaped worm had no signal at all) and an
        # `out_of_bounds` termination ended the episode instead. Both are gone -- see
        # `termination_criteria`.
        #
        # `outside_sigma` is the falloff length in cm, i.e. how far off the plate a
        # usable gradient reaches: the return slope is 0 at the edge itself, peaks at
        # d = sigma and is dead by ~3 sigma. 1.0 is half the default plate half-extent,
        # which puts the navigable band (2 sigma, what rendering draws) at the plate's
        # own size and the peak return slope at 3 C/cm one sigma off the cold edge --
        # the plate's own steepness -- rising to 9 off the hot edge, where the anomaly
        # being faded is three times larger.
        outside_sigma={"low": 1.0, "high": 1.0},
        # How far below the plate's coldest temperature the outside decays to, in units
        # of the plate's own span: T_amb = min_temp - ambient_drop * (max_temp -
        # min_temp), evaluated per episode from that episode's drawn range.
        #
        # It has to be > 0. At 0 the outside decays to `min_temp`, which is exactly the
        # temperature on the cold edge -- so a worm that leaves on the cold side is back
        # in a flat dead zone, the failure this whole mechanism exists to remove. 0.5
        # puts ambient at 10 C on the default plate, i.e. an escaped worm's error
        # saturates at 12.5 C against the 7.5 C worst case on the plate itself, and the
        # observed `T - setpoint` channel now ranges over ~[-12.5, +2.5] instead of
        # [-7.5, +2.5]. Raising it strengthens the pull home and widens that range.
        #
        # NOTE what this cannot do: the setpoint sits INSIDE [min_temp, max_temp], so
        # leaving the hot edge and decaying toward anything colder must cross the
        # setpoint somewhere outside. That off-plate stretch of the target isotherm is
        # inherent to extending the field at all (it is the same level set, continued),
        # not a bug in this choice -- shrink `outside_sigma` to pull it in.
        ambient_drop={"low": 0.5, "high": 0.5},
        # Direction the gradient points, IN RADIANS off +x -- `linear` only (a radial
        # shape has no direction to turn). 0 is the v1 field, exactly.
        #
        # This is the strongest of the axes that force gradient SEARCH. With the
        # direction fixed, "up-gradient" is always world +x: randomizing `init_rot`
        # only makes the worm find that one direction from a new heading, and it can
        # still solve the task with a memorized world-frame answer. Draw the direction
        # per episode and there is no such answer -- the only way to know which way is
        # warmer is to read the thermal signal, which is the behavior being modeled.
        #
        # Costs nothing observationally (T - setpoint means the same at any angle) and
        # needs no `exp_scale` retune: the worm spawns at the plate centre, where
        # T = t_mid for every angle, so the start error stays |t_mid - setpoint|. Note
        # `_build_linear` normalizes |g| by the plate's half-extent along the gradient,
        # so a rotated draw is a rotation and NOT also a steepness change; on a square
        # plate |g| is still ~29% smaller on the diagonal than on the axis (the corners
        # are further out), which is a genuine per-angle steepness difference a disc
        # region would remove.
        grad_rot={"low": 0.0, "high": 0.0},
        # Heat-source location, for RADIAL shapes only -- `linear` has no source and
        # ignores it.
        source_x={"low": 0.0, "high": 0.0},
        source_y={"low": 0.0, "high": 0.0},
        # Width of the radial falloff, in cm (gaussian only). This sets the ring
        # geometry: the iso-setpoint ring sits at
        # r = source_sigma * sqrt(2 * ln((max - min) / (setpoint - min))), so it must be
        # a fraction of the plate for the ring to fit on it -- 1.0 on a +/-2 cm plate
        # spans the full range by the corners, while a value near the plate size leaves
        # the field nearly flat and the gradient unreadably weak.
        source_sigma={"low": 1.0, "high": 1.0},
        # Thermosensory body: C. elegans senses temperature at the head, so the
        # gradient is read at this body's position (not the mid-body root).
        sensor_body="torso1_body",
        # Where the *reward* and the success criterion are evaluated. The agent always
        # OBSERVES the temperature at ``sensor_body`` (the head, as the animal does),
        # but the head's fore-aft gait sweep changes its temperature several times
        # faster than the worm's net progress does, so scoring there buys a per-step
        # signal-to-noise ratio well below 1 -- and lets the worm "succeed" by flicking
        # its nose across the isotherm while its body is still ~0.125 C away. Scoring
        # at the body centroid removes both problems. "centroid" | "root" | "head".
        reward_body="centroid",
        # Thermal stress / dose. Stress is a dimensionless hinge that is 0 while the
        # body stays within [setpoint - cold_tol, setpoint + hot_tol] and grows linearly
        # outside it (asymmetric: heat is the noxious side for C. elegans). Its integral
        # over time is the "dose", an interoceptive state variable that is always
        # accumulated and exposed in the observation. Turning it into behavior is opt-in:
        # give the ``thermal_stress`` reward a nonzero weight for a graded cost, and/or
        # add a ``thermal_dose`` entry to termination_criteria to end episodes that
        # spend too long outside the tolerance band. Both are OFF by default.
        thermal=dict(
            hot_tol=2.0,
            cold_tol=4.0,
            dose_scale=30.0,  # divides the dose to make the observed value O(1)
        ),
        # What SUCCESS means: the band the run is scored on, in one place. Read by the
        # `success/*` metrics, the `min_start_error_eps` spawn constraint and the
        # (optional) `reached_setpoint` termination.
        #
        # `epsilon` is the half-width in degrees; `hold_steps` is how many CONSECUTIVE
        # control steps inside it count as having reached the setpoint.
        #
        # `epsilon` is shared with the `in_band` reward -- paying for one band and
        # scoring on another is a mismatch, not a feature. `hold_steps` is NOT: holding
        # is a scoring criterion, not a payment condition (see the note on that term),
        # so changing it retunes what counts as success without touching what the agent
        # is paid for.
        #
        # Four metrics come out of this band, each shaped for the sum-over-episode
        # aggregation the eval wrapper applies (see `_in_band_bonus`):
        #   success/entered_band        -> 1/0 per episode; its mean is the % OF
        #                                  EPISODES that ever entered the band at all
        #   success/reached_setpoint    -> 1/0 per episode; its mean is the % OF
        #                                  EPISODES that ever held the band `hold_steps`
        #   success/in_band             -> NUMBER OF STEPS spent in the band
        #   success/in_band/per_step    -> % OF TIME in the band (steps in band / steps)
        # The two flags differ only in the hold, so `entered_band` moves first in
        # training and the gap between them is the cost of not being able to stay.
        success=dict(epsilon=0.5, hold_steps=20),
        # observation realism knobs (all OFF by default, and independent of each
        # other): obs_noise_std = additive white noise; obs_delay = pure transport
        # delay in control steps (<= max_obs_delay); sensor_tau = first-order thermal
        # response lag in seconds (<= 0 disables; larger = more sluggish sensor).
        obs_noise_std=0.0,
        obs_delay=0,
        max_obs_delay=4,
        sensor_tau=0.0,
        # How many PAST temperature readings to append to the observation, on top of
        # the current one: 0 = current reading only (default, Markov in the sensor),
        # 1 = current + previous control step, k = current + k previous steps. The
        # readings are the same delayed/lagged/noisy values the current channel goes
        # through, taken from the same ring buffer, and each is reported relative to
        # the setpoint. Ordering is most-recent-first, so index 0 is always "now" and
        # the observation grows by appending older samples -- a policy trained at
        # obs_history=k keeps the same meaning for its first k+1 inputs.
        #
        # This is what makes temporal differentiation possible from a single
        # observation: C. elegans thermotaxis is driven by dT/dt (AFD is a temporal
        # differentiator; the worm biases turns on whether it is warming or cooling
        # along its path), and with obs_history=0 a memoryless policy sees only a
        # level and cannot tell the two apart -- it has to infer motion from
        # proprioception or carry it in an RNN state. 1-3 steps (0.1-0.3 s at the
        # default ctrl_dt) covers a finite difference and a little smoothing.
        obs_history=20,
        reward_terms={
            # Dense guidance as a per-step gaussian on the temperature error:
            # reward = weight * exp(-(err / exp_scale)^2 / 2), i.e. `weight` at the
            # setpoint decaying with a width of `exp_scale` degrees. Being a per-step
            # *level* (not a difference), it is far less sensitive to the undulation
            # noise in err than a step-to-step delta is -- but it is farmable, see the
            # bonus ordering note under `termination_bonus`.
            #
            # exp_scale trades the reward LEVEL far from the goal against the reward
            # SLOPE there, and the slope is what actually teaches. For a fixed error e,
            # d/de of the gaussian is maximized at exp_scale = e / sqrt(2), so tightening
            # the width past that point loses guidance *and* level together -- it only
            # makes the idle reward look smaller.
            #
            # Measured start error on the default field is 2.625 C (the reward is scored
            # at the body centroid, which rests ~0.05 cm behind the root at spawn; the
            # nominal root figure is 2.5 = the 2.5 C/cm slope over the 1 cm
            # init_x -> isotherm traverse). That puts the slope optimum at ~1.86, and
            # 2.0 is within 1% of it:
            #     exp_scale   r(start)   slope(start)   r(plate edge, 6.25)
            #       2.5         0.576       0.242            0.044
            #       2.0         0.423       0.277            0.008    <- default
            #       1.86        0.369       0.280            0.004
            #       1.3         0.130       0.202            ~0
            # So 2.0 idles at 0.42/step instead of 0.58 while pulling ~15% harder on the
            # approach, and still leaves a non-zero signal at the coldest reachable
            # corner for a worm that has wandered off. Note the idle level itself is
            # advantage-invariant (a constant offset adds c/(1-gamma) to V everywhere and
            # cancels in r + gamma*V' - V); what it costs is critic precision, since the
            # per-step signal is ~0.0014 against a mean of 0.42, and it is what a
            # terminating success forfeits.
            #
            # Retune if you change gradient steepness (min_temp/max_temp/arena_lx) or
            # the start->setpoint distance: the rule is exp_scale ~= start error / 1.4.
            #
            # Or don't, and set exp_scale <= 0 to have the constructor do it. It draws
            # `_EXP_SCALE_SAMPLES` episodes through the real `_init_info` -- so it sees
            # every randomized axis at once, on whatever field shapes are enabled -- and
            # picks the width maximizing the MEAN slope over the start errors that
            # actually come out. For a deterministic config that is exactly the
            # `error / sqrt(2)` rule above (2.625 -> 1.856 on this default, vs the 2.0
            # kept here); for a randomized one it accounts for the spread, which the mean
            # alone does not. Resolved ONCE, at construction, and written back into the
            # config: the width must be fixed across episodes or the same state is worth
            # different amounts in different ones. See `_resolve_exp_scale`.
            "temperature": {"weight": 1.0, "exp_scale": -1.0},
            # Alternative dense channel (registered, off by default): potential-based
            # *progress*, the per-step change in a potential of the error. Telescopes
            # over a trajectory, so unlike `temperature` it cannot be farmed by
            # loitering and is worth at most `weight` over an entire episode. Swap it in
            # by replacing the "temperature" entry above with:
            "progress": {
                "weight": 0.0,
                # "linear"   -> phi = 1 - err/max_err: constant-magnitude guidance.
                # "gaussian" -> phi = exp(-(err/exp_scale)^2/2): peaks near the goal,
                #               weakest where a lost worm needs it most.
                "mode": "linear",
                "max_err": 0.0,  # 0 = auto (max reachable error, per episode)
                "exp_scale": 2.5,  # only used by mode="gaussian"
            },
            # If you do, drop reached_setpoint back to ~30 (just above the progress
            # weight) -- see the ordering note below.
            # Graded cost for sitting outside the thermal tolerance band (see
            # `thermal` above). OFF by default.
            "thermal_stress": {"weight": 0.0},
            # Per-step bonus for every control step the reward point sits within
            # `success.epsilon` of the setpoint. This is what replaced the terminating
            # success: the worm is paid to GET to the isotherm and STAY on it, for as
            # long as it can hold, instead of being paid once and having the episode cut
            # short.
            #
            # That removes the farming problem the `termination_bonus` note below was
            # written to solve, and removes it structurally rather than by tuning.
            # Hovering just outside the band used to beat succeeding, because success
            # ended the episode and forfeited the remaining `temperature` reward; now
            # being inside the band strictly dominates being outside it (you collect
            # `temperature` either way, plus this on top), and nothing ends. There is no
            # longer a bonus that has to out-value the rest of the episode, so no
            # weight >= w/(1-gamma) constraint and no gamma dependence.
            #
            # Sized at 1.0 = the `temperature` weight, so being in the band is worth
            # about double a step just outside it. Raise it to sharpen the preference
            # for tracking over merely being close.
            #
            # NOTE this deliberately does NOT read `success.hold_steps`. Holding is a
            # success *criterion*, not a payment condition, and the two must not be
            # conflated: a bonus paid once after N consecutive in-band steps is farmable
            # by leaving and re-entering to re-arm it, which is precisely the exploit
            # the old terminating success avoided only by ending the episode. Paying per
            # step removes the exploit structurally -- there is no one-time payout to
            # re-trigger, leaving stops the stream that same step, and returning resumes
            # it. (A hold used as a *barrier* -- earn nothing until N, then stream --
            # would also be safe, but it adds a cliff and a counter the policy has to
            # model for no benefit here.)
            #
            # The band itself IS shared with `success.epsilon` -- being paid for one
            # band and scored on another is a mismatch worth avoiding, and only
            # `hold_steps` needed separating.
            "in_band": {"weight": 1.0},
            # Configurable terminal reward/penalty added on the step a termination
            # fires. Keys must be termination names; +ve = bonus, -ve = penalty. This
            # is the single place to tune per-termination bonuses.
            #
            # Keys must be names of ENABLED terminations -- a key with no matching
            # entry in `termination_criteria` has no flag to read and will KeyError.
            #
            # `reached_setpoint` is deliberately absent: success no longer terminates,
            # so it has no terminal step to pay out on. Its replacement is the per-step
            # `in_band` term above. If you re-enable the termination, add its bonus back
            # here AND set `in_band` weight to 0 -- running both pays for the same event
            # twice, and the old "bonus >= weight/(1-gamma)" rule applies again, since a
            # terminating success once more forfeits the rest of the episode.
            #
            # `out_of_bounds` is gone with its termination (see `termination_criteria`):
            # leaving the plate is no longer an event, it is a place with a worse
            # temperature and a gradient pointing home. If you re-enable that
            # termination, put its penalty back here.
            "termination_bonus": {
                "bonuses": {
                    "nan": 0.0,
                }
            },
            # Two independent terms, both read from mjx's contact table rather than
            # the touch sensors (the policy's own noisy channel):
            #   wall_collision: -w * touching, blind to force, discourages leaning
            #   wall_impact:    -w * touching * F^2 / (F^2 + force_scale^2)
            # F is the contact normal force in body weights. The Hill squash is
            # quadratic near zero, so a graze is nearly free where a sigmoid would price
            # it in proportion to a real hit, and it bounds the per-step cost at w.
            "wall_collision": {"weight": 0.0},
            # force_scale: the force scoring 0.5, the measured median hit
            "wall_impact": {"weight": 0.0, "force_scale": 0.05},
            # Per-step time cost -> reach the setpoint ASAP. Off for now (tune later):
            # the loiter exploit is closed by the reached_setpoint bonus above, not by
            # this term. A nonzero weight here just subtracts a constant from every
            # step, which shrinks the hovering payoff to (weight_temp - weight_time) per
            # step; keep the bonus >= that difference / (1 - gamma) if you enable it.
            "time": {"weight": 0.0},
            "control": {"weight": 0.0},
            "energy": {"weight": 0.0, "max_value": 50.0},
        },
        termination_criteria={
            # Success = the body centroid holds within `epsilon` degrees of the
            # setpoint for `hold_steps` consecutive control steps, i.e. the worm has to
            # *track* the isotherm rather than brush across it once. hold_steps=0 or 1
            # both reduce to the old fire-on-first-contact behavior.
            #
            # OFF by default: success is now a per-step REWARD (`in_band`) and a logged
            # METRIC (`success/*`), not an episode ending -- see the `success` block.
            # Re-enable by adding it back here; it reads its epsilon/hold_steps from
            # that block, so it needs no arguments and cannot drift from the reward.
            # "reached_setpoint": {},
            # Left the thermal region -- OFF by default, and the reason the field now
            # extends past the plate. It was a cliff at a boundary the worm cannot see:
            # the field was clamped flat outside, so a worm that wandered off had no
            # gradient to come back with and the only way to resolve the episode was to
            # end it (with a -10 penalty). Now the plate's anomaly decays isotropically
            # outside (see `outside_sigma` / `ambient_drop`), so wandering off is a
            # recoverable navigation error the worm can sense its way out of, and a
            # random-heading start no longer risks ending the episode before it begins.
            #
            # Still registered and re-enabled by adding it back here (it takes `margin`
            # and `require_all_bodies`); add a matching `termination_bonus` entry with
            # it if you want the penalty back too.
            #
            # Leaving is still MEASURED whether or not it terminates, by the `region/*`
            # metrics (see `_is_done`), on the same sum-over-episode convention as
            # `success/*`:
            #   region/left_plate        -> 1/0 per episode; its mean is the % OF
            #                               EPISODES that ever left the plate
            #   region/off_plate         -> NUMBER OF STEPS spent off the plate
            #   region/off_plate/per_step-> % OF TIME off the plate
            # Those test the reward point against the bare region, so they are looser
            # than this termination's all-bodies-plus-margin predicate on purpose.
            # "out_of_bounds": {"margin": 0.0, "require_all_bodies": True},
            "nan": {},
            # "thermal_dose": {"max_dose": 30.0},  # opt-in: see `thermal` above
        },
        **celegans_base.default_config(),
    )
    return config


class Thermotaxis(celegans_base.CelegansEnv):
    """Thermotaxis environment: navigate a thermal gradient to a target temperature.

    Reachability note: the ``time`` cost only yields "reach the setpoint ASAP"
    behavior if the setpoint is actually reachable within ``episode_length``. The
    default scale is sized to the worm (empirical speed ~0.01-0.03 cm/s, max ~0.07):
    the ~1 cm start->setpoint distance is covered in ~1000 steps even at the slow end
    (0.01 cm/s over a 200 s / 2000-step episode), with ample margin at average speed.
    If you change ``init_x`` / ``setpoint`` / ``arena_lx`` / ``episode_length``,
    keep a direct traversal comfortably inside the episode -- otherwise every step is
    net-negative and the agent's best move becomes ending the episode early by failing.
    Note there is no geometric termination left to fail *into* (see
    ``termination_criteria``), so with a ``time`` cost enabled the only exit is ``nan``;
    if you re-enable a terminating failure, give it a ``termination_bonus`` penalty of
    magnitude >= ``time`` * ``episode_length``. With ``time`` at 0, discounting already
    supplies the "sooner is better" pressure.
    """

    _registry = _registry

    def __init__(
        self,
        rng: jax.Array = jax.random.PRNGKey(0),
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, List[Any]]]] = None,
    ) -> None:
        """Initialize the Thermotaxis environment.

        Args:
            rng: Random number generator key (stored for reference; per-episode
                randomness is driven by the key passed to ``reset``).
            config: Configuration dictionary.
            config_overrides: Optional configuration overrides.
        """
        super().__init__(config, config_overrides)
        self._rng = rng

        # Resolve (and validate) the plate intervals first: they are static config, so
        # doing it once here keeps the per-episode path off the ConfigDict, and the
        # region helpers below -- used further down in this constructor for the worm
        # marker's size -- read them. The candidate shape list is resolved here too, so
        # an unknown `gradient_type` fails at construction rather than at first reset.
        self._grad = {
            name: resolve_interval(self._config[name], name)
            for name in _GRADIENT_PARAMS
        }
        self._shape_candidates = Gradient.candidate_types(self._config.gradient_type)
        # The falloff off the plate, resolved the same way. Validated here rather than
        # per episode: a zero width divides by zero in `_field_temp`, and a zero drop
        # puts the ambient temperature exactly on the cold edge, which reinstates the
        # flat dead zone this falloff exists to remove.
        self._outside = {
            name: resolve_interval(self._config[name], name)
            for name in _OUTSIDE_PARAMS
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
        self._wall_names: List[str] = self._add_plate_walls(
            friction, solreffriction, contact_geom
        )

        # NOTE: the floor geom is deliberately left exactly as the shared arena defines
        # it. The thermal region is a task-level construct (where the gradient is pinned
        # to its temperature range), not a physical edge, so contact geometry, resting
        # height and every proprioceptive input match the other C. elegans tasks --
        # unless `walls.enabled` puts a real fence at the plate edge, above.
        #
        # Sized against the FIELD extent, not the plate: that is what the overhead camera
        # frames, so a marker scaled to the plate would shrink on screen by exactly the
        # ratio between the two.
        lx, ly = self._field_extent()

        # Visual marker site on the worm so a top-down MuJoCo render still shows the
        # ~mm worm. In a dedicated group (3, hidden by default) so render() can isolate
        # it on the overhead view and hide it on the zoomed gait view, without touching
        # the model's other sites (which are all in group 0).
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
        # Normalizes the contact force into body weights; measured off the model so it
        # follows `rescale_factor` and gravity.
        self._worm_weight = float(
            sum(
                self.mj_model.body_mass[self.mj_model.body(f"{name}{self.suffix}").id]
                for name in self.body_names
            )
            * abs(float(self.mj_model.opt.gravity[2]))
        )

        # Head-to-tail distance in the rest pose, the natural unit for anything sized
        # against the animal -- currently the spacing of the plate-edge markers. Measured
        # from the compiled model rather than hardcoded, so it follows `rescale_factor`.
        self._worm_length = self._measure_worm_length()

        # Normalizer for the base class's `rewards/normalized` metric. Brax's
        # EvalWrapper SUMS metrics over an episode, so that metric accumulates to
        # (episode return) / max_reward -- meaningful only if max_reward is the best
        # achievable *episode* return.
        #
        # Summing the raw term weights (what the imitation env does) is right when every
        # term is a per-step gaussian in [0, weight], but the two dense channels here
        # differ in kind and cannot share one rule: `temperature` is per-step, so it is
        # worth up to weight * episode_length; `progress` is a potential difference, so
        # it telescopes to weight * (phi_end - phi_start) <= weight over an entire
        # episode, however long. Each is scaled by its own horizon before being added to
        # the best terminal bonus. Both terms are read (rather than just the enabled one)
        # so the normalizer follows whichever dense channel the config selects.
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
        # `in_band` is per-step like `temperature`, so it scales with the horizon too.
        # The best episode now tracks the isotherm rather than ending on it, so this is
        # the term that sets the ceiling; there is no terminating success to add.
        in_band_weight = float(
            self._config.reward_terms.get("in_band", {}).get("weight", 0.0)
        )
        self.max_reward = (
            (temperature_weight + in_band_weight) * int(self._config.episode_length)
            + progress_weight
            + max([0.0] + [float(bonus) for bonus in bonuses])
        )

        # The success band, from the one place that defines it (`config.success`). The
        # in-band counter is advanced in step() (terminations and rewards are pure reads
        # of info), so both are cached here.
        self._success_eps = float(self._config.success.epsilon)
        self._success_hold = max(int(self._config.success.hold_steps), 1)
        # Minimum spawn distance from the target isotherm, in degrees, resolved against
        # that same epsilon so the two cannot drift apart. Static, so `_init_info`'s
        # rejection branch is decided at trace time.
        self._min_start_err = (
            float(self._config.min_start_error_eps) * self._success_eps
        )

        # First-order RC sensor-response lag (opt-in; sensor_tau <= 0 disables it).
        # Precompute the forward-Euler blend coefficient, clamped to 1 so a tau below
        # the control step just tracks the true temperature fully (no lag).
        self._sensor_tau = float(self._config.sensor_tau)
        self._rc_lag = self._sensor_tau > 0.0
        self._rc_coeff = (
            min(float(self.ctrl_dt) / self._sensor_tau, 1.0) if self._rc_lag else 1.0
        )

        # One ring buffer of past sensor readings serves both the transport delay and
        # the observation history: the delay picks the read offset, the history reads
        # `obs_history` further offsets behind it. It therefore has to hold
        # obs_delay + obs_history + 1 samples, and at least max_obs_delay + 1 so the
        # buffer stays the size the delay knob is specified against (obs_delay itself
        # may be raised up to max_obs_delay without resizing anything).
        self._obs_delay = int(self._config.obs_delay)
        self._obs_history = int(self._config.obs_history)
        self._obs_noise_std = float(self._config.obs_noise_std)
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
            max(int(self._config.max_obs_delay), self._obs_delay + self._obs_history)
            + 1
        )

        # Resolve (and validate) the planar start intervals once, here: they are static
        # config, so the fixed-vs-sampled branch is decided at trace time rather than
        # per step. Cached as plain floats so reset() never touches the ConfigDict.
        # Starting on or just past the plate edge only warns: it is legal (the field
        # extends past the plate and nothing terminates there), just rarely what was
        # meant -- a start out in the falloff has a weaker gradient to work with.
        # Checked against the SMALLEST drawable plate: a start that is only on the plate
        # for the larger draws of a randomized extent is exactly the case worth
        # flagging.
        start_lx, start_ly = self._min_region_extent()
        self._init_x = resolve_interval(self._config.init_x, "init_x", start_lx)
        self._init_y = resolve_interval(self._config.init_y, "init_y", start_ly)
        # The heading has no region to be checked against -- it is an angle in radians,
        # and any value is legal (the hinge wraps).
        self._init_rot = resolve_interval(self._config.init_rot, "init_rot")
        # The setpoint is the worm's, not the plate's, so it resolves the same way --
        # and is checked against the plate's temperature range rather than its extent.
        self._setpoint = resolve_interval(self._config.setpoint, "setpoint")
        self._check_setpoint_reachable()
        print(
            f"Worm will start in x={list(self._init_x)}, y={list(self._init_y)}, "
            f"heading={list(self._init_rot)} rad, "
            f"setpoint={list(self._setpoint)} C "
            "(low == high on an axis is a fixed value)."
        )
        target = self._static_target_xy()
        if target is not None:
            print(
                f"Target level set (T = {self._setpoint[0]} C) passes through "
                f"({float(target[0]):.3f}, {float(target[1]):.3f}) cm."
            )

        # Auto-tune the dense reward's width against this config's start errors, if the
        # config asked for it. Last, because it draws episodes and so needs every
        # interval above already resolved.
        self._resolve_exp_scale()

    # ----------------------------------------------------------------- the walls
    def _add_plate_walls(
        self,
        friction: Sequence[float],
        solreffriction: Sequence[float],
        contact_geom: mujoco.mjtGeom,
    ) -> List[str]:
        """Fences the plate with walls if ``config.walls.enabled``.

        Placed at the largest drawable plate, since the walls are compiled once, and
        sunk ``walls.depth`` below the floor so the worm -- which rests under the floor
        plane on this soft contact model -- cannot slip beneath them.

        Args:
            friction: Contact friction, passed through from the constructor.
            solreffriction: Friction solver reference, likewise.
            contact_geom: Walker geom type to pair with the walls.

        Returns:
            Names of the wall geoms, empty if walls are disabled.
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

    @staticmethod
    def _mjx_impl(data: mjx.Data):
        """MJX's solver arrays; ``data._impl`` where this version has it."""
        return getattr(data, "_impl", data)

    def _wall_contact_state(self, data: mjx.Data) -> tuple:
        """Active worm/wall contacts now, as ``(n_contacts, normal_force)``.

        MJX leaves unused contact rows at a non-negative distance, so ``dist < 0`` means
        both penetrating and real. The force sums the contacts' normal components
        (``efc_force`` at each ``efc_address``) in body weights: measured p10 0.011,
        median 0.046, p90 0.120. Both are 0 on an unfenced plate.
        """
        if not self.has_walls:
            return jp.zeros((), dtype=jp.int32), jp.zeros(())
        impl = self._mjx_impl(data)
        contact = impl.contact
        is_wall = jp.any(
            jp.isin(contact.geom, jp.asarray(self._wall_geom_ids)), axis=-1
        )
        active = jp.logical_and(contact.dist < 0.0, is_wall)
        # An inactive row's efc_address is not a valid index, so clamp before gathering
        # and let `active` (not the gather) decide what counts.
        adr = jp.clip(contact.efc_address, 0, impl.efc_force.shape[0] - 1)
        normal = jp.where(active, impl.efc_force[adr], 0.0)
        force = jp.sum(normal) / self._worm_weight
        return jp.sum(active).astype(jp.int32), force

    # ------------------------------------------------------- exp_scale autotuning
    def _spawn_centroid_offset(self) -> jp.ndarray:
        """Planar offset from the spawn point to the body centroid, at heading 0.

        At ``reset`` the worm is in the model's rest pose, so it is rigid: the centroid
        sits a fixed distance behind the spawn point (~0.05 cm, measured), and a heading
        rotates that offset about the spawn point rather than moving the worm. One
        forward pass here therefore gives the reward point for *any* sampled start and
        heading, which is what lets :meth:`_sample_start_errors` avoid stepping physics.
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

        Draws through :meth:`_init_info` itself rather than re-deriving the field
        algebraically, so it measures exactly what ``reset`` will produce -- every
        randomized axis at once (plate range, extent, shape, setpoint, start, heading),
        for whatever field shapes exist, with no closed form to keep in step with the
        builders. Only the spawn pose is shortcut, via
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
        temps = jax.vmap(self._field_temp)(
            infos["shape_id"],
            infos["temp_field"],
            infos["region"],
            infos["ambient_temp"],
            infos["outside_sigma"],
            xy,
        )
        return np.asarray(jp.abs(temps - infos["setpoint"]))

    @staticmethod
    def _slope_optimal_scale(errors: np.ndarray) -> float:
        """The gaussian width capturing the most guidance, on average, at these errors.

        The dense ``temperature`` reward is ``w * exp(-(e/s)^2 / 2)``, whose slope
        magnitude at error ``e`` is ``w * (e / s^2) * exp(-(e/s)^2 / 2)``. Writing
        ``u = (e / s)^2 / 2`` that is ``w * (2u / e) * exp(-u)``, maximized at ``u = 1``,
        i.e. the closed form ``s = e / sqrt(2)`` -- the ``start error / 1.4`` rule quoted
        in ``default_config``.

        Averaging that slope over a *distribution* of start errors does NOT extend the
        rule, it breaks it: the best attainable slope is ``2 / (e * sqrt(e))``-ish, i.e.
        it diverges as ``e -> 0``, so any config that sometimes spawns the worm near its
        target isotherm has the mean dominated by those episodes and the optimum collapses
        toward zero width -- infinite guidance for the episodes that need none, and none
        at all for the rest. (Measured: a setpoint spread of 17.5-25 drove it to 0.105.)

        So average the slope *relative to the best achievable at that same error*, which
        is ``u * exp(1 - u)`` -- scale-free, in [0, 1], and 1 exactly when ``s = e /
        sqrt(2)``. Maximizing its mean asks "which single width captures the largest
        average fraction of the guidance available?", episodes spawning on the isotherm
        contribute ~0 either way instead of dominating, and a single fixed error
        reproduces the closed form exactly. Solved on a log grid; 512 points resolve well
        under a percent.
        """
        grid = np.geomspace(
            0.05 * float(np.mean(errors)), 5.0 * float(errors.max()), 512
        )
        u = 0.5 * (errors[:, None] / grid[None, :]) ** 2
        captured = u * np.exp(1.0 - u)  # (n_errors, n_grid), each in [0, 1]
        return float(grid[int(np.argmax(captured.mean(axis=0)))])

    def _resolve_exp_scale(self) -> None:
        """Replace ``reward_terms.temperature.exp_scale <= 0`` with a measured value.

        Opt-in, and resolved ONCE here at construction rather than per reset: the width
        has to be a fixed property of the reward function -- a per-episode width would
        make the same state worth different amounts in different episodes and hand the
        critic a moving target.

        The resolved number is written back into the config, so the value a run actually
        trained with is the value its saved config reports. Note that makes it sticky:
        reloading a saved config gets the pinned number, not a fresh measurement, which
        is what reproducibility wants but means re-tuning needs the sentinel put back.
        """
        term = self._config.reward_terms.get("temperature", None)
        if term is None or float(term.get("exp_scale", 1.0)) > 0.0:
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
        term["exp_scale"] = self._slope_optimal_scale(errors)
        print(
            f"Auto-tuned temperature.exp_scale = {term['exp_scale']:.3f} from a "
            f"start error of {mean_err:.3f} +/- {float(np.std(errors)):.3f} C "
            f"(range {float(np.min(errors)):.3f}-{float(np.max(errors)):.3f}, "
            f"{_EXP_SCALE_SAMPLES} sampled episodes)."
        )
        # A width below the success band means the dense channel is ~flat everywhere the
        # worm still has work to do -- it only pays once the episode is already won.
        if term["exp_scale"] < self._success_eps:
            warnings.warn(
                f"Auto-tuned exp_scale ({term['exp_scale']:.3f}) is below the "
                f"reached_setpoint epsilon ({self._success_eps}), so the dense reward "
                "is essentially flat outside the success band and guides nothing. The "
                "start error is too small for shaping to matter -- move init_x / "
                "setpoint apart."
            )

    # ----------------------------------------------------------------- helpers
    def _grad_interval(self, name: str) -> tuple:
        """``(low, high)`` for one plate parameter, resolved once in ``__init__``.

        Every numeric plate parameter has exactly this shape, so config introspection
        needs no type sniffing: ``low == high`` is the deterministic case, and anything
        randomizable is already written as an interval.
        """
        return self._grad[name]

    def _region_extent(self) -> tuple:
        """LARGEST thermal-region half-extents (Lx, Ly) the config can draw.

        The thermal region is the subregion of the arena plane the gradient is defined
        over, and (plus ``margin``) the out-of-bounds boundary. When the extent is
        randomized this is the *static upper bound* of that per-episode quantity, so it
        is only correct for the things that are built once and must contain every draw:
        the rendered floor, the baked field texture, the worm marker's size, and the
        construction-time config checks. Everything evaluated per episode -- clamping,
        the potential's normalizer, out-of-bounds -- must read ``info["region"]``
        instead, which is the extent this episode's field was actually fitted to.
        """
        return self._grad_interval("arena_lx")[1], self._grad_interval("arena_ly")[1]

    def _field_extent(self, region: Optional[Sequence[float]] = None) -> tuple:
        """Half-extents worth DRAWING: the plate plus the useful part of its falloff.

        Rendering used to stop at the plate, which is where the world used to stop. Now
        the field continues outside and so does the worm, so every view extends by
        :data:`_RENDER_FALLOFF_SIGMAS` widths of the gaussian -- past that the field is
        flat at ambient and there is nothing to see but the worm's own marker.

        ``region`` is one episode's plate (from ``info["region"]``); omitted, this is the
        static upper bound, for the things built once at construction.
        """
        lx, ly = self._region_extent() if region is None else (region[0], region[1])
        margin = _RENDER_FALLOFF_SIGMAS * self._outside["outside_sigma"][1]
        return float(lx) + margin, float(ly) + margin

    def _measure_worm_length(self) -> float:
        """Head-to-tail distance in the model's rest pose, in cm.

        The worm is rigid at spawn, so one forward pass on the compiled model gives it.
        Measured rather than hardcoded so it tracks ``rescale_factor`` and any change to
        the body chain, and taken between :data:`consts.END_EFFECTORS` (head and tail
        segments) rather than over a bounding box, which the arena plane would swamp.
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
        """SMALLEST thermal-region half-extents the config can draw.

        The conservative extent for checks that must hold for *every* episode -- the
        start location has to be on the plate even on the smallest draw.
        """
        return self._grad_interval("arena_lx")[0], self._grad_interval("arena_ly")[0]

    def _plate_temp_range(self) -> tuple:
        """``(min_lo, min_hi, max_lo, max_hi)``: the drawable ends of the plate's range.

        Both shapes are pinned to ``[min_temp, max_temp]`` and each end is itself an
        interval, so a config spans temperatures ``[min_lo, max_hi]`` at its most
        generous and ``[min_hi, max_lo]`` on the narrowest plate it can draw. Note the
        extent does not appear: randomizing ``arena_lx`` / ``arena_ly`` changes the
        plate's *steepness*, never the range it covers, so setpoint reachability is a
        question about these four numbers alone.
        """
        return self._grad_interval("min_temp") + self._grad_interval("max_temp")

    def _check_setpoint_reachable(self) -> None:
        """Check the setpoint interval against the plate temperatures the config draws.

        A setpoint outside ``[min_temp, max_temp]`` has no level set on the plate at
        all: :meth:`_temperature_at` clamps to the region, so the error saturates at the
        plate edge and the episode is unsolvable. Two strengths of that, since with both
        ends randomized the range differs per episode:

        - **Raises** when the setpoint can never be reached, i.e. it falls outside even
          the widest drawable range: ``min_lo <= setpoint.low <= setpoint.high <=
          max_hi`` is violated. Nothing about such a config is trainable.
        - **Warns** when it is merely not always reached -- inside the widest range but
          outside the narrowest, so some draws are solvable and some are not. That is a
          legitimate curriculum/ablation, just rarely what was meant.
        """
        min_lo, min_hi, max_lo, max_hi = self._plate_temp_range()
        s_lo, s_hi = self._setpoint
        if s_lo < min_lo or s_hi > max_hi:
            raise ValueError(
                f"setpoint=[{s_lo}, {s_hi}] falls outside every plate this config can "
                f"draw (temperatures reach [{min_lo}, {max_hi}]); require "
                f"min_temp.low <= setpoint.low <= setpoint.high <= max_temp.high."
            )
        if s_lo < min_hi or s_hi > max_lo:
            warnings.warn(
                f"setpoint=[{s_lo}, {s_hi}] leaves the narrowest plate this config can "
                f"draw ([{min_hi}, {max_lo}]); those episodes have no target level set "
                "on the plate and are unsolvable."
            )
        if min_hi >= max_lo:
            warnings.warn(
                f"min_temp (up to {min_hi}) can meet or exceed max_temp (down to "
                f"{max_lo}); such draws give a flat or inverted gradient."
            )
        if "gaussian" in self._shape_candidates and s_lo <= min_hi:
            warnings.warn(
                f"setpoint=[{s_lo}, {s_hi}] reaches min_temp (up to {min_hi}) on a "
                "gaussian plate, whose iso-setpoint ring diverges there; keep the "
                "setpoint strictly above min_temp."
            )

    def _static_target_xy(self) -> Optional[np.ndarray]:
        """The target point for this config, or ``None`` if it varies per episode.

        Only defined when the setpoint, the shape and every plate parameter are fixed;
        otherwise the goal is a per-episode draw and no single location describes it.
        Used purely for the constructor's readout -- the environment never needs a goal
        *point*, only the temperature error (see :meth:`Gradient.setpoint_xy`).
        """
        if self._setpoint[0] != self._setpoint[1]:
            return None
        if len(self._shape_candidates) != 1:
            return None
        # Every plate parameter is an interval, so "does this config vary?" is just
        # "does any interval have low != high?" -- no type sniffing needed.
        if any(low != high for low, high in self._grad.values()):
            return None
        shape_id = Gradient.sample_shape_id(self._shape_candidates, jax.random.key(0))
        params = Gradient.make_gradient(
            shape_id, **{name: jp.float32(low) for name, (low, _) in self._grad.items()}
        )
        return np.asarray(
            Gradient.setpoint_xy(shape_id, params, jp.asarray(self._setpoint[0]))
        )

    def _episode_target_xy(self, info: Mapping[str, Any]) -> tuple:
        """``(x, y)`` marker for one episode's goal, as plain floats (rendering only).

        A point on the level set ``T = info["setpoint"]`` of that episode's field -- the
        isotherm's nearest point to the plate centre on a linear plate, a point on the
        ring for a gaussian one. It is only a marker: the goal is the whole level set,
        and the ``render_trajectory`` view draws the full contour alongside it.
        """
        xy = Gradient.setpoint_xy(
            info["shape_id"], jp.asarray(info["temp_field"]), info["setpoint"]
        )
        xy = np.asarray(xy, dtype=np.float32)
        return float(xy[0]), float(xy[1])

    def _sensor_xy(self, data: mjx.Data) -> jp.ndarray:
        """Planar ``(x, y)`` of the thermosensory head body (temperature is read here)."""
        return self._get_body_pos(data, self._config.sensor_body)[: self.config.dim]

    def _body_xy(self, data: mjx.Data) -> jp.ndarray:
        """Planar position the *reward* is scored at (see ``config.reward_body``).

        ``centroid`` is the mean over all body segments -- the best rejection of the
        undulation, and the closest thing to "where the worm is". ``root`` is the
        mid-body segment (one lookup, still much quieter than the head) and ``head``
        reproduces the old head-scored behavior.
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

        The metric-side counterpart of the ``out_of_bounds`` termination, and
        deliberately a looser test than it: this is the single reward point (the body
        centroid, per ``reward_body``) against the bare ``info["region"]``, where the
        termination takes a ``margin`` and by default fires only once EVERY segment is
        outside. So a worm hanging half off the plate registers here and would not
        terminate there -- which is the point, since the metric exists to measure
        excursions that are no longer episode-ending. Scored at the reward point so it
        answers "was the worm off the plate", the same place ``success/in_band`` answers
        "was the worm on the isotherm".

        Note leaving is not a failure: the field decays smoothly off the plate (see
        ``outside_sigma``) so an excursion is recoverable, and with the termination off
        it costs only the weaker gradient out there. These metrics are diagnostics for
        how much of a run is spent in that weaker field, not a success criterion.
        """
        return jp.any(jp.abs(self._body_xy(data)) > info["region"])

    @staticmethod
    def _clamp_to_region(xy: jp.ndarray, info: Mapping[str, Any]) -> jp.ndarray:
        """Project a planar position onto *this episode's* thermal region.

        Inside the region this is the identity; outside it is the nearest point of the
        plate rectangle, which is what :meth:`_field_temp` evaluates the plate field at
        and measures the falloff distance from.
        """
        return jp.clip(xy, -info["region"], info["region"])

    @staticmethod
    def _field_temp(
        shape_id: jp.ndarray,
        params: jp.ndarray,
        region: jp.ndarray,
        ambient: jp.ndarray,
        sigma: jp.ndarray,
        xy: jp.ndarray,
    ) -> jp.ndarray:
        """The temperature field, plate plus falloff, at a continuous position ``xy``.

        Split out from :meth:`_temperature_at` so ``_init_info`` -- which needs the field
        before there is an ``info`` to read it from -- and the env share one definition
        rather than two that can drift.

        A shape (see :mod:`...gradients`) describes the *plate*: it is pinned to
        ``[min_temp, max_temp]`` over the region and, left alone, an unbounded shape like
        ``linear`` would keep ramping over the infinite arena plane. So off the plate the
        plate's anomaly is faded out instead::

            d      = distance from xy to the plate rectangle  (0 inside it)
            T(xy)  = ambient + (T_plate(proj(xy)) - ambient) * exp(-d^2 / (2 sigma^2))

        i.e. an isotropic gaussian decay toward ``ambient``, from the value on the
        nearest plate edge. Three properties this buys, in order of why they matter:

        - **A way home.** The gradient outside points back at the plate from every
          direction (``ambient`` is below every plate temperature), so leaving is a
          recoverable error rather than a lost episode. That is what let the
          ``out_of_bounds`` termination go.
        - **No preferred escape direction**, since the decay depends on ``xy`` only
          through the distance ``d``. A bare linear extension instead ramps forever one
          way and stays flat the other, rewarding one particular escape.
        - **The plate still spans exactly ``[min_temp, max_temp]``**, because the value
          being faded is the one on the plate edge. Fading the *unclamped* shape instead
          would make the field C1 across the boundary (the plate's own slope would carry
          through, the gaussian's being 0 at ``d = 0``) but would overshoot ``max_temp``
          just past the hot edge and reintroduce the ramp's preferred direction. The
          trade taken here is the other one: continuous but not smooth. The return
          gradient is ``|T_edge - ambient| * (d / sigma^2) * exp(-d^2/2 sigma^2)`` --
          zero exactly at the edge, peaking at ``d = sigma`` (9 C/cm off the hot edge on
          the defaults, 3 off the cold one, against the plate's own 2.5), gone by
          ``3 sigma``.

        The region is this episode's ``info["region"]``, the extent the field was fitted
        to, not the static upper bound: fading a randomized plate from its largest
        drawable size would let a small, steep draw ramp past ``[min_temp, max_temp]`` in
        the gap, breaking the invariant that a plate covers exactly its configured range.
        """
        proj = jp.clip(xy, -region, region)
        edge_temp = Gradient.evaluate(shape_id, params, proj)
        d2 = jp.sum(jp.square(xy - proj))
        return ambient + (edge_temp - ambient) * jp.exp(-d2 / (2.0 * sigma**2))

    def _temperature_at(self, xy: jp.ndarray, info: Mapping[str, Any]) -> jp.ndarray:
        """Temperature at the worm's exact (continuous) planar position ``xy``.

        This episode's field, plate and falloff both -- see :meth:`_field_temp` for the
        definition and :func:`default_config`'s ``outside_sigma`` / ``ambient_drop`` for
        the knobs.
        """
        return self._field_temp(
            info["shape_id"],
            info["temp_field"],
            info["region"],
            info["ambient_temp"],
            info["outside_sigma"],
            xy,
        )

    def _temp_error(self, data: mjx.Data, info: Mapping[str, Any]) -> jp.ndarray:
        """Absolute temperature error ``|T(body) - setpoint|`` at the reward point."""
        temp = self._temperature_at(self._body_xy(data), info)
        return jp.abs(temp - info["setpoint"])

    def _field_max_error(self, info: Mapping[str, Any]) -> jp.ndarray:
        """Largest ``|T - setpoint|`` reachable anywhere, for this episode's field.

        On the plate the extremes sit at the region corners for every shape implemented
        so far (a plane is extremal at a corner; a radial peak is coldest at the farthest
        point). Off it the field is a monotone fade from an edge value to ``ambient``
        (:meth:`_field_temp`), so it adds exactly one candidate: the asymptote
        ``|ambient - setpoint|``, which is where an escaped worm's error saturates. The
        max of the two bounds the error over the *whole plane*, so the normalized
        potential stays in [0, 1] without its clip ever binding.

        With a positive ``ambient_drop`` the asymptote always wins -- the outside is by
        construction colder than any plate temperature -- so enabling the ``progress``
        reward now normalizes against the escape error rather than the plate's own
        range, which is a real change in that term's per-degree slope (a factor
        ``|ambient - setpoint| / max plate error``, ~2.3x on the defaults). Pin
        ``progress.max_err`` if you want the old normalizer.

        Read at this episode's ``info["region"]``, so a randomized extent
        renormalizes the potential per episode rather than against the largest plate.
        """
        lx, ly = info["region"][0], info["region"][1]
        corners = jp.stack(
            [
                jp.stack([-lx, -ly]),
                jp.stack([-lx, ly]),
                jp.stack([lx, -ly]),
                jp.stack([lx, ly]),
            ]
        )
        temps = jax.vmap(lambda p: self._temperature_at(p, info))(corners)
        return jp.maximum(
            jp.max(jp.abs(temps - info["setpoint"])),
            jp.abs(info["ambient_temp"] - info["setpoint"]),
        )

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
        """The temperature readings the agent observes, most recent first.

        Returns shape ``(obs_history + 1,)``. Element 0 is the current reading -- the
        sensor state after any RC lag and measurement noise, as it stood ``obs_delay``
        control steps ago -- and element k is that same channel k control steps further
        back. With the default ``obs_history=0`` this is a single-element vector, i.e.
        the pre-history behavior.

        Both knobs are read offsets into the one ring buffer :meth:`step` writes: the
        delay picks the newest offset, the history walks back from it. The buffer stores
        readings *after* noise (see :meth:`step`), so a remembered sample is the value
        that was actually measured -- re-drawing noise per read would let the policy
        average the noise away over the history, and would mean the same measurement
        jitters as it ages.

        ``sensor_tau`` / ``obs_delay`` / ``obs_history`` / ``obs_noise_std`` are static
        config, so the shapes and offsets resolve at trace time.
        """
        del data
        offsets = jp.arange(self._obs_history + 1, dtype=jp.int32)
        read_idx = (info["hist_index"] - 1 - self._obs_delay - offsets) % self._buf_len
        return info["temp_history"][read_idx]

    def _init_info(self, rng: jax.Array) -> Dict[str, Any]:
        """Build the per-episode ``info`` dict (gradient, setpoint, start, buffers, rng).

        This is the ONE place an episode's randomness is drawn. Every knob -- the plate's
        shape and parameters, the worm's setpoint, its start and heading -- is sampled
        here from a resolved interval, and the field factory is then handed concrete
        numbers (see :mod:`vnl_playground.tasks.celegans.gradients`), so there is no
        second sampler to keep in step and no key threaded into a helper.

        Each draw gets its own key, split off the obs-noise stream so the gradient and
        noise keys are bit-identical to what they were before any of this was randomized
        -- and so the start stays independent of the plate *and* of the setpoint, which
        is what keeps where the worm spawns from correlating with where it has to get to.
        Later additions take their keys after the earlier ones (setpoint after start and
        heading, the outside falloff after the setpoint; the per-parameter plate keys
        split off ``grad_key``) so that adding an axis leaves every existing stream
        bit-identical.
        """
        grad_key, stream_key = jax.random.split(rng)
        stream_key, noise_key = jax.random.split(stream_key)
        stream_key, start_key, rot_key = jax.random.split(stream_key, 3)
        stream_key, setpoint_key = jax.random.split(stream_key)
        stream_key, outside_key = jax.random.split(stream_key)

        # The plate: one key per parameter (so a deterministic one does not shift the
        # others' draws) plus one for the shape choice, then straight into the factory
        # by keyword -- `_GRADIENT_PARAMS` are exactly `make_gradient`'s arguments.
        grad_keys = jax.random.split(grad_key, len(_GRADIENT_PARAMS) + 1)
        plate = {
            name: sample_interval(self._grad[name], key)
            for name, key in zip(_GRADIENT_PARAMS, grad_keys)
        }
        shape_id = Gradient.sample_shape_id(self._shape_candidates, grad_keys[-1])
        params = Gradient.make_gradient(shape_id, **plate)
        region = jp.stack([plate["arena_lx"], plate["arena_ly"]]).astype(jp.float32)

        # The falloff off the plate. `ambient_drop` is in plate spans, so the ambient
        # temperature is derived from THIS episode's drawn range -- a randomized
        # min/max_temp keeps the same relative outside contrast rather than drifting
        # toward or past it.
        outside_keys = jax.random.split(outside_key, len(_OUTSIDE_PARAMS))
        outside = {
            name: sample_interval(self._outside[name], key)
            for name, key in zip(_OUTSIDE_PARAMS, outside_keys)
        }
        ambient = plate["min_temp"] - outside["ambient_drop"] * (
            plate["max_temp"] - plate["min_temp"]
        )

        setpoint = sample_interval(self._setpoint, setpoint_key)
        if self._min_start_err > 0.0:
            # Rejection-sample the spawn so the worm never starts inside (or within a
            # band of) its target isotherm -- see `min_start_error_eps`. Drawing the
            # candidates from splits of `start_key` keeps every other stream untouched.
            cand_keys = jax.random.split(start_key, _START_CANDIDATES)
            cands = jax.vmap(
                lambda k: sample_intervals((self._init_x, self._init_y), k)
            )(cand_keys)
            errs = jp.abs(
                jax.vmap(
                    lambda p: self._field_temp(
                        shape_id,
                        params,
                        region,
                        ambient,
                        outside["outside_sigma"],
                        p,
                    )
                )(cands)
                - setpoint
            )
            ok = errs >= self._min_start_err
            # First qualifying candidate, or -- if a config rejects all of them -- the
            # farthest one, which is the best available rather than a silent violation.
            idx = jp.where(jp.any(ok), jp.argmax(ok), jp.argmax(errs))
            start_xy = cands[idx]
        else:
            start_xy = sample_intervals((self._init_x, self._init_y), start_key)
        start_rot = sample_interval(self._init_rot, rot_key)
        return {
            "start_xy": start_xy,
            "start_rot": start_rot,
            "setpoint": setpoint,
            "temp_field": params,
            "shape_id": shape_id,
            # This episode's plate half-extents (Lx, Ly): the field's falloff origin and
            # the potential's normalizer both read it, so they track a randomized extent
            # instead of its static upper bound.
            "region": region,
            # The falloff off that plate: the gaussian width in cm, and the temperature
            # it decays to (derived above from this episode's plate range). Stored per
            # episode so `_temperature_at` -- and rendering, which reads `info` -- see
            # exactly the field the worm sensed.
            "outside_sigma": outside["outside_sigma"],
            "ambient_temp": ambient.astype(jp.float32),
            "rng": stream_key,  # persistent obs-noise stream
            "noise_key": noise_key,  # refreshed each step
            # Ring buffer of past sensor readings, shared by the obs delay and the obs
            # history (see __init__ for its length).
            "temp_history": jp.zeros(self._buf_len, dtype=jp.float32),
            "hist_index": jp.asarray(0, dtype=jp.int32),
            "sensor_state": jp.asarray(0.0, dtype=jp.float32),  # RC-lag filtered temp
            "prev_err": jp.asarray(0.0, dtype=jp.float32),  # progress-reward baseline
            # Per-episode normalizer for the progress potential (see _field_max_error).
            "max_err": jp.asarray(0.0, dtype=jp.float32),
            # Accumulated thermal dose (stress integrated over time) and the run of
            # consecutive control steps spent inside the success band.
            "dose": jp.asarray(0.0, dtype=jp.float32),
            "in_band_steps": jp.asarray(0, dtype=jp.int32),
            # Latched "has held the band for `success.hold_steps` at some point this
            # episode". Latched rather than instantaneous because nothing terminates on
            # it any more: without the latch the metric would report where the worm is
            # now, not whether it ever got there, and a worm that reached the isotherm
            # and drifted off would log as a failure.
            "reached": jp.asarray(False),
            # The RISING EDGE of `reached`: true on the single step the latch closes,
            # false everywhere else (including every later step of a successful
            # episode). That one-shot form is what makes a per-episode success FLAG
            # possible under a wrapper that SUMS metrics over an episode -- see
            # `_in_band_bonus`, where it is logged.
            #
            # The obvious alternative -- log `reached` only on the last step, gated on
            # `done` -- does not work here, and not by a little: nothing in the default
            # config terminates, so episodes end on the TIME LIMIT, which brax's
            # EpisodeWrapper applies after `step` returns (it ORs its own truncation into
            # `state.done` around the inner env). The `done` visible inside this env is
            # therefore 0 on every step of a truncated episode, and a `done`-gated flag
            # would report a 0% success rate no matter how well the worm tracked.
            "just_reached": jp.asarray(False),
            # The same pair for the LOOSER criterion: `entered` latches on the first step
            # inside the band at all -- no hold -- and `just_entered` is its rising edge.
            # That is the band the `in_band` reward is paid on, so the two flags bracket
            # the run: `entered` says the worm found the isotherm, `reached` says it could
            # stay on it. Expect `entered` to move first (and much earlier) in training,
            # which is what makes it worth logging separately rather than inferring it
            # from a nonzero in-band step count.
            #
            # Deliberately NOT seeded from the spawn the way `in_band_steps` is: the flags
            # are accumulated over `step` only (the eval wrapper zeroes reset's metrics),
            # so latching at reset would consume the rising edge before anything could
            # record it and a worm that spawned in the band would log as never entering
            # it. Left false, the first step re-detects the band and fires normally.
            "entered": jp.asarray(False),
            "just_entered": jp.asarray(False),
            # The same three, for being OFF THE PLATE (see `_off_plate`): the
            # instantaneous state, the "ever left this episode" latch and its rising
            # edge. Kept in info rather than recomputed by each reader so the metric,
            # the latch and any future cost all test the boundary once, at the same
            # point, on the same step. `off_plate` is genuinely seeded at reset (unlike
            # the latches, which must not consume their own edge there) because it is a
            # state, not an event: a start out in the falloff should read as off-plate on
            # frame 0.
            "off_plate": jp.asarray(False),
            "left_plate": jp.asarray(False),
            "just_left_plate": jp.asarray(False),
            # Wall contact, on the same state / latch / edge pattern as the boundary
            # above (all zero when unfenced): the contact state and its force in body
            # weights, how many contact points, whether contact STARTED this step (so a
            # sum counts distinct collisions, not steps spent leaning), and the episode
            # latch with its rising edge. `touching_wall` is seeded from the spawn in
            # `reset`; the latches are not, for the reason `entered` gives above.
            "touching_wall": jp.asarray(False),
            "wall_force": jp.asarray(0.0, dtype=jp.float32),
            "wall_contacts": jp.asarray(0, dtype=jp.int32),
            "wall_onset": jp.asarray(False),
            "ever_hit_wall": jp.asarray(False),
            "just_hit_wall": jp.asarray(False),
            "prev_action": self.null_action(),
            "action": self.null_action(),
        }

    def null_action(self) -> jp.ndarray:
        """Return zero action."""
        return jp.zeros(self.action_size)

    # ------------------------------------------------------------- env interface
    def reset(self, rng: jax.Array) -> mjx_env.State:
        """Reset the environment: sample a gradient and place the worm at the start.

        Args:
            rng: Random number generator key.

        Returns:
            mjx_env.State: The initial environment state.
        """
        info = self._init_info(rng)

        data = mjx.make_data(
            self.mj_model,
            impl=self._config.mujoco_impl,
            naconmax=self._config.naconmax,
            njmax=self._config.njmax,
        )
        # Place the worm at this episode's start by writing the planar root slide joints
        # and the heading hinge. With init_x/init_y/init_rot all fixed at 0 this
        # reproduces the model's own origin spawn exactly; with bounds it is where the
        # uniform samples landed. The root z stays 0 (the spawn height is the `init_z`
        # frame offset applied in add_worm).
        # NOTE: _set_root ends in mjx.forward, which is required either way --
        # mjx.make_data does not populate xpos/xmat, so without it every position read
        # below (sensor, centroid, origin, proprioception) would see zeros.
        data = self._set_root(
            data,
            pos=(info["start_xy"][0], info["start_xy"][1], 0.0),
            rot=info["start_rot"],
        )

        # Prefill the ring buffer (delay + history) and settle the sensor at the initial
        # (head-sensed) temperature. The prefill is the clean temperature: the episode
        # opens with the worm at rest, so its "memory" of the steps before t=0 is a flat
        # history at the true starting temperature rather than a stack of noise samples.
        init_temp = self._temperature_at(self._sensor_xy(data), info)
        info["temp_history"] = jp.full_like(info["temp_history"], init_temp)
        info["sensor_state"] = init_temp
        # Potential normalizer for this episode's field, then the baseline error so the
        # first-step progress reward is exactly 0. Both read at the reward point (the
        # body), not the head, matching what the term will measure.
        info["max_err"] = self._field_max_error(info)
        info["prev_err"] = self._temp_error(data, info)
        # Seed the in-band counter from the spawn state, so frame 0 reports the band it
        # is actually in rather than a zero that step() only corrects on frame 1. Moot
        # under the default `min_start_error_eps` (which forbids spawning in the band),
        # but keeps `in_band` / `success/in_band` honest when that constraint is off.
        info["in_band_steps"] = jp.astype(
            info["prev_err"] < self._success_eps, jp.int32
        )
        # Same idea for the boundary state: report the plate the worm actually spawned
        # on. The `left_plate` latch is deliberately NOT seeded from it -- see
        # `_init_info`.
        info["off_plate"] = self._off_plate(data, info)
        # Wall contact, already resolved by `_set_root`'s forward.
        contacts, force = self._wall_contact_state(data)
        info["wall_contacts"], info["wall_force"] = contacts, force
        info["touching_wall"] = contacts > 0

        metrics: Dict[str, Any] = {}
        obs = self._get_obs(data, info)
        # Terminations first so the termination_bonus reward can read their flags.
        done = self._is_done(data, info, metrics)
        reward = self._get_reward(data, info, metrics)

        return mjx_env.State(data, obs, reward, jp.astype(done, float), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        """Step the environment forward by one control step.

        Args:
            state: Current environment state.
            action: Action to apply.

        Returns:
            mjx_env.State: The new environment state after stepping.
        """
        n_steps = int(self._config.ctrl_dt / self._config.sim_dt)
        data = mjx_env.step(self.mjx_model, state.data, action, n_steps)

        info = state.info
        info["prev_action"] = info["action"]
        info["action"] = action

        # Advance the obs-noise rng stream.
        rng, noise_key = jax.random.split(info["rng"])
        info["rng"] = rng
        info["noise_key"] = noise_key

        # Sensor response: first-order thermal lag (RC low-pass) toward the true head
        # temperature, then push this step's *reading* into the ring buffer the delay
        # and history read from. Measurement noise is added on the way in, not on the
        # way out, so a sample is drawn once and then remembered as measured;
        # ``sensor_state`` itself stays clean, since noise is readout error and must not
        # feed back into the filter's recursion.
        true_temp = self._temperature_at(self._sensor_xy(data), info)
        if self._rc_lag:
            info["sensor_state"] = info["sensor_state"] + self._rc_coeff * (
                true_temp - info["sensor_state"]
            )
        else:
            info["sensor_state"] = true_temp
        reading = info["sensor_state"]
        if self._obs_noise_std > 0.0:
            reading = reading + self._obs_noise_std * jax.random.normal(
                info["noise_key"], ()
            )
        idx = info["hist_index"]
        info["temp_history"] = info["temp_history"].at[idx].set(reading)
        info["hist_index"] = (idx + 1) % self._buf_len

        # Interoceptive state, updated before obs/terminations read it: integrate the
        # thermal dose, and advance the run of consecutive in-band steps (reset to 0 the
        # moment the body leaves the band, so `hold_steps` means *consecutive*).
        info["dose"] = info["dose"] + self._thermal_stress(data, info) * self.ctrl_dt
        in_band = self._temp_error(data, info) < self._success_eps
        info["in_band_steps"] = jp.where(in_band, info["in_band_steps"] + 1, 0).astype(
            jp.int32
        )
        was_reached = info["reached"]
        info["reached"] = jp.logical_or(
            was_reached, info["in_band_steps"] >= self._success_hold
        )
        # Rising edge of the latch: true on exactly one step of a successful episode,
        # never on an unsuccessful one. Summed over the episode it is the 0/1 success
        # flag `success/reached_setpoint` logs.
        info["just_reached"] = jp.logical_and(
            info["reached"], jp.logical_not(was_reached)
        )
        # Same latch and edge for the no-hold criterion (`success/entered_band`). Reads
        # the counter rather than the local `in_band` so both flags and the reward all
        # test the band through `in_band_steps`, which `reset` also seeds.
        was_entered = info["entered"]
        info["entered"] = jp.logical_or(was_entered, info["in_band_steps"] > 0)
        info["just_entered"] = jp.logical_and(
            info["entered"], jp.logical_not(was_entered)
        )
        # And the boundary, latched the same way: `off_plate` is where the worm is now,
        # `left_plate` whether it was ever out there, `just_left_plate` the one-shot edge
        # the per-episode metric sums.
        info["off_plate"] = self._off_plate(data, info)
        was_left = info["left_plate"]
        info["left_plate"] = jp.logical_or(was_left, info["off_plate"])
        info["just_left_plate"] = jp.logical_and(
            info["left_plate"], jp.logical_not(was_left)
        )
        # Wall contact. `wall_onset` fires when contact BEGINS (against the previous
        # step, not a latch), so it counts collisions rather than steps in contact.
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
        ..., T_{t-obs_history} - setpoint, dose / dose_scale]``. The leading block is the
        same self-state prefix the other walker tasks concatenate (see e.g.
        :mod:`vnl_playground.tasks.rodent.bowl_escape`); the thermosensory block follows
        it, newest temperature first and dose last, so a given index inside that block
        keeps its meaning when ``obs_history`` changes.

        The touch sensors (``config.touch_sensors``; by default a left/right pair per
        segment plus the two body tips) are exteroceptive, so they sit here rather than
        in ``proprioception``: on a fenced plate they are the only way the worm can tell
        it has hit something. Each carries a tonic substrate load and rises ~2.3x on the
        side meeting an obstacle, with the pair localizing the hit -- see
        :mod:`...consts` for the measured separation. They are included whether or not
        the walls exist, since the sensor set belongs to the body, not the arena.

        Note the collision *cost* is computed from mjx's contact table instead,
        deliberately: this is the noisy channel the policy feels, not the ground truth
        it is charged against.

        ``origin`` is the world origin expressed in the root frame, so its bearing and
        length together encode the worm's world position *and* heading. That is
        allocentric content in egocentric form -- useful for checking whether learning is
        limited by partial observability, but it is not a signal the animal has, so a run
        meant to stand up biologically should drop it.

        The temperature is reported *relative to the setpoint*, signed, rather than as
        an absolute value. That matches the biology -- AFD's response threshold is
        plastic and tracks the cultivation temperature over hours, so the animal's
        sensory representation is already referenced to its memorized setpoint rather
        than to an absolute scale -- and it is what keeps this observation sufficient
        once the setpoint is randomized. Passing absolute temperature would then force a
        second channel carrying the setpoint, i.e. the same information with an extra
        input and a subtraction for the network to learn. The sign matters: it tells the
        worm which side of the isotherm it is on.

        The dose belongs in the observation because it is hidden state that (once
        ``thermal_dose`` is enabled) determines termination -- a policy that cannot see
        it has no way to predict when the episode ends, and the value function inherits
        that noise. Note that under
        :class:`~vnl_playground.tasks.wrappers.HighLevelWrapper` this is the *entire*
        input to the high-level policy.

        Args:
            data: The simulation data.
            info: State info dictionary.

        Returns:
            OrderedDict with a ``state`` key wrapping ``task_obs`` and ``proprioception``.
        """
        task_obs = jp.concatenate(
            [
                info["prev_action"],
                self._get_kinematic_sensors(data),
                # Exteroceptive, hence here and not in proprioception.
                self._get_touch_sensors(data),
                # self._get_origin(data),
                self._sense_temperature(data, info) - info["setpoint"],
                jp.reshape(info["dose"] / float(self._config.thermal.dose_scale), (1,)),
            ]
        )
        obs = collections.OrderedDict(
            task_obs=task_obs,
            proprioception=self._get_proprioception(data, info, flatten=False),
        )
        return collections.OrderedDict(state=obs)

    # ------------------------------------------------------------------ rewards
    @staticmethod
    def _proximity(err, max_err, mode="linear", exp_scale=2.0):
        """Shaping potential in [0, 1]: 1 at the setpoint, 0 at ``max_err``.

        ``linear`` has a constant slope, so guidance is as strong at 5 degrees of error
        as at 0.5. ``gaussian`` is a bump of width ``exp_scale`` centred on the
        setpoint, whose slope decays away from it (kept for ablation).

        NOTE for non-linear fields: on a planar gradient ``err`` is proportional to
        distance, so the linear potential is linear in space too. On a radial
        (gaussian) field ``1 - err/max_err`` is itself gaussian in space and its slope
        does vanish far from the peak -- when you start using those, normalize by
        ``||grad T||`` here to recover uniform spatial guidance.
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

        ``reward = weight * (phi(err_t) - phi(err_{t-1}))``. Positive when the worm
        closes on the isotherm, negative when it retreats. Being a difference of a
        potential it telescopes over any trajectory to ``phi_final - phi_start``
        regardless of length, so it cannot be farmed by loitering just outside the
        success region, and ``weight`` bounds the dense channel for a whole episode.

        ``max_err <= 0`` uses this episode's auto normalizer (:meth:`_field_max_error`),
        which keeps the potential -- and therefore ``weight`` -- meaningful when the
        gradient steepness changes. Pass a fixed value to pin it.

        Measured at ``config.reward_body`` (the body centroid by default), NOT at the
        thermosensory head: the head's gait sweep swings its temperature by ~0.01-0.03
        degrees per control step against a net progress of ~0.0025-0.0075, so scoring
        there drowns the signal in undulation.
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

        A soft replacement for the old ``too_far`` termination: it pushes back toward
        tolerable temperatures instead of ending the episode at a cliff edge, so the
        down-gradient excursions that real worms make while searching stay affordable.
        The dose it integrates is accumulated (and observed) whatever this weight is.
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

        ``reward = weight * exp(-(err / exp_scale)^2 / 2)``, a per-step *level*: the
        default dense channel. ``exp_scale`` is the width in degrees and should be set
        near the typical start error so the gaussian's steepest region covers the
        approach (see ``default_config``).

        NOTE: being a positive per-step reward it is farmable by loitering just outside
        the success region, since terminating forfeits the remaining per-step reward.
        The ``reached_setpoint`` termination bonus has to exceed ``weight / (1 - gamma)``
        to close that -- see the ordering note in ``default_config``. The non-farmable
        alternative is the potential-based ``progress`` term.

        Measured at ``config.reward_body`` (the body centroid by default), NOT at the
        thermosensory head, so the reward tracks where the worm is rather than the
        head's gait sweep.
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
        """Configurable terminal reward/penalty per termination.

        ``bonuses`` maps termination names to a reward added on the step that
        termination fires (positive = bonus, e.g. reaching the setpoint; negative =
        penalty, e.g. falling off). Because it reads the termination flags written by
        ``_is_done`` (which runs before ``_get_reward`` in both reset and step), the
        bonus is applied exactly once, on the terminating step.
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

        Pays ``weight`` on every control step with ``|T(body) - setpoint| <
        success.epsilon``, from the first such step. No hold requirement, by design --
        see the config note: a payout gated on N consecutive steps is farmable by
        leaving and re-entering to re-arm it, whereas a per-step stream has nothing to
        re-arm. ``success.hold_steps`` therefore governs the metric and the optional
        termination only, never this.

        Reads ``in_band_steps > 0`` rather than recomputing the error, which is the same
        test: ``step`` advances that counter with exactly this comparison (and ``reset``
        seeds it from the spawn), so the band paid for is the band scored, by
        construction.

        Also the single place the ``success/*`` metrics are written, so they exist
        whether or not the ``reached_setpoint`` termination is enabled and whether or
        not this term's weight is zero (a zero weight still logs, it just pays nothing).

        All four are written per step and then SUMMED over the episode by brax's
        EvalWrapper, with the evaluator additionally dividing any name containing
        ``per_step`` by the episode length before averaging over episodes. That
        aggregation is what each metric is shaped for, so read them as:

        - ``success/in_band`` -- instantaneous occupancy, summing to the NUMBER OF STEPS
          spent inside the band this episode.
        - ``success/in_band/per_step`` -- the same indicator, divided by the episode
          length on the way out: the FRACTION OF TIME spent inside the band, in [0, 1].
          Episodes are only equally weighted in the mean because of that division; the
          unnormalized count above is dominated by the long ones.
        - ``success/entered_band`` -- a ONE-SHOT flag, the rising edge of
          ``info["entered"]``: fires once on an episode that was ever inside the band at
          all, so its mean is the FRACTION OF EPISODES that found the isotherm. No hold
          requirement, i.e. exactly the band this term pays on.
        - ``success/reached_setpoint`` -- the same construction on the strict criterion
          (``info["just_reached"]``, the rising edge of the ``hold_steps`` latch this
          time), so its mean is the fraction of episodes that could STAY on the isotherm.
          It is the one the optional ``reached_setpoint`` termination fires on.

        The two flags bracket the run and are worth reading together: `entered` without
        `reached` is a worm that crosses the isotherm and sails past it, which is a
        tracking problem, not a navigation one.

        Both are the rising edge rather than the latch itself for the same reason: a
        summed latch reads as "steps since first success", an episode-length-weighted
        quantity that only looks like a success rate. And an edge rather than a
        ``done``-gated read because nothing here terminates -- see the note in
        ``_init_info``.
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

        Pairs with ``wall_impact``, which prices the same event by force; this term is
        what discourages *leaning*, which that one's dead zone makes nearly free.

        Also logs the contact rate (``collisions/in_contact`` steps touching,
        ``wall_hits`` onsets, ``ever_hit_wall`` a per-episode flag, ``wall_contacts``
        contact points) and the touch vector's norm and peak. Prefer the peak: the norm
        buries a two-segment spike in 52 sensors' baseline.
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
        contact normal force in body weights. The Hill squash is quadratic near zero, so
        a graze scores 0.06 where a matched sigmoid would give 0.13, and it bounds the
        per-step cost at ``weight``.

        Args:
            force_scale: Force scoring 0.5, in body weights; the measured median hit.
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

        The base class logs one metric per ENABLED termination, which is the right rule
        for terminations and the wrong one for these: leaving the plate is not an episode
        ending here (``out_of_bounds`` is off by default -- see ``termination_criteria``),
        so its metrics cannot ride on a termination flag or they would vanish exactly in
        the configuration that needs them. Logged here rather than from a reward term
        because no reward reads the boundary either, and this hook is the one place that
        runs on every reset and step regardless of what the config enables.

        The three mirror the ``success/*`` set, and aggregate the same way (summed over
        the episode; ``per_step`` divided by its length):

        - ``region/off_plate`` -- occupancy, summing to the NUMBER OF STEPS off the plate.
        - ``region/off_plate/per_step`` -- the % OF TIME off the plate, in [0, 1].
        - ``region/left_plate`` -- the ONE-SHOT flag (the rising edge of the latch), so
          its mean is the % OF EPISODES that ever left the plate.

        The pair reads like the success pair: ``left_plate`` near 1 with a small
        ``off_plate/per_step`` is a worm that oversteps the edge and comes back, which
        the off-plate gradient is built to allow; both near 1 is a worm that lives out
        in the falloff, where the field is weak and the setpoint isotherm's off-plate
        continuation is reachable -- worth knowing before reading a success rate.
        """
        done = super()._is_done(data, info, metrics)
        metrics["region/off_plate"] = metrics["region/off_plate/per_step"] = jp.astype(
            info["off_plate"], float
        )
        metrics["region/left_plate"] = jp.astype(info["just_left_plate"], float)

        return done

    @_registry.termination("reached_setpoint")
    def _reached_setpoint(self, data, info) -> bool:
        """Success: the body held within ``epsilon`` of the setpoint for ``hold_steps``.

        Reads the consecutive in-band counter advanced in :meth:`step` (``epsilon`` is
        applied there, to the reward-point error). Requiring a run of steps turns the
        task from "brush across the isotherm once" into isothermal *tracking*, and
        closes the exploit where a single head flick through the band ends the episode
        with the body still outside it. ``hold_steps`` of 0 or 1 both reduce to
        terminating on first contact.

        OFF by default -- success is the per-step ``in_band`` reward and the
        ``success/*`` metrics instead. Takes no arguments: epsilon and hold_steps come
        from ``config.success``, the same values the reward and the metrics use, so
        re-enabling this cannot silently score a different band than it pays for.
        """
        del data
        return info["reached"]

    @_registry.termination("thermal_dose")
    def _thermal_dose(self, data, info, max_dose) -> bool:
        """Gave up: accumulated thermal dose exceeded ``max_dose``.

        The graded counterpart of the old ``too_far`` cliff -- the worm may go as cold
        or as hot as it likes, but not for arbitrarily long. Not enabled by default;
        add a ``thermal_dose`` entry to ``termination_criteria`` to switch it on (and
        give it a ``termination_bonus`` entry if you want a penalty with it).
        """
        del data
        return info["dose"] > max_dose

    @_registry.termination("out_of_bounds")
    def _out_of_bounds(self, data, info, margin, require_all_bodies=True) -> bool:
        """Left the thermal region: outside ``|x| > Lx + margin`` / ``|y| > Ly + margin``.

        OFF by default. The arena is an infinite plane, so this was never a physical
        edge -- it was a cliff at an invisible task-level rectangle, and it fired on a
        worm that had merely wandered, at a point where the (then flat-clamped) field
        gave it nothing to navigate back with. The field now decays isotropically off the
        plate instead (:meth:`_field_temp`), which turns leaving into a recoverable
        navigation error, so there is no longer anything for this to protect against.

        Still registered: add ``out_of_bounds`` back to ``termination_criteria`` to
        re-enable it (and a matching ``termination_bonus`` entry for a penalty). With
        ``require_all_bodies`` the episode ends only once *every* segment is outside, so
        a worm hanging half off the plate keeps going and a head flick across the
        boundary costs nothing; otherwise the reward point alone is tested.

        The boundary is this episode's ``info["region"]``, so with a randomized
        extent the worm has to stay on the plate it was actually given.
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

        Row/column convention (verified empirically, and silently mirror-inverting if
        got wrong): the column index increases with world **+x**, and the row index
        increases with world **-y** -- i.e. row 0 is the ``+y`` edge, the usual image
        convention, matching ``plt.imshow(origin="upper")``.

        The image composites three things: the arena material's own two greys in a
        coarse checker (so ``alpha=0`` reproduces the plain floor), the temperature
        colour blended over them by ``alpha``, and a brightness modulation on the same
        checker plus a fainter sub-checker. The two checker scales exist because one
        static texture has to serve both the whole-plate overhead view and a tracking
        camera zoomed to ~2 mm: the coarse cells read at arena scale, the fine ones
        provide landmarks when zoomed in far enough that a coarse cell fills the frame.

        The image spans :meth:`_field_extent` -- the plate *and* its falloff -- because
        the worm can now go there and the field it senses out there is real. Both
        ``resolution`` and ``cells`` are specified against the PLATE and scaled up with
        that extent here, so a texel and a checker cell keep the size in *cm* they had
        when the floor stopped at the plate. Growing the image without them is what makes
        the checker coarsen and the worm look small against it under a zoomed camera.
        """
        plate_lx, plate_ly = self._region_extent()
        lx, ly = self._field_extent()
        scale = max(lx / plate_lx, ly / plate_ly)
        cells = int(round(max(int(cells), 1) * scale))
        n = int(round(int(resolution) * scale))
        xs = np.linspace(-lx, lx, n, endpoint=False) + lx / n
        ys = np.linspace(ly, -ly, n, endpoint=False) - ly / n
        gx, gy = np.meshgrid(xs, ys)  # (n, n): axis 1 -> +x, axis 0 -> -y
        # Sampled through _temperature_at, not Gradient.evaluate, so the texture shows
        # the field the worm actually senses -- this episode's plate plus its gaussian
        # falloff. That matters once the extent is randomized: the floor is baked at the
        # largest drawable extent, and the band between this episode's plate edge and
        # that is exactly where a raw evaluation would paint temperatures the worm can
        # never sense (a linear field ramping on past min/max_temp).
        temps = np.asarray(
            jax.vmap(lambda p: self._temperature_at(p, info))(
                jp.asarray(np.stack([gx.ravel(), gy.ravel()], axis=-1))
            )
        )
        # Colour-normalize over the PLATE only, so the halo's colder-than-cold tail does
        # not compress the plate itself into the top of the ramp; the tail saturates at
        # the cold end instead, which is what it means.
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

        The edge is no longer a boundary in any mechanical sense -- nothing terminates
        there and the field continues past it (:meth:`_field_temp`) -- but it is still
        where the gradient stops being the plate's and starts being the falloff, so
        watching the worm cross it is worth being able to do. A dotted line rather than a
        solid one because the spacing is the readable quantity: at
        :data:`_BOUNDARY_SITE_SPACING` worm lengths the dots merge into a line at arena
        scale and separate into individual beads on a camera zoomed to the worm, where
        they double as a distance scale.

        Added to the render-only spec copy (so the environment's own model, its contacts
        and its observations are untouched) in :data:`_BOUNDARY_SITE_GROUP` (so
        :meth:`render` can toggle them independently of the worm marker), and placed at
        ``region`` -- THIS episode's plate, not the static upper bound, so a randomized
        extent draws the edge the worm actually has.
        """
        lx, ly = float(region[0]), float(region[1])
        spacing = _BOUNDARY_SITE_SPACING * self._worm_length
        n_x = max(int(round(2.0 * lx / spacing)), 1)
        n_y = max(int(round(2.0 * ly / spacing)), 1)
        # Thin both axes by the same factor if the perimeter would blow past the cap, so
        # the dots stay evenly spaced (a per-axis cap would make x and y disagree).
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

        Everything happens on a copy of the spec, so the environment's own spec,
        ``mj_model`` and ``mjx_model`` are untouched and rollouts are unaffected --
        this is only ever called from :meth:`render`. (Shrinking a plane is visual-only
        regardless: planes are infinite half-spaces for collision in both MuJoCo and
        MJX, so contacts and resting height do not depend on the rendered size. There
        is still no reason to mutate shared state.)

        Colouring the floor geom itself, rather than covering it with a grid of tile
        geoms, means the texture resolution is decoupled from per-frame cost: a 1024
        texture over a +/-2 cm plate is ~0.04 mm per texel, against ~0.8 mm tiles
        before, and costs zero geoms per frame instead of ``grid_resolution ** 2``.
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

        # Dimensions come from the image, not from `tex_resolution`: the texture is
        # sized against the plate and scaled up to cover the falloff at the same
        # texels-per-cm (see `_field_texture`), so only the image knows how big it is.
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
        # Pull the near clipping plane in. MuJoCo puts it at `stat.extent *
        # vis.map.znear`, which on this arena-scale model is 0.4 mm -- and the zoomed
        # worm cameras (`top`, `close_profile`) sit 0.4 mm above the animal, so the near
        # plane lands *in* the scene: the floor under the camera and the near half of
        # every marker get sliced away, leaving a dark band and crescent-shaped beads.
        # Nothing here is thicker than a worm, so a near plane 100x closer costs no
        # visible depth precision.
        model.vis.map.znear = _RENDER_ZNEAR_FRACTION
        return model

    @staticmethod
    def _temperature_colors(
        temps: np.ndarray,
        alpha: float,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> np.ndarray:
        """Map temperatures to a saturated blue->red RGBA (in [0, 1]).

        Normalized over the min/max of ``temps``, or over ``vmin`` / ``vmax`` when given
        -- pass the plate's own range to keep the off-plate falloff from compressing it
        (values outside saturate at the ends). Uses a steep ramp centered at the
        midpoint so the field reads as mostly blue (cold) on one side and red (warm)
        on the other with only a thin transition band -- no washed-out white middle.
        Dependency free (no matplotlib) so rendering never fails on a missing colormap.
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

        ``None`` / ``"overhead"`` -> a free top-down MjvCamera framing the whole arena
        (the worm is drawn as a marker there). Any other value (a camera name/id such
        as ``"track-worm"``) is passed through and treated as a zoomed/tracking view,
        where the worm marker is omitted so the body/gait is visible.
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
        camera: Optional[Union[str, int, Sequence]] = None,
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
        fps: Optional[float] = None,
        vid_path: Optional[str] = None,
    ) -> List[np.ndarray]:
        """Render a rollout with the thermal gradient painted onto the floor.

        The field is baked into a texture on the floor geom itself (blue = cold, red =
        warm) rather than drawn as an overlay of tile geoms, so the plate is colored
        *and* keeps a real checker, at a resolution independent of per-frame cost.
        A green marker sits on the target level set ``T = setpoint`` (a point on it --
        the goal is the whole isotherm/ring, see :meth:`_episode_target_xy`) and a black
        one at the worm (the ~mm worm is otherwise sub-pixel at arena scale). When
        ``annotate`` is set, each frame is
        captioned with the episode step, per-step reward, cumulative reward,
        ``current_temp / setpoint``, and any terminations that have fired.

        Rendering uses a private copy of the spec with the floor shrunk to the field;
        the environment's own model is untouched, so this cannot affect a rollout. The
        floor covers the plate and the falloff around it (:meth:`_field_extent`), so a
        worm that leaves the plate is still drawn over the field it is sensing; beyond
        that the field is flat at ambient and nothing is drawn. White beads spaced half a
        worm length apart mark the plate edge itself (:meth:`_add_boundary_sites`), which
        is otherwise invisible now that nothing happens there.

        Args:
            trajectory: Sequence of single-environment states (one per control step),
                e.g. from a rollout. The gradient parameters are read from
                ``trajectory[0].info`` and assumed constant across the episode.
            height, width: Frame size in pixels.
            camera: Camera name/id, or a list of them for side-by-side views tiled
                horizontally. ``None`` / ``"overhead"`` is a top-down whole-arena view
                (worm drawn as a marker); a named camera like ``"track-worm"`` is a
                zoomed/tracking view showing the actual worm body. Example:
                ``["overhead", "track-worm"]`` for arena + gait side by side. Each view
                is ``width`` px wide, so the composed frame is ``width * n_cameras``.
            scene_option: Optional MjvOption for the scene.
            annotate: Overlay the text stats described above.
            overlay_gradient: Paint the thermal field onto the floor. When False the
                environment's own model is used as-is (full-size checkered arena).
            grid_resolution: Coarse checker cells across the PLATE. 48 over a ±2 cm plate
                is a ~0.8 mm cell, i.e. about one worm length -- readable in the overhead
                view. The texture also covers the falloff around the plate and adds cells
                for it at the same cell size, so this fixes the cell size in cm whatever
                the field extent. This no longer costs anything per frame.
            overlay_alpha: How far the temperature colour is blended over the arena's
                own checker greys (0 = plain floor, 1 = pure temperature colour).
            grid_checker: Brightness contrast of the checker, as a fraction of the cell
                colour (0 disables).
            tex_resolution: Texels across the PLATE. 1024 over ±2 cm is ~0.04 mm/texel,
                sharp even on a camera zoomed to the worm; like ``grid_resolution`` the
                image grows past this to cover the falloff at that same density, so the
                texture is larger than this number when the field extends past the plate.
            fine_subdiv: Sub-checker subdivisions inside each coarse cell, drawn at a
                third of the contrast (0 or 1 disables). This is what gives a tracking
                camera visible landmarks once a coarse cell fills the frame.
            show_markers: Draw the worm and setpoint position markers.
            show_boundary: Draw the plate-edge beads. Separate from ``show_markers``
                because the two want opposite answers on a zoomed view: the worm marker
                covers the body there, while the edge is exactly what you want to watch
                the body cross. Needs ``overlay_gradient`` (the beads live on the same
                render-only model as the field). Ignored on a fenced plate
                (``walls.enabled``), where the boundary is real geometry the scene draws
                on its own.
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

        # Resolve camera(s). Passing a list renders each view and tiles them
        # horizontally (e.g. ["overhead", "track-worm"] for arena + zoomed gait).
        cam_specs = list(camera) if isinstance(camera, (list, tuple)) else [camera]
        resolved_cams = [self._resolve_camera(c, arena_lx, arena_ly) for c in cam_specs]

        def field_temp(xy: np.ndarray) -> float:
            """Sensed temperature (plate plus falloff, as the env reads it)."""
            return float(self._temperature_at(jp.asarray(xy), info0))

        term_names = list(self.config.termination_criteria.keys())
        frames: List[np.ndarray] = []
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
                # Overhead shows only the worm marker; the zoomed gait view hides every
                # site so the body is unobstructed. A user scene_option wins.
                if scene_option is not None:
                    view_opt = scene_option
                else:
                    view_opt = mujoco.MjvOption()
                    show_site = show_markers and is_overhead
                    # The plate-edge beads show on both views: the crossing is what they
                    # are for. Unfenced only -- a fenced plate has no beads.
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

                # Plate edge on the overhead view: four thin bars rather than the beads,
                # which are sized to the worm and so land sub-pixel at arena scale. Same
                # boundary, same colour, drawn per frame at a thickness that scales with
                # the framed extent so it stays a hairline at any plate size.
                #
                # Skipped when fenced: the wall geoms already draw the boundary.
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
                temp = field_temp(np.array([head_x, head_y]))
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
        gait_camera: Union[str, int] = "track-worm",
        gait_overlay: bool = True,
        gait_grid_resolution: int = 48,
        fps: Optional[float] = None,
        vid_path: Optional[str] = None,
    ) -> List[np.ndarray]:
        """Side-by-side: matplotlib trajectory (left) + MuJoCo gait view (right).

        Left is the CPU top-down field/trajectory (:meth:`plot_trajectory`); right is a
        MuJoCo camera view of the actual worm body/gait (needs GL/EGL). Frames are the
        same height and concatenated horizontally.

        Args:
            trajectory: Sequence of single-environment states.
            height: Frame height (both panels).
            traj_width, gait_width: Per-panel widths.
            gait_camera: MuJoCo camera for the gait panel (e.g. ``"top-worm"`` for the
                top-down body wave, ``"track-worm"`` for a profile).
            gait_overlay: Draw the checkered gradient tiles on the gait panel's floor
                too -- they are what makes the worm's motion legible on a *tracking*
                camera, where the worm stays centered and only the floor moves.
            gait_grid_resolution: Tiles per axis for that overlay. The gait camera is
                zoomed to ~mm, so the default 48 (~0.8 mm cells over a ±2 cm region)
                shows only ~3 cells across the panel; raise it to 96 or 160 for a finer
                reference grid, at ``resolution**2`` geoms per frame.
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
        fps: Optional[float] = None,
        vid_path: Optional[str] = None,
    ) -> List[np.ndarray]:
        """Top-down matplotlib view of the worm's path over the thermal field (CPU only).

        Renders the smooth temperature field as an image (saturated blue->red, minimal
        white), with the worm as a small point plus its trail, the setpoint marker and
        its iso-``setpoint`` contour, cm axes and a colorbar. This is for the
        *trajectory* only -- it needs no MuJoCo/GL and does not show the worm body/gait
        (use :meth:`render` with a camera like ``"top-worm"`` for that).

        Args:
            trajectory: Sequence of single-environment states.
            height, width: Frame size in pixels.
            show_trail: Draw the path travelled so far.
            point_size: Worm marker size (small -> a point).
            annotate: Title each frame with step / T / reward / terminations.
            fps: Video frame rate (defaults to ``1 / ctrl_dt``).
            vid_path: If given, also write the frames to this path.

        Returns:
            List of rendered RGB frames (HxWx3 uint8).
        """
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import LinearSegmentedColormap

        if len(trajectory) == 0:
            return []

        info0 = trajectory[0].info
        setpoint = float(np.asarray(info0["setpoint"]))
        setpoint_loc = self._episode_target_xy(info0)
        # Frame this EPISODE's plate (plus its falloff), not the largest drawable one:
        # with a randomized extent the two differ, and the whole point of this view is to
        # show where the worm went relative to the plate it was actually given.
        region = np.asarray(info0["region"], dtype=np.float32)
        plate_lx, plate_ly = float(region[0]), float(region[1])
        arena_lx, arena_ly = self._field_extent(region)

        # Smooth temperature field for imshow / contour (evaluated at the exact
        # continuous grid of sample points -- this is display only).
        n = 200
        cgx, cgy = np.meshgrid(
            np.linspace(-arena_lx, arena_lx, n),
            np.linspace(-arena_ly, arena_ly, n),
        )
        field = np.asarray(
            jax.vmap(lambda p: self._temperature_at(p, info0))(
                jp.asarray(np.stack([cgx.ravel(), cgy.ravel()], axis=-1))
            )
        ).reshape(n, n)
        # Colour-scale on the plate's own range, so the falloff's cold tail saturates at
        # the blue end instead of squeezing the plate into the top of the colorbar. The
        # setpoint contour is still drawn over the full field, halo included.
        on_plate = (np.abs(cgx) <= plate_lx) & (np.abs(cgy) <= plate_ly)
        fvmin, fvmax = float(field[on_plate].min()), float(field[on_plate].max())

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

        # Plot the head (sensing point) trajectory -- that's what reads the gradient,
        # and for a real gait it shows the head's side-to-side sweep.
        head_bid = self.mj_model.body(f"{self._config.sensor_body}{self.suffix}").id
        wpos = np.array([np.asarray(s.data.xpos)[head_bid, :2] for s in trajectory])

        term_names = list(self.config.termination_criteria.keys())
        dpi = 100
        frames: List[np.ndarray] = []
        cumulative = 0.0
        for i, state in enumerate(trajectory):
            cumulative += float(state.reward)
            fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
            ax = fig.add_subplot(111)
            im = ax.imshow(
                field,
                origin="lower",
                extent=[-arena_lx, arena_lx, -arena_ly, arena_ly],
                cmap=cmap,
                vmin=fvmin,
                vmax=fvmax,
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
            # The plate edge: not a boundary (nothing terminates there), just the line
            # where the gradient stops being the plate's and starts being the gaussian
            # falloff, so it is worth seeing the worm cross it.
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
            ax.plot(
                setpoint_loc[0],
                setpoint_loc[1],
                marker="*",
                color="lime",
                markersize=13,
                markeredgecolor="black",
                markeredgewidth=0.6,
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
            ax.set_xlim(-arena_lx, arena_lx)
            ax.set_ylim(-arena_ly, arena_ly)
            ax.set_xlabel("x (cm)")
            ax.set_ylabel("y (cm)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="temperature")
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
